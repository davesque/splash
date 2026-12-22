#include "metal/abi/DeltaProduct.h"

using namespace metal;

// All four SIMD groups must read this row's sum before any group
// overwrites its partial for the next row.
inline float delta_normalize(float value, float scale, threadgroup float *partial, uint lane, uint sg) {
  const float square = simd_sum(value * value);
  if (!lane) partial[sg] = square;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float norm = partial[0] + partial[1] + partial[2] + partial[3];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return value * (scale * rsqrt(norm + 1e-6f));
}

// Input rows follow the previous chunk's last three raw projection rows.
// Round the convolution's SiLU output before normalizing the query and keys.
kernel void delta_conv(device const bfloat *x [[buffer(0)]],
                       device const bfloat *history [[buffer(1)]],
                       device const bfloat *weights [[buffer(2)]],
                       device float *out [[buffer(3)]],
                       constant DeltaConvParams &p [[buffer(4)]],
                       uint2 group [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint column = group.x * p.head_width + tid;
  float sum = 0;
  for (uint j = 0; j < GDP_TAPS; ++j) {
    const uint row = group.y + j;
    const float value = row < GDP_TAPS - 1
                            ? float(history[(p.read_slot * (GDP_TAPS - 1) + row) * p.width + column])
                            : float(x[ulong(row - (GDP_TAPS - 1)) * p.input_stride + p.input_offset + column]);
    sum += value * float(weights[column * GDP_TAPS + j]);
  }
  float value = float(bfloat(sum / (1.0f + exp(-sum))));
  if (p.query_scale != 0.0f) {
    threadgroup float partial[GDP_KEY / 32];
    const float square = simd_sum(value * value);
    if (!lane) partial[sg] = square;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float norm = partial[0] + partial[1] + partial[2] + partial[3];
    value *= p.query_scale * rsqrt(norm + 1e-6f);
  }
  out[ulong(group.y) * p.width + column] = value;
}

// A thread owns all taps of a column and stages the prior carry in registers
// before overwriting snapshot slots.
kernel void delta_carry(device const bfloat *x [[buffer(0)]],
                        device bfloat *history [[buffer(1)]],
                        constant DeltaConvParams &p [[buffer(2)]],
                        uint column [[thread_position_in_grid]]) {
  bfloat carry[GDP_TAPS - 1];
  for (uint j = 0; j < GDP_TAPS - 1; ++j)
    carry[j] = history[(p.read_slot * (GDP_TAPS - 1) + j) * p.width + column];
  for (uint slot = 0; slot < p.snapshots; ++slot) {
    const uint end = p.rows - p.snapshots + 1 + slot;
    for (uint j = 0; j < GDP_TAPS - 1; ++j) {
      const uint row = end + j;
      history[(slot * (GDP_TAPS - 1) + j) * p.width + column] =
          row < GDP_TAPS - 1 ? carry[row]
                             : x[ulong(row - (GDP_TAPS - 1)) * p.input_stride + p.input_offset + column];
    }
  }
}

// Striped Q/K/V depthwise convolution + SiLU + L2 norm over the packed GDP
// input buffer (prefill): each TG slides a 4-tap register window across 32
// consecutive rows, reading each input element once (4x less DRAM traffic,
// 32x fewer TGs). Grid = {168, ceil(rows/32), 1}, threads = {128, 1, 1}.
kernel void delta_conv_qkv(device const bfloat *packed [[buffer(0)]],
                           device const bfloat *hist_q [[buffer(1)]],
                           device const bfloat *hist_k [[buffer(2)]],
                           device const bfloat *hist_v [[buffer(3)]],
                           device const bfloat *w_q [[buffer(4)]],
                           device const bfloat *w_k [[buffer(5)]],
                           device const bfloat *w_v [[buffer(6)]],
                           device float *out_q [[buffer(7)]],
                           device float *out_k [[buffer(8)]],
                           device float *out_v [[buffer(9)]],
                           constant DeltaConvParams &p [[buffer(10)]],
                           uint2 group [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint kQHeads = GDP_HEADS;                 // 24
  constexpr uint kKHeads = GDP_HEADS * GDP_STEPS;     // 72
  const uint row0 = group.y * 32u;
  if (row0 >= p.rows) return;
  const uint count = min(32u, p.rows - row0);
  device const bfloat *history;
  device const bfloat *weights;
  device float *out;
  uint width, input_offset, column;
  float q_scale;
  if (group.x < kQHeads) {
    history = hist_q; weights = w_q; out = out_q;
    width = GDP_Q; input_offset = GDP_PACKED_Q_OFFSET;
    column = group.x * GDP_KEY + tid;
    q_scale = p.query_scale;
  } else if (group.x < kQHeads + kKHeads) {
    history = hist_k; weights = w_k; out = out_k;
    width = GDP_K; input_offset = GDP_PACKED_K_OFFSET;
    column = (group.x - kQHeads) * GDP_KEY + tid;
    q_scale = 1.0f;
  } else {
    if (tid >= GDP_VALUE) return;
    history = hist_v; weights = w_v; out = out_v;
    width = GDP_V; input_offset = GDP_PACKED_V_OFFSET;
    column = (group.x - kQHeads - kKHeads) * GDP_VALUE + tid;
    q_scale = 0.0f;
  }
  const float w0 = float(weights[column * GDP_TAPS + 0]);
  const float w1 = float(weights[column * GDP_TAPS + 1]);
  const float w2 = float(weights[column * GDP_TAPS + 2]);
  const float w3 = float(weights[column * GDP_TAPS + 3]);
  auto load_tap = [&](uint r) -> float {
    return r < GDP_TAPS - 1u
               ? float(history[(p.read_slot * (GDP_TAPS - 1u) + r) * width + column])
               : float(packed[ulong(r - (GDP_TAPS - 1u)) * GDP_PACKED_WIDTH + input_offset + column]);
  };
  float t0 = load_tap(row0 + 0u);
  float t1 = load_tap(row0 + 1u);
  float t2 = load_tap(row0 + 2u);
  threadgroup float partial[GDP_KEY / 32];
  for (uint i = 0; i < count; ++i) {
    const float t3 = float(packed[ulong(row0 + i) * GDP_PACKED_WIDTH + input_offset + column]);
    const float sum = t0 * w0 + t1 * w1 + t2 * w2 + t3 * w3;
    float value = float(bfloat(sum / (1.0f + exp(-sum))));
    if (q_scale != 0.0f) {
      value = delta_normalize(value, q_scale, partial, lane, sg);
    }
    out[ulong(row0 + i) * width + column] = value;
    t0 = t1;
    t1 = t2;
    t2 = t3;
  }
}

inline void delta_conv_carry_qkv_impl(device const bfloat *packed, device bfloat *hist_q, device bfloat *hist_k,
                                      device bfloat *hist_v, device const bfloat *w_q, device const bfloat *w_k,
                                      device const bfloat *w_v, device float *out_q, device float *out_k,
                                      device float *out_v, uint row_offset, uint rows, uint snapshots, uint read_slot,
                                      float query_scale, uint group, uint tid, uint lane, uint sg,
                                      threadgroup float *partial) {
  constexpr uint kQHeads = GDP_HEADS;
  constexpr uint kKHeads = GDP_HEADS * GDP_STEPS;
  device bfloat *history;
  device const bfloat *weights;
  device float *out;
  uint width, input_offset, column;
  float q_scale;
  if (group < kQHeads) {
    history = hist_q; weights = w_q; out = out_q;
    width = GDP_Q; input_offset = GDP_PACKED_Q_OFFSET;
    column = group * GDP_KEY + tid;
    q_scale = query_scale;
  } else if (group < kQHeads + kKHeads) {
    history = hist_k; weights = w_k; out = out_k;
    width = GDP_K; input_offset = GDP_PACKED_K_OFFSET;
    column = (group - kQHeads) * GDP_KEY + tid;
    q_scale = 1.0f;
  } else {
    if (tid >= GDP_VALUE) return;
    history = hist_v; weights = w_v; out = out_v;
    width = GDP_V; input_offset = GDP_PACKED_V_OFFSET;
    column = (group - kQHeads - kKHeads) * GDP_VALUE + tid;
    q_scale = 0.0f;
  }
  bfloat carry[GDP_TAPS - 1];
  for (uint j = 0; j < GDP_TAPS - 1; ++j)
    carry[j] = history[(read_slot * (GDP_TAPS - 1) + j) * width + column];
  float w[GDP_TAPS];
  for (uint j = 0; j < GDP_TAPS; ++j) w[j] = float(weights[column * GDP_TAPS + j]);
  bfloat in_rows[8];
  for (uint t = 0; t < rows; ++t)
    in_rows[t] = packed[ulong(row_offset + t) * GDP_PACKED_WIDTH + input_offset + column];

  for (uint t = 0; t < rows; ++t) {
    float sum = 0.0f;
    for (uint j = 0; j < GDP_TAPS; ++j) {
      const uint row = t + j;
      const float val = row < GDP_TAPS - 1 ? float(carry[row]) : float(in_rows[row - (GDP_TAPS - 1)]);
      sum += val * w[j];
    }
    float value = float(bfloat(sum / (1.0f + exp(-sum))));
    if (q_scale != 0.0f) {
      value = delta_normalize(value, q_scale, partial, lane, sg);
    }
    out[ulong(row_offset + t) * width + column] = value;
  }
  for (uint slot = 0; slot < snapshots; ++slot) {
    const uint end = rows - snapshots + 1 + slot;
    for (uint j = 0; j < GDP_TAPS - 1; ++j) {
      const uint row = end + j;
      history[(slot * (GDP_TAPS - 1) + j) * width + column] =
          row < GDP_TAPS - 1 ? carry[row] : in_rows[row - (GDP_TAPS - 1)];
    }
  }
}

// Fused Q/K/V depthwise convolution + SiLU + L2 norm + carry update for short
// batches (rows <= 8): 1 dispatch per layer instead of 2, loading weights and
// prior carry once per column across all rows.
kernel void delta_conv_carry_qkv(device const bfloat *packed [[buffer(0)]],
                                 device bfloat *hist_q [[buffer(1)]],
                                 device bfloat *hist_k [[buffer(2)]],
                                 device bfloat *hist_v [[buffer(3)]],
                                 device const bfloat *w_q [[buffer(4)]],
                                 device const bfloat *w_k [[buffer(5)]],
                                 device const bfloat *w_v [[buffer(6)]],
                                 device float *out_q [[buffer(7)]],
                                 device float *out_k [[buffer(8)]],
                                 device float *out_v [[buffer(9)]],
                                 constant DeltaConvParams &p [[buffer(10)]],
                                 uint group [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float partial[GDP_KEY / 32];
  delta_conv_carry_qkv_impl(packed, hist_q, hist_k, hist_v, w_q, w_k, w_v, out_q, out_k, out_v, 0u, p.rows,
                            p.snapshots, p.read_slot, p.query_scale, group, tid, lane, sg, partial);
}

// Fused Q/K/V carry update over the packed GDP input buffer (1 dispatch instead of 3).
kernel void delta_carry_qkv(device const bfloat *packed [[buffer(0)]],
                            device bfloat *hist_q [[buffer(1)]],
                            device bfloat *hist_k [[buffer(2)]],
                            device bfloat *hist_v [[buffer(3)]],
                            constant DeltaConvParams &p [[buffer(4)]],
                            uint gcol [[thread_position_in_grid]]) {
  device bfloat *history;
  uint width, input_offset, column;
  if (gcol < GDP_Q) {
    history = hist_q; width = GDP_Q; input_offset = GDP_PACKED_Q_OFFSET; column = gcol;
  } else if (gcol < GDP_Q + GDP_K) {
    history = hist_k; width = GDP_K; input_offset = GDP_PACKED_K_OFFSET; column = gcol - GDP_Q;
  } else {
    history = hist_v; width = GDP_V; input_offset = GDP_PACKED_V_OFFSET; column = gcol - GDP_Q - GDP_K;
  }
  bfloat carry[GDP_TAPS - 1];
  for (uint j = 0; j < GDP_TAPS - 1; ++j)
    carry[j] = history[(p.read_slot * (GDP_TAPS - 1) + j) * width + column];
  for (uint slot = 0; slot < p.snapshots; ++slot) {
    const uint end = p.rows - p.snapshots + 1 + slot;
    for (uint j = 0; j < GDP_TAPS - 1; ++j) {
      const uint row = end + j;
      history[(slot * (GDP_TAPS - 1) + j) * width + column] =
          row < GDP_TAPS - 1 ? carry[row]
                             : packed[ulong(row - (GDP_TAPS - 1)) * GDP_PACKED_WIDTH + input_offset + column];
    }
  }
}

// Threadgroup-staged Gated DeltaProduct recurrence: each 128-thread group owns
// 16 value rows of one head (8 lanes x 16 keys = 128 per value row, 3 shuffles
// per dot product). Blocks of 8 tokens (17.6 KiB) halve threadgroup barriers
// during prefill while keeping decode's fused stage at 4 tokens (10.3 KiB).
constant constexpr uint kDeltaPrefillBlock = 8;
constant constexpr uint kDeltaFusedBlock = 4;
constant constexpr uint kDeltaRows = 16;

struct DeltaStage {
  alignas(16) float k[kDeltaPrefillBlock * GDP_STEPS * GDP_KEY];
  alignas(16) float q[kDeltaPrefillBlock * GDP_KEY];
  alignas(16) float v[kDeltaPrefillBlock * GDP_STEPS * kDeltaRows];
  float decay[kDeltaPrefillBlock];
  float beta[kDeltaPrefillBlock * GDP_STEPS];
};

kernel void delta_product(device const float4 *query [[buffer(0)]],
                          device const float4 *key [[buffer(1)]],
                          device const float *value [[buffer(2)]],
                          device const bfloat *strength [[buffer(3)]],
                          device const bfloat *decay [[buffer(4)]],
                          device const bfloat *log_a [[buffer(5)]],
                          device const bfloat *bias [[buffer(6)]],
                          device float4 *state [[buffer(7)]],
                          device float *out [[buffer(8)]],
                          constant DeltaScanParams &p [[buffer(9)]],
                          uint group [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup DeltaStage stage;
  constexpr uint kGroupsPerHead = GDP_VALUE / kDeltaRows;
  constexpr uint kStateQuads = GDP_OUTPUT * GDP_KEY / 4;
  const uint head = group / kGroupsPerHead;
  const uint v_base = (group % kGroupsPerHead) * kDeltaRows;
  const uint v_local = sg * 4 + (lane >> 3);
  const uint v = v_base + v_local;
  const uint k_lane = lane & 7u;
  const uint state_quad = (head * GDP_VALUE + v) * (GDP_KEY / 4) + k_lane * 4;

  float4 m0 = state[ulong(p.read_slot) * kStateQuads + state_quad + 0];
  float4 m1 = state[ulong(p.read_slot) * kStateQuads + state_quad + 1];
  float4 m2 = state[ulong(p.read_slot) * kStateQuads + state_quad + 2];
  float4 m3 = state[ulong(p.read_slot) * kStateQuads + state_quad + 3];

  const float a = -exp(float(log_a[head]));
  const float b_head = float(bias[head]);
  const uint snap_start = p.rows - p.snapshots;

  for (uint start = 0; start < p.rows; start += kDeltaPrefillBlock) {
    const uint count = min(kDeltaPrefillBlock, p.rows - start);

    // Stage keys: count * 3 * 32 float4s (up to 768 float4s across 128 threads).
    for (uint i = tid; i < count * GDP_STEPS * 32; i += 128) {
      const uint t = i / (GDP_STEPS * 32);
      const uint rem = i % (GDP_STEPS * 32);
      const uint j = rem / 32;
      const uint q_idx = rem % 32;
      const ulong step = (ulong(start + t) * GDP_HEADS + head) * GDP_STEPS + j;
      reinterpret_cast<threadgroup float4 *>(stage.k)[i] = key[step * 32 + q_idx];
    }
    // Stage queries: count * 32 float4s (up to 256 float4s).
    for (uint i = tid; i < count * 32; i += 128) {
      const uint t = i / 32;
      const uint q_idx = i % 32;
      const ulong r = ulong(start + t) * GDP_HEADS + head;
      reinterpret_cast<threadgroup float4 *>(stage.q)[i] = query[r * 32 + q_idx];
    }
    // Stage values for our 16 value rows: count * 3 * 16 floats (up to 384 floats).
    for (uint i = tid; i < count * GDP_STEPS * kDeltaRows; i += 128) {
      const uint t = i / (GDP_STEPS * kDeltaRows);
      const uint rem = i % (GDP_STEPS * kDeltaRows);
      const uint j = rem / kDeltaRows;
      const uint vl = rem % kDeltaRows;
      const ulong step = (ulong(start + t) * GDP_HEADS + head) * GDP_STEPS + j;
      stage.v[i] = value[step * GDP_VALUE + v_base + vl];
    }
    // Precompute decay and beta scalars once per block.
    if (tid < count) {
      const float dt = float(decay[ulong(start + tid) * p.decay_stride + p.decay_offset + head]) + b_head;
      stage.decay[tid] = exp(a * (max(dt, 0.0f) + (abs(dt) > 10.0f ? exp(-abs(dt)) : log(1.0f + exp(-abs(dt))))));
    }
    if (tid < count * GDP_STEPS) {
      const uint t = tid / GDP_STEPS;
      const uint j = tid % GDP_STEPS;
      const float s = float(strength[ulong(start + t) * p.strength_stride + p.strength_offset + head * GDP_STEPS + j]);
      stage.beta[tid] = 1.0f / (1.0f + exp(-s));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t = 0; t < count; ++t) {
      const float d = stage.decay[t];
      m0 *= d;
      m1 *= d;
      m2 *= d;
      m3 *= d;
      for (uint j = 0; j < GDP_STEPS; ++j) {
        const threadgroup float4 *kp = reinterpret_cast<const threadgroup float4 *>(
            stage.k + (t * GDP_STEPS + j) * GDP_KEY) + k_lane * 4;
        const float4 k0 = kp[0], k1 = kp[1], k2 = kp[2], k3 = kp[3];
        float pred = (dot(k0, m0) + dot(k1, m1)) + (dot(k2, m2) + dot(k3, m3));
        pred += simd_shuffle_xor(pred, 1);
        pred += simd_shuffle_xor(pred, 2);
        pred += simd_shuffle_xor(pred, 4);
        const float upd = stage.beta[t * GDP_STEPS + j] * (stage.v[(t * GDP_STEPS + j) * kDeltaRows + v_local] - pred);
        m0 = fma(k0, float4(upd), m0);
        m1 = fma(k1, float4(upd), m1);
        m2 = fma(k2, float4(upd), m2);
        m3 = fma(k3, float4(upd), m3);
      }
      const threadgroup float4 *qp = reinterpret_cast<const threadgroup float4 *>(stage.q + t * GDP_KEY) + k_lane * 4;
      float res = (dot(qp[0], m0) + dot(qp[1], m1)) + (dot(qp[2], m2) + dot(qp[3], m3));
      res += simd_shuffle_xor(res, 1);
      res += simd_shuffle_xor(res, 2);
      res += simd_shuffle_xor(res, 4);
      const uint abs_t = start + t;
      if (!k_lane) out[(ulong(abs_t) * GDP_HEADS + head) * GDP_VALUE + v] = res;
      if (abs_t >= snap_start) {
        const ulong dst = ulong(abs_t - snap_start) * kStateQuads + state_quad;
        state[dst + 0] = m0;
        state[dst + 1] = m1;
        state[dst + 2] = m2;
        state[dst + 3] = m3;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

kernel void delta_gate(device const float *rows [[buffer(0)]],
                       device const bfloat *gate [[buffer(1)]],
                       device const bfloat *norm [[buffer(2)]],
                       device bfloat *out [[buffer(3)]],
                       constant DeltaGateParams &p [[buffer(4)]],
                       uint tid [[thread_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float partial[GDP_VALUE / 32];
  const uint row = tid / GDP_OUTPUT;
  const uint col = tid % GDP_OUTPUT;
  const float g = float(gate[ulong(row) * p.gate_stride + p.gate_offset + col]);
  const float value = rows[tid] * float(bfloat(g / (1.0f + exp(-g))));
  const float sum = simd_sum(value * value);
  if (!lane) partial[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inverse = rsqrt((partial[0] + partial[1]) / GDP_VALUE + 1e-5f);
  out[tid] = bfloat(value * inverse * float(norm[col]));
}

// Fused Gated DeltaProduct recurrence + SiLU gate + per-head RMSNorm + BF16
// output write (1 threadgroup of 256 threads per head: 64 value rows x 4 key
// lanes, 8 float4s = 32 state floats per thread). Eliminates the intermediate
// fp32 recurrent DRAM buffer and the separate delta_gate dispatch.
struct DeltaFusedStage {
  alignas(16) float k[kDeltaFusedBlock * GDP_STEPS * GDP_KEY];
  alignas(16) float q[kDeltaFusedBlock * GDP_KEY];
  alignas(16) float v[kDeltaFusedBlock * GDP_STEPS * GDP_VALUE];
  float decay[kDeltaFusedBlock];
  float beta[kDeltaFusedBlock * GDP_STEPS];
  float norm_partial[8];
};

inline void delta_product_gate_impl(device const float4 *query, device const float4 *key, device const float *value,
                                    device const bfloat *strength, uint strength_stride, uint strength_offset,
                                    device const bfloat *decay, uint decay_stride, uint decay_offset,
                                    device const bfloat *log_a, device const bfloat *bias, device float4 *state,
                                    device const bfloat *gate, uint gate_stride, uint gate_offset,
                                    device const bfloat *norm_w, device bfloat *out, uint row_offset, uint rows,
                                    uint snapshots, uint read_slot, uint head, uint tid, uint lane, uint sg,
                                    threadgroup DeltaFusedStage &stage) {
  constexpr uint kStateQuads = GDP_OUTPUT * GDP_KEY / 4;
  const uint v = sg * 8 + (lane >> 2);
  const uint k_lane = lane & 3u;
  const uint state_quad = (head * GDP_VALUE + v) * (GDP_KEY / 4) + k_lane * 8;
  const ulong read_base = ulong(read_slot) * kStateQuads + state_quad;

  float4 m0 = state[read_base + 0];
  float4 m1 = state[read_base + 1];
  float4 m2 = state[read_base + 2];
  float4 m3 = state[read_base + 3];
  float4 m4 = state[read_base + 4];
  float4 m5 = state[read_base + 5];
  float4 m6 = state[read_base + 6];
  float4 m7 = state[read_base + 7];

  const float a = -exp(float(log_a[head]));
  const float b_head = float(bias[head]);
  const float nw = float(norm_w[head * GDP_VALUE + v]);
  const uint snap_start = rows - snapshots;

  for (uint start = 0; start < rows; start += kDeltaFusedBlock) {
    const uint count = min(kDeltaFusedBlock, rows - start);

    for (uint i = tid; i < count * GDP_STEPS * 32; i += 256) {
      const uint t = i / (GDP_STEPS * 32);
      const uint rem = i % (GDP_STEPS * 32);
      const uint j = rem / 32;
      const uint q_idx = rem % 32;
      const ulong step = (ulong(row_offset + start + t) * GDP_HEADS + head) * GDP_STEPS + j;
      reinterpret_cast<threadgroup float4 *>(stage.k)[i] = key[step * 32 + q_idx];
    }
    for (uint i = tid; i < count * 32; i += 256) {
      const uint t = i / 32;
      const uint q_idx = i % 32;
      const ulong r = ulong(row_offset + start + t) * GDP_HEADS + head;
      reinterpret_cast<threadgroup float4 *>(stage.q)[i] = query[r * 32 + q_idx];
    }
    for (uint i = tid; i < count * GDP_STEPS * GDP_VALUE; i += 256) {
      const uint t = i / (GDP_STEPS * GDP_VALUE);
      const uint rem = i % (GDP_STEPS * GDP_VALUE);
      const uint j = rem / GDP_VALUE;
      const uint vl = rem % GDP_VALUE;
      const ulong step = (ulong(row_offset + start + t) * GDP_HEADS + head) * GDP_STEPS + j;
      stage.v[i] = value[step * GDP_VALUE + vl];
    }
    if (tid < count) {
      const float dt = float(decay[ulong(row_offset + start + tid) * decay_stride + decay_offset + head]) + b_head;
      stage.decay[tid] = exp(a * (max(dt, 0.0f) + (abs(dt) > 10.0f ? exp(-abs(dt)) : log(1.0f + exp(-abs(dt))))));
    }
    if (tid < count * GDP_STEPS) {
      const uint t = tid / GDP_STEPS;
      const uint j = tid % GDP_STEPS;
      const float s =
          float(strength[ulong(row_offset + start + t) * strength_stride + strength_offset + head * GDP_STEPS + j]);
      stage.beta[tid] = 1.0f / (1.0f + exp(-s));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t = 0; t < count; ++t) {
      const float d = stage.decay[t];
      m0 *= d; m1 *= d; m2 *= d; m3 *= d;
      m4 *= d; m5 *= d; m6 *= d; m7 *= d;
      for (uint j = 0; j < GDP_STEPS; ++j) {
        const threadgroup float4 *kp = reinterpret_cast<const threadgroup float4 *>(
            stage.k + (t * GDP_STEPS + j) * GDP_KEY) + k_lane * 8;
        const float4 k0 = kp[0], k1 = kp[1], k2 = kp[2], k3 = kp[3];
        const float4 k4 = kp[4], k5 = kp[5], k6 = kp[6], k7 = kp[7];
        float pred = ((dot(k0, m0) + dot(k1, m1)) + (dot(k2, m2) + dot(k3, m3))) +
                     ((dot(k4, m4) + dot(k5, m5)) + (dot(k6, m6) + dot(k7, m7)));
        pred += simd_shuffle_xor(pred, 1);
        pred += simd_shuffle_xor(pred, 2);
        const float upd = stage.beta[t * GDP_STEPS + j] * (stage.v[(t * GDP_STEPS + j) * GDP_VALUE + v] - pred);
        m0 = fma(k0, float4(upd), m0); m1 = fma(k1, float4(upd), m1);
        m2 = fma(k2, float4(upd), m2); m3 = fma(k3, float4(upd), m3);
        m4 = fma(k4, float4(upd), m4); m5 = fma(k5, float4(upd), m5);
        m6 = fma(k6, float4(upd), m6); m7 = fma(k7, float4(upd), m7);
      }
      const threadgroup float4 *qp = reinterpret_cast<const threadgroup float4 *>(stage.q + t * GDP_KEY) + k_lane * 8;
      float res = ((dot(qp[0], m0) + dot(qp[1], m1)) + (dot(qp[2], m2) + dot(qp[3], m3))) +
                  ((dot(qp[4], m4) + dot(qp[5], m5)) + (dot(qp[6], m6) + dot(qp[7], m7)));
      res += simd_shuffle_xor(res, 1);
      res += simd_shuffle_xor(res, 2);
      const uint abs_t = start + t;
      const uint batch_t = row_offset + abs_t;
      float gated = 0.0f;
      if (!k_lane) {
        const float g = float(gate[ulong(batch_t) * gate_stride + gate_offset + head * GDP_VALUE + v]);
        gated = res * float(bfloat(g / (1.0f + exp(-g))));
      }
      const float sg_sum = simd_sum(gated * gated);
      if (!lane) stage.norm_partial[sg] = sg_sum;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (!k_lane) {
        const float total = (stage.norm_partial[0] + stage.norm_partial[1]) +
                            (stage.norm_partial[2] + stage.norm_partial[3]) +
                            (stage.norm_partial[4] + stage.norm_partial[5]) +
                            (stage.norm_partial[6] + stage.norm_partial[7]);
        const float inv = rsqrt(total / GDP_VALUE + 1e-5f);
        out[(ulong(batch_t) * GDP_HEADS + head) * GDP_VALUE + v] = bfloat(gated * inv * nw);
      }
      if (abs_t >= snap_start) {
        const ulong dst = ulong(abs_t - snap_start) * kStateQuads + state_quad;
        state[dst + 0] = m0; state[dst + 1] = m1; state[dst + 2] = m2; state[dst + 3] = m3;
        state[dst + 4] = m4; state[dst + 5] = m5; state[dst + 6] = m6; state[dst + 7] = m7;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

kernel void delta_product_gate(device const float4 *query [[buffer(0)]],
                               device const float4 *key [[buffer(1)]],
                               device const float *value [[buffer(2)]],
                               device const bfloat *strength [[buffer(3)]],
                               device const bfloat *decay [[buffer(4)]],
                               device const bfloat *log_a [[buffer(5)]],
                               device const bfloat *bias [[buffer(6)]],
                               device float4 *state [[buffer(7)]],
                               device const bfloat *gate [[buffer(8)]],
                               device const bfloat *norm_w [[buffer(9)]],
                               device bfloat *out [[buffer(10)]],
                               constant DeltaScanParams &p [[buffer(11)]],
                               uint head [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup DeltaFusedStage stage;
  delta_product_gate_impl(query, key, value, strength, p.strength_stride, p.strength_offset, decay, p.decay_stride,
                          p.decay_offset, log_a, bias, state, gate, p.gate_stride, p.gate_offset, norm_w, out, 0u,
                          p.rows, p.snapshots, p.read_slot, head, tid, lane, sg, stage);
}

// Batched multi-lane fused Q/K/V conv + carry (rows <= 8 per lane): 1 dispatch
// across all active lanes instead of N serial per-lane dispatches.
kernel void delta_conv_carry_qkv_batch(device const bfloat *packed [[buffer(0)]],
                                       device const bfloat *w_q [[buffer(1)]],
                                       device const bfloat *w_k [[buffer(2)]],
                                       device const bfloat *w_v [[buffer(3)]],
                                       device float *out_q [[buffer(4)]],
                                       device float *out_k [[buffer(5)]],
                                       device float *out_v [[buffer(6)]],
                                       constant DeltaBatchConvParams &p [[buffer(7)]],
                                       constant ulong *hist_addrs [[buffer(8)]],
                                       uint2 group [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]],
                                       uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float partial[GDP_KEY / 32];
  const uint l = group.y;
  if (l >= p.lanes) return;
  const DeltaLaneMeta lm = p.lane[l];
  delta_conv_carry_qkv_impl(packed, reinterpret_cast<device bfloat *>(hist_addrs[l * 3u + 0u]),
                            reinterpret_cast<device bfloat *>(hist_addrs[l * 3u + 1u]),
                            reinterpret_cast<device bfloat *>(hist_addrs[l * 3u + 2u]), w_q, w_k, w_v, out_q, out_k,
                            out_v, lm.row_offset, lm.rows, lm.snapshots, lm.read_slot, p.query_scale, group.x, tid,
                            lane, sg, partial);
}

// Batched multi-lane fused GDP recurrence + SiLU gate + RMSNorm across all
// active lanes (grid = {GDP_HEADS, activeLanes, 1}).
kernel void delta_product_gate_batch(device const float4 *query [[buffer(0)]],
                                     device const float4 *key [[buffer(1)]],
                                     device const float *value [[buffer(2)]],
                                     device const bfloat *packed [[buffer(3)]],
                                     device const bfloat *log_a [[buffer(4)]],
                                     device const bfloat *bias [[buffer(5)]],
                                     device const bfloat *norm_w [[buffer(6)]],
                                     device bfloat *out [[buffer(7)]],
                                     constant DeltaBatchScanParams &p [[buffer(8)]],
                                     constant ulong *mem_addrs [[buffer(9)]],
                                     uint2 group [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup DeltaFusedStage stage;
  const uint l = group.y;
  if (l >= p.lanes) return;
  const DeltaLaneMeta lm = p.lane[l];
  delta_product_gate_impl(query, key, value, packed, GDP_PACKED_WIDTH, GDP_PACKED_BETA_OFFSET, packed,
                          GDP_PACKED_WIDTH, GDP_PACKED_DECAY_OFFSET, log_a, bias,
                          reinterpret_cast<device float4 *>(mem_addrs[l]), packed, GDP_PACKED_WIDTH,
                          GDP_PACKED_GATE_OFFSET, norm_w, out, lm.row_offset, lm.rows, lm.snapshots, lm.read_slot,
                          group.x, tid, lane, sg, stage);
}
