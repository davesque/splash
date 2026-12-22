#include "metal/kernels/common/text_common.h"

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

kernel void wide_embed(device const uint *tokens [[buffer(0)]], device const bfloat *table [[buffer(1)]],
                       device float *streams [[buffer(2)]], uint2 tid [[thread_position_in_grid]]) {
  const float value = float(table[tokens[tid.y] * WIDE_WIDTH + tid.x]);
  for (uint j = 0; j < 3; ++j) streams[(tid.y * 3 + j) * WIDE_WIDTH + tid.x] = value;
}

template<typename ScaleT>
inline void wide_embed_q8_impl(device const uint *tokens, device const char *codes, device const ScaleT *scales,
                               device float *streams, uint2 tid) {
  const ulong row = ulong(tokens[tid.y]);
  const float value = float(bfloat(float(codes[row * WIDE_WIDTH + tid.x]) *
                                   float(scales[row * (WIDE_WIDTH / 32u) + (tid.x >> 5)])));
  for (uint j = 0; j < 3; ++j) streams[(tid.y * 3 + j) * WIDE_WIDTH + tid.x] = value;
}

kernel void wide_embed_q8(device const uint *tokens [[buffer(0)]], device const char *codes [[buffer(1)]],
                          device const bfloat *scales [[buffer(2)]], device float *streams [[buffer(3)]],
                          uint2 tid [[thread_position_in_grid]]) {
  wide_embed_q8_impl(tokens, codes, scales, streams, tid);
}

kernel void wide_embed_q8_f16(device const uint *tokens [[buffer(0)]], device const char *codes [[buffer(1)]],
                              device const half *scales [[buffer(2)]], device float *streams [[buffer(3)]],
                              uint2 tid [[thread_position_in_grid]]) {
  wide_embed_q8_impl(tokens, codes, scales, streams, tid);
}

template<typename ScaleT>
inline void embed_rows_q8_impl(device const uint *tokens, device const char *codes, device const ScaleT *scales,
                               device bfloat *out, uint2 tid) {
  const ulong row = ulong(tokens[tid.y]);
  out[ulong(tid.y) * WIDE_WIDTH + tid.x] =
      bfloat(float(codes[row * WIDE_WIDTH + tid.x]) * float(scales[row * (WIDE_WIDTH / 32u) + (tid.x >> 5)]));
}

kernel void embed_rows_q8(device const uint *tokens [[buffer(0)]], device const char *codes [[buffer(1)]],
                          device const bfloat *scales [[buffer(2)]], device bfloat *out [[buffer(3)]],
                          uint2 tid [[thread_position_in_grid]]) {
  embed_rows_q8_impl(tokens, codes, scales, out, tid);
}

kernel void embed_rows_q8_f16(device const uint *tokens [[buffer(0)]], device const char *codes [[buffer(1)]],
                              device const half *scales [[buffer(2)]], device bfloat *out [[buffer(3)]],
                              uint2 tid [[thread_position_in_grid]]) {
  embed_rows_q8_impl(tokens, codes, scales, out, tid);
}

inline float text_reduce(float sum, threadgroup float *partial, uint lane, uint sg) {
  const float local = simd_sum(sum);
  if (!lane) partial[sg] = local;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float result = 0;
  for (uint j = 0; j < 8; ++j) result += partial[j];
  return result;
}

template<bool DoWrite, bool DoPair>
inline void wide_rw_norm_impl(device float *streams, device const bfloat *update, device const bfloat *write,
                              device const bfloat *retain, device const bfloat *read_a, device const bfloat *norm_a,
                              device bfloat *out_a, device const bfloat *read_b, device const bfloat *norm_b,
                              device bfloat *out_b, uint row, uint tid, uint lane, uint sg,
                              threadgroup float *pa, threadgroup float *pb) {
  float w0 = 0, w1 = 0, w2 = 0, k0 = 0, k1 = 0, k2 = 0;
  if constexpr (DoWrite) {
    w0 = 2.0f * text_sigmoid(float(write[0]));
    w1 = 2.0f * text_sigmoid(float(write[1]));
    w2 = 2.0f * text_sigmoid(float(write[2]));
    k0 = 1.0f - 0.1f * text_sigmoid(-float(retain[0]));
    k1 = 1.0f - 0.1f * text_sigmoid(-float(retain[1]));
    k2 = 1.0f - 0.1f * text_sigmoid(-float(retain[2]));
  }
  const float ra0 = text_sigmoid(float(read_a[0])), ra1 = text_sigmoid(float(read_a[1])),
              ra2 = text_sigmoid(float(read_a[2]));
  const float rb0 = DoPair ? text_sigmoid(float(read_b[0])) : 0.0f;
  const float rb1 = DoPair ? text_sigmoid(float(read_b[1])) : 0.0f;
  const float rb2 = DoPair ? text_sigmoid(float(read_b[2])) : 0.0f;
  constexpr uint kQuads = WIDE_WIDTH / 4u;
  device float4 *s0 = reinterpret_cast<device float4 *>(streams + ulong(row * 3u + 0u) * WIDE_WIDTH);
  device float4 *s1 = reinterpret_cast<device float4 *>(streams + ulong(row * 3u + 1u) * WIDE_WIDTH);
  device float4 *s2 = reinterpret_cast<device float4 *>(streams + ulong(row * 3u + 2u) * WIDE_WIDTH);
  device const bfloat4 *u4 = DoWrite ? reinterpret_cast<device const bfloat4 *>(update + ulong(row) * WIDE_WIDTH) : nullptr;
  device const bfloat4 *na4 = reinterpret_cast<device const bfloat4 *>(norm_a);
  device const bfloat4 *nb4 = DoPair ? reinterpret_cast<device const bfloat4 *>(norm_b) : nullptr;
  device bfloat4 *oa4 = reinterpret_cast<device bfloat4 *>(out_a + ulong(row) * WIDE_WIDTH);
  device bfloat4 *ob4 = DoPair ? reinterpret_cast<device bfloat4 *>(out_b + ulong(row) * WIDE_WIDTH) : nullptr;
  float4 va[kQuads / 256u], vb[kQuads / 256u];
  float sqa = 0.0f, sqb = 0.0f;
#pragma unroll
  for (uint i = 0; i < kQuads / 256u; ++i) {
    const uint q = i * 256u + tid;
    float4 st0 = s0[q], st1 = s1[q], st2 = s2[q];
    if constexpr (DoWrite) {
      const float4 y = float4(u4[q]);
      st0 = fma(st0, float4(k0), y * w0);
      st1 = fma(st1, float4(k1), y * w1);
      st2 = fma(st2, float4(k2), y * w2);
      s0[q] = st0; s1[q] = st1; s2[q] = st2;
    }
    const float4 a = float4(bfloat4(ra0 * st0 + ra1 * st1 + ra2 * st2));
    va[i] = a; sqa += dot(a, a);
    if constexpr (DoPair) {
      const float4 b = float4(bfloat4(rb0 * st0 + rb1 * st1 + rb2 * st2));
      vb[i] = b; sqb += dot(b, b);
    }
  }
  const float la = simd_sum(sqa);
  const float lb = DoPair ? simd_sum(sqb) : 0.0f;
  if (!lane) {
    pa[sg] = la;
    if constexpr (DoPair) pb[sg] = lb;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float sa = 0.0f, sb = 0.0f;
  for (uint j = 0; j < 8u; ++j) {
    sa += pa[j];
    if constexpr (DoPair) sb += pb[j];
  }
  const float sca = rsqrt(sa / WIDE_WIDTH + 1e-5f);
  const float scb = DoPair ? rsqrt(sb / WIDE_WIDTH + 1e-5f) : 0.0f;
#pragma unroll
  for (uint i = 0; i < kQuads / 256u; ++i) {
    const uint q = i * 256u + tid;
    oa4[q] = bfloat4(va[i] * sca * float4(na4[q]));
    if constexpr (DoPair) ob4[q] = bfloat4(vb[i] * scb * float4(nb4[q]));
  }
}

kernel void wide_read_norm(device float *streams [[buffer(0)]], device const bfloat *read [[buffer(1)]],
                           device const bfloat *norm [[buffer(2)]], device bfloat *x [[buffer(3)]],
                           uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float pa[8];
  wide_rw_norm_impl<false, false>(streams, nullptr, nullptr, nullptr, read, norm, x, nullptr, nullptr, nullptr,
                                  row, tid, lane, sg, pa, nullptr);
}

kernel void wide_write(device float *streams [[buffer(0)]], device const bfloat *update [[buffer(1)]],
                       device const bfloat *write [[buffer(2)]], device const bfloat *retain [[buffer(3)]],
                       uint2 tid [[thread_position_in_grid]]) {
  const uint q = tid.x;
  const uint row = tid.y;
  const float4 y = float4(reinterpret_cast<device const bfloat4 *>(update + ulong(row) * WIDE_WIDTH)[q]);
  const float w0 = 2.0f * text_sigmoid(float(write[0]));
  const float w1 = 2.0f * text_sigmoid(float(write[1]));
  const float w2 = 2.0f * text_sigmoid(float(write[2]));
  const float k0 = 1.0f - 0.1f * text_sigmoid(-float(retain[0]));
  const float k1 = 1.0f - 0.1f * text_sigmoid(-float(retain[1]));
  const float k2 = 1.0f - 0.1f * text_sigmoid(-float(retain[2]));
  device float4 *s0 = reinterpret_cast<device float4 *>(streams + ulong(row * 3u + 0u) * WIDE_WIDTH);
  device float4 *s1 = reinterpret_cast<device float4 *>(streams + ulong(row * 3u + 1u) * WIDE_WIDTH);
  device float4 *s2 = reinterpret_cast<device float4 *>(streams + ulong(row * 3u + 2u) * WIDE_WIDTH);
  s0[q] = fma(s0[q], float4(k0), y * w0);
  s1[q] = fma(s1[q], float4(k1), y * w1);
  s2[q] = fma(s2[q], float4(k2), y * w2);
}

kernel void wide_read_norm_pair(device float *streams [[buffer(0)]], device const bfloat *read_a [[buffer(1)]],
                                device const bfloat *norm_a [[buffer(2)]], device bfloat *out_a [[buffer(3)]],
                                device const bfloat *read_b [[buffer(4)]], device const bfloat *norm_b [[buffer(5)]],
                                device bfloat *out_b [[buffer(6)]], uint row [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float pa[8], pb[8];
  wide_rw_norm_impl<false, true>(streams, nullptr, nullptr, nullptr, read_a, norm_a, out_a, read_b, norm_b, out_b,
                                 row, tid, lane, sg, pa, pb);
}

kernel void wide_write_read_norm(device float *streams [[buffer(0)]], device const bfloat *update [[buffer(1)]],
                                 device const bfloat *write [[buffer(2)]], device const bfloat *retain [[buffer(3)]],
                                 device const bfloat *read [[buffer(4)]], device const bfloat *norm [[buffer(5)]],
                                 device bfloat *out [[buffer(6)]], uint row [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float pa[8];
  wide_rw_norm_impl<true, false>(streams, update, write, retain, read, norm, out, nullptr, nullptr, nullptr,
                                 row, tid, lane, sg, pa, nullptr);
}

kernel void wide_write_read_norm_pair(device float *streams [[buffer(0)]], device const bfloat *update [[buffer(1)]],
                                      device const bfloat *write [[buffer(2)]],
                                      device const bfloat *retain [[buffer(3)]],
                                      device const bfloat *read_a [[buffer(4)]],
                                      device const bfloat *norm_a [[buffer(5)]], device bfloat *out_a [[buffer(6)]],
                                      device const bfloat *read_b [[buffer(7)]],
                                      device const bfloat *norm_b [[buffer(8)]], device bfloat *out_b [[buffer(9)]],
                                      uint row [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float pa[8], pb[8];
  wide_rw_norm_impl<true, true>(streams, update, write, retain, read_a, norm_a, out_a, read_b, norm_b, out_b,
                                row, tid, lane, sg, pa, pb);
}

kernel void clamped_squared_relu(device bfloat *x [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  x[i] = bfloat(clamped_square(float(x[i])));
}

kernel void shared_routed_sum(device bfloat *shared [[buffer(0)]], device const bfloat *routed [[buffer(1)]],
                              uint i [[thread_position_in_grid]]) {
  shared[i] = bfloat(float(shared[i]) + float(routed[i]));
}

// Bias chooses the routes. The normalized mixture uses the unbiased scores.
kernel void latent_routes(device const float *logits [[buffer(0)]], device const float *bias [[buffer(1)]],
                          device uint *experts [[buffer(2)]], device float *weights [[buffer(3)]],
                          uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  float scores[LATENT_EXPERTS / 32];
  for (uint i = 0; i < LATENT_EXPERTS / 32; ++i) {
    const uint e = i * 32 + lane;
    scores[i] = text_sigmoid(logits[row * LATENT_EXPERTS + e]) + bias[e];
  }
  float sum = 0;
  uint route[LATENT_ROUTES];
  float probability[LATENT_ROUTES];
  for (uint j = 0; j < LATENT_ROUTES; ++j) {
    float best = -INFINITY;
    uint expert = 0;
    for (uint i = 0; i < LATENT_EXPERTS / 32; ++i) {
      if (scores[i] > best) {
        best = scores[i];
        expert = i * 32 + lane;
      }
    }
    const float largest = simd_max(best);
    const uint index = simd_min(best == largest ? expert : LATENT_EXPERTS);
    route[j] = index;
    probability[j] = text_sigmoid(logits[row * LATENT_EXPERTS + index]);
    sum += probability[j];
    if (lane == index % 32) scores[index / 32] = -INFINITY;
  }
  if (lane < LATENT_ROUTES) {
    experts[row * LATENT_ROUTES + lane] = route[lane];
    weights[row * LATENT_ROUTES + lane] = 3.16f * probability[lane] / sum;
  }
}

constant float e2m1_signed[16] = {
  0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
  -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

inline bfloat4 decode_mxfp4_4(uint bits, float scale) {
  return bfloat4(float4(e2m1_signed[bits & 15u], e2m1_signed[(bits >> 4) & 15u],
                        e2m1_signed[(bits >> 8) & 15u], e2m1_signed[(bits >> 12) & 15u]) * scale);
}

template<bool Up>
inline void latent_streamed_ptrs(device const uint *slot_table, constant ulong *chunk_addrs, uint expert,
                                 thread device const uchar *&packed, thread device const uchar *&scales) {
  const uint entry = slot_table[expert];
  const uint chunk = entry >> 24;
  const uint local = entry & 0xFFFFFFu;
  const ulong base = chunk_addrs[chunk] + ulong(local) * LATENT_EXPERT_SLOT_STRIDE;
  packed = reinterpret_cast<device const uchar *>(base + (Up ? 0ul : ulong(LATENT_W2_CODES_OFF)));
  scales = reinterpret_cast<device const uchar *>(base + (Up ? ulong(LATENT_W1_SCALES_OFF) : ulong(LATENT_W2_SCALES_OFF)));
}

inline float4 decode_e2m1_lo(uint bits) {
  return float4(e2m1_signed[bits & 15u], e2m1_signed[(bits >> 4) & 15u],
                e2m1_signed[(bits >> 8) & 15u], e2m1_signed[(bits >> 12) & 15u]);
}

inline float4 decode_e2m1_hi(uint bits) {
  return float4(e2m1_signed[(bits >> 16) & 15u], e2m1_signed[(bits >> 20) & 15u],
                e2m1_signed[(bits >> 24) & 15u], e2m1_signed[(bits >> 28) & 15u]);
}

// Dual-column MXFP4 GEMV for single-row (Live=1) and multi-row decode (Live=1..4):
// 32-bit chunks for Up (768 -> 96 chunks, 100% SIMD occupancy), 128-bit uint4
// full-block loads for Down (4096 -> 128 blocks, factored e8m0 scale).
template<bool Up, uint Live>
inline void latent_mxfp4_gemv(device const bfloat *x, device const uchar *expert_packed,
                              device const uchar *expert_scales, thread const uint (&routes)[Live], uint col0,
                              device bfloat *out, uint lane) {
  constexpr uint inputs = Up ? LATENT_WIDTH : LATENT_HIDDEN;
  constexpr uint outputs = Up ? LATENT_HIDDEN : LATENT_WIDTH;
  const ulong row0 = ulong(col0);
  device const uint4 *xs[Live];
#pragma unroll
  for (uint r = 0; r < Live; ++r)
    xs[r] = reinterpret_cast<device const uint4 *>(x + ulong(Up ? routes[r] / LATENT_ROUTES : routes[r]) * inputs);
  float a[Live], b[Live];
#pragma unroll
  for (uint r = 0; r < Live; ++r) { a[r] = 0.0f; b[r] = 0.0f; }
  if constexpr (Up) {
    constexpr uint chunks = inputs / 8u;
    device const uint *w0 = reinterpret_cast<device const uint *>(expert_packed + row0 * (inputs / 2u));
    device const uint *w1 = reinterpret_cast<device const uint *>(expert_packed + (row0 + 1u) * (inputs / 2u));
    device const uchar *s0 = expert_scales + row0 * (inputs / 32u);
    device const uchar *s1 = expert_scales + (row0 + 1u) * (inputs / 32u);
    for (uint j = lane; j < chunks; j += 32u) {
      const uint bits0 = w0[j], bits1 = w1[j];
      const float sc0 = as_type<float>(uint(s0[j >> 2]) << 23);
      const float sc1 = as_type<float>(uint(s1[j >> 2]) << 23);
      const float4 w0a = decode_e2m1_lo(bits0), w1a = decode_e2m1_lo(bits1);
      const float4 w0b = decode_e2m1_hi(bits0), w1b = decode_e2m1_hi(bits1);
#pragma unroll
      for (uint r = 0; r < Live; ++r) {
        const uint4 xv = xs[r][j];
        const float4 xa = float4(as_type<bfloat4>(xv.xy)), xb = float4(as_type<bfloat4>(xv.zw));
        a[r] += sc0 * (dot(xa, w0a) + dot(xb, w0b));
        b[r] += sc1 * (dot(xa, w1a) + dot(xb, w1b));
      }
    }
  } else {
    constexpr uint blocks = inputs / 32u;
    device const uint4 *w0 = reinterpret_cast<device const uint4 *>(expert_packed + row0 * (inputs / 2u));
    device const uint4 *w1 = reinterpret_cast<device const uint4 *>(expert_packed + (row0 + 1u) * (inputs / 2u));
    device const uchar *s0 = expert_scales + row0 * blocks;
    device const uchar *s1 = expert_scales + (row0 + 1u) * blocks;
    for (uint j = lane; j < blocks; j += 32u) {
      const uint4 wq0 = w0[j], wq1 = w1[j];
      const float sc0 = as_type<float>(uint(s0[j]) << 23);
      const float sc1 = as_type<float>(uint(s1[j]) << 23);
      float da[Live], db[Live];
#pragma unroll
      for (uint r = 0; r < Live; ++r) { da[r] = 0.0f; db[r] = 0.0f; }
#pragma unroll
      for (uint q = 0; q < 4u; ++q) {
        const uint bits0 = wq0[q], bits1 = wq1[q];
        const float4 w0a = decode_e2m1_lo(bits0), w1a = decode_e2m1_lo(bits1);
        const float4 w0b = decode_e2m1_hi(bits0), w1b = decode_e2m1_hi(bits1);
#pragma unroll
        for (uint r = 0; r < Live; ++r) {
          const uint4 xv = xs[r][j * 4u + q];
          const float4 xa = float4(as_type<bfloat4>(xv.xy)), xb = float4(as_type<bfloat4>(xv.zw));
          da[r] += dot(xa, w0a) + dot(xb, w0b);
          db[r] += dot(xa, w1a) + dot(xb, w1b);
        }
      }
#pragma unroll
      for (uint r = 0; r < Live; ++r) { a[r] += da[r] * sc0; b[r] += db[r] * sc1; }
    }
  }
#pragma unroll
  for (uint r = 0; r < Live; ++r) {
    const float va = simd_sum(a[r]), vb = simd_sum(b[r]);
    if (!lane) {
      const ulong dst = ulong(routes[r]) * outputs + col0;
      out[dst]      = Up ? bfloat(clamped_square(float(bfloat(va)))) : bfloat(va);
      out[dst + 1u] = Up ? bfloat(clamped_square(float(bfloat(vb)))) : bfloat(vb);
    }
  }
}

template<bool Up>
inline void latent_project(device const bfloat *x, device const uchar *expert_packed, device const uchar *expert_scales,
                           device bfloat *out, uint2 group, uint lane, uint sg) {
  const uint routes[1] = {group.y};
  latent_mxfp4_gemv<Up, 1>(x, expert_packed, expert_scales, routes, (group.x * 8u + sg) * 2u, out, lane);
}

#define LATENT_PROJECT(name, up) \
kernel void name(device const bfloat *x [[buffer(0)]], device const uchar *weight [[buffer(1)]], \
                 device const uchar *scale [[buffer(2)]], device const uint *route [[buffer(3)]], \
                 device bfloat *y [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]], \
                 uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) { \
  constexpr ulong kCodes = up ? ulong(LATENT_W1_CODES_BYTES) : ulong(LATENT_W2_CODES_BYTES); \
  constexpr ulong kScales = up ? ulong(LATENT_W1_SCALES_BYTES) : ulong(LATENT_W2_SCALES_BYTES); \
  const ulong e = ulong(route[g.y]); \
  latent_project<up>(x, weight + e * kCodes, scale + e * kScales, y, g, lane, sg); }
LATENT_PROJECT(latent_expand, true)
LATENT_PROJECT(latent_contract, false)

#define LATENT_PROJECT_STREAMED(name, up) \
kernel void name(device const bfloat *x [[buffer(0)]], device const uint *slot_table [[buffer(1)]], \
                 device const uint *route [[buffer(2)]], device bfloat *y [[buffer(3)]], \
                 constant ulong *chunk_addrs [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]], \
                 uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) { \
  device const uchar *ep, *es; \
  latent_streamed_ptrs<up>(slot_table, chunk_addrs, route[g.y], ep, es); \
  latent_project<up>(x, ep, es, y, g, lane, sg); }
LATENT_PROJECT_STREAMED(latent_expand_streamed, true)
LATENT_PROJECT_STREAMED(latent_contract_streamed, false)

template<bool Up, uint Live>
inline void latent_dedup_impl(device const bfloat *x, device const uchar *expert_packed,
                              device const uchar *expert_scales, device const uint *grouped_routes, uint start,
                              uint col0, device bfloat *out, uint lane) {
  uint routes[Live];
#pragma unroll
  for (uint r = 0; r < Live; ++r) routes[r] = grouped_routes[start + r];
  latent_mxfp4_gemv<Up, Live>(x, expert_packed, expert_scales, routes, col0, out, lane);
}

#define LATENT_DEDUP(name, up) \
kernel void name(device const bfloat *x [[buffer(0)]], device const uchar *weight [[buffer(1)]], \
                 device const uchar *scale [[buffer(2)]], device const uint *grouped_routes [[buffer(3)]], \
                 device const uint4 *tile_descs [[buffer(4)]], device bfloat *y [[buffer(5)]], \
                 uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], \
                 uint sg [[simdgroup_index_in_threadgroup]]) { \
  if (g.y >= tile_descs[0].y) return; \
  const uint4 desc = tile_descs[2 + g.y]; \
  const uint col0 = (g.x * 8u + sg) * 2u; \
  constexpr ulong kCodes = up ? ulong(LATENT_W1_CODES_BYTES) : ulong(LATENT_W2_CODES_BYTES); \
  constexpr ulong kScales = up ? ulong(LATENT_W1_SCALES_BYTES) : ulong(LATENT_W2_SCALES_BYTES); \
  device const uchar *ep = weight + ulong(desc.x) * kCodes; \
  device const uchar *es = scale + ulong(desc.x) * kScales; \
  if (desc.z == 1u) latent_dedup_impl<up, 1>(x, ep, es, grouped_routes, desc.y, col0, y, lane); \
  else if (desc.z == 2u) latent_dedup_impl<up, 2>(x, ep, es, grouped_routes, desc.y, col0, y, lane); \
  else if (desc.z == 3u) latent_dedup_impl<up, 3>(x, ep, es, grouped_routes, desc.y, col0, y, lane); \
  else latent_dedup_impl<up, 4>(x, ep, es, grouped_routes, desc.y, col0, y, lane); \
}
LATENT_DEDUP(latent_expand_dedup, true)
LATENT_DEDUP(latent_contract_dedup, false)

#define LATENT_DEDUP_STREAMED(name, up) \
kernel void name(device const bfloat *x [[buffer(0)]], device const uint *slot_table [[buffer(1)]], \
                 device const uint *grouped_routes [[buffer(2)]], device const uint4 *tile_descs [[buffer(3)]], \
                 device bfloat *y [[buffer(4)]], constant ulong *chunk_addrs [[buffer(5)]], \
                 uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], \
                 uint sg [[simdgroup_index_in_threadgroup]]) { \
  if (g.y >= tile_descs[0].y) return; \
  const uint4 desc = tile_descs[2 + g.y]; \
  const uint col0 = (g.x * 8u + sg) * 2u; \
  device const uchar *ep, *es; \
  latent_streamed_ptrs<up>(slot_table, chunk_addrs, desc.x, ep, es); \
  if (desc.z == 1u) latent_dedup_impl<up, 1>(x, ep, es, grouped_routes, desc.y, col0, y, lane); \
  else if (desc.z == 2u) latent_dedup_impl<up, 2>(x, ep, es, grouped_routes, desc.y, col0, y, lane); \
  else if (desc.z == 3u) latent_dedup_impl<up, 3>(x, ep, es, grouped_routes, desc.y, col0, y, lane); \
  else latent_dedup_impl<up, 4>(x, ep, es, grouped_routes, desc.y, col0, y, lane); \
}
LATENT_DEDUP_STREAMED(latent_expand_dedup_streamed, true)
LATENT_DEDUP_STREAMED(latent_contract_dedup_streamed, false)

kernel void latent_combine(device const bfloat *values [[buffer(0)]], device const float *weights [[buffer(1)]],
                           device const bfloat *norm [[buffer(2)]], device bfloat *out [[buffer(3)]],
                           uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float partial[8];
  float result[LATENT_WIDTH / 256];
  float square = 0;
  for (uint i = 0; i < LATENT_WIDTH / 256; ++i) {
    float sum = 0;
    for (uint j = 0; j < LATENT_ROUTES; ++j) {
      const uint route = row * LATENT_ROUTES + j;
      sum += weights[route] * float(values[route * LATENT_WIDTH + i * 256 + tid]);
    }
    result[i] = float(bfloat(sum));
    square += result[i] * result[i];
  }
  const float scale = rsqrt(text_reduce(square, partial, lane, sg) / LATENT_WIDTH + 1e-5f);
  for (uint i = 0; i < LATENT_WIDTH / 256; ++i)
    out[row * LATENT_WIDTH + i * 256 + tid] = bfloat(result[i] * scale * float(norm[i * 256 + tid]));
}

// Group routes contiguously by expert with tile descriptors (expert, start, count)
// and indirect dispatch arguments at tile_descs[0] (expand) and tile_descs[1] (contract).
// params = {route_count, max_rows_per_tile, expand_grid_x, contract_grid_x}.
kernel void latent_group(device const uint *routes [[buffer(0)]], device uint *grouped_routes [[buffer(1)]],
                         device uint4 *tile_descs [[buffer(2)]], constant uint4 &params [[buffer(3)]],
                         uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint count = params.x;
  const uint max_rows = params.y;
  threadgroup atomic_uint counts[LATENT_EXPERTS];
  threadgroup atomic_uint cursor[LATENT_EXPERTS];
  threadgroup uint row_tops[LATENT_EXPERTS / 32];
  threadgroup uint tile_tops[LATENT_EXPERTS / 32];
  atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = tid; i < count; i += LATENT_EXPERTS)
    atomic_fetch_add_explicit(&counts[routes[i]], 1u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint matches = atomic_load_explicit(&counts[tid], memory_order_relaxed);
  const uint blocks = (matches + max_rows - 1u) / max_rows;
  const uint row_inc = simd_prefix_inclusive_sum(matches);
  const uint tile_inc = simd_prefix_inclusive_sum(blocks);
  if (lane == 31) {
    row_tops[sg] = row_inc;
    tile_tops[sg] = tile_inc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint row_start = row_inc - matches;
  uint tile_start = tile_inc - blocks;
  for (uint j = 0; j < sg; ++j) {
    row_start += row_tops[j];
    tile_start += tile_tops[j];
  }
  if (!tid) {
    uint total_tiles = 0;
    for (uint j = 0; j < LATENT_EXPERTS / 32; ++j) total_tiles += tile_tops[j];
    tile_descs[0] = uint4(params.z, total_tiles, 1u, total_tiles);
    tile_descs[1] = uint4(params.w, total_tiles, 1u, count);
  }
  for (uint b = 0; b < blocks; ++b) {
    const uint s = row_start + b * max_rows;
    const uint n = min(max_rows, matches - b * max_rows);
    tile_descs[2 + tile_start + b] = uint4(tid, s, n, 0u);
  }
  atomic_store_explicit(&cursor[tid], row_start, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = tid; i < count; i += LATENT_EXPERTS) {
    const uint pos = atomic_fetch_add_explicit(&cursor[routes[i]], 1u, memory_order_relaxed);
    grouped_routes[pos] = i;
  }
}

// Fused router top-10 selection + expert grouping for decode/verify batches
// (rows = 2..16): 16 simdgroups (512 threads) compute routes for rows 0..rows-1
// in parallel, stage them in threadgroup memory, and build grouped_routes +
// indirect tile_descs without a device-memory barrier.
// params = {rows, max_rows_per_tile, expand_grid_x, contract_grid_x}.
kernel void latent_routes_group(device const float *logits [[buffer(0)]],
                                device const float *bias [[buffer(1)]],
                                device uint *experts [[buffer(2)]],
                                device float *weights [[buffer(3)]],
                                device uint *grouped_routes [[buffer(4)]],
                                device uint4 *tile_descs [[buffer(5)]],
                                constant uint4 &params [[buffer(6)]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint rows = params.x;
  const uint max_rows = params.y;
  const uint count = rows * LATENT_ROUTES;
  threadgroup uint tg_routes[16u * LATENT_ROUTES];
  threadgroup atomic_uint counts[LATENT_EXPERTS];
  threadgroup atomic_uint cursor[LATENT_EXPERTS];
  threadgroup uint row_tops[LATENT_EXPERTS / 32u];
  threadgroup uint tile_tops[LATENT_EXPERTS / 32u];
  atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
  if (sg < rows) {
    float scores[LATENT_EXPERTS / 32u];
    for (uint i = 0; i < LATENT_EXPERTS / 32u; ++i) {
      const uint e = i * 32u + lane;
      scores[i] = text_sigmoid(logits[sg * LATENT_EXPERTS + e]) + bias[e];
    }
    float sum = 0.0f;
    uint route[LATENT_ROUTES];
    float probability[LATENT_ROUTES];
    for (uint j = 0; j < LATENT_ROUTES; ++j) {
      float best = -INFINITY;
      uint expert = 0u;
      for (uint i = 0; i < LATENT_EXPERTS / 32u; ++i) {
        if (scores[i] > best) {
          best = scores[i];
          expert = i * 32u + lane;
        }
      }
      const float largest = simd_max(best);
      const uint index = simd_min(best == largest ? expert : LATENT_EXPERTS);
      route[j] = index;
      probability[j] = text_sigmoid(logits[sg * LATENT_EXPERTS + index]);
      sum += probability[j];
      if (lane == index % 32u) scores[index / 32u] = -INFINITY;
    }
    if (lane < LATENT_ROUTES) {
      const uint slot = sg * LATENT_ROUTES + lane;
      experts[slot] = route[lane];
      weights[slot] = 3.16f * probability[lane] / sum;
      tg_routes[slot] = route[lane];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = tid; i < count; i += LATENT_EXPERTS)
    atomic_fetch_add_explicit(&counts[tg_routes[i]], 1u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint matches = atomic_load_explicit(&counts[tid], memory_order_relaxed);
  const uint blocks = (matches + max_rows - 1u) / max_rows;
  const uint row_inc = simd_prefix_inclusive_sum(matches);
  const uint tile_inc = simd_prefix_inclusive_sum(blocks);
  if (lane == 31u) {
    row_tops[sg] = row_inc;
    tile_tops[sg] = tile_inc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint row_start = row_inc - matches;
  uint tile_start = tile_inc - blocks;
  for (uint j = 0; j < sg; ++j) {
    row_start += row_tops[j];
    tile_start += tile_tops[j];
  }
  if (!tid) {
    uint total_tiles = 0u;
    for (uint j = 0; j < LATENT_EXPERTS / 32u; ++j) total_tiles += tile_tops[j];
    tile_descs[0] = uint4(params.z, total_tiles, 1u, total_tiles);
    tile_descs[1] = uint4(params.w, total_tiles, 1u, count);
  }
  for (uint b = 0; b < blocks; ++b) {
    const uint s = row_start + b * max_rows;
    const uint n = min(max_rows, matches - b * max_rows);
    tile_descs[2u + tile_start + b] = uint4(tid, s, n, 0u);
  }
  atomic_store_explicit(&cursor[tid], row_start, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = tid; i < count; i += LATENT_EXPERTS) {
    const uint pos = atomic_fetch_add_explicit(&cursor[tg_routes[i]], 1u, memory_order_relaxed);
    grouped_routes[pos] = i;
  }
}

// Gather latent activations [rows, LATENT_WIDTH] into contiguous grouped order.
kernel void latent_gather_x(device const bfloat *x [[buffer(0)]], device const uint *grouped_routes [[buffer(1)]],
                            device bfloat *grouped_x [[buffer(2)]], uint g [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint kQuads = LATENT_WIDTH / 8; // 96
  if (tid < kQuads) {
    const uint row = grouped_routes[g] / LATENT_ROUTES;
    reinterpret_cast<device uint4 *>(grouped_x + ulong(g) * LATENT_WIDTH)[tid] =
        reinterpret_cast<device const uint4 *>(x + ulong(row) * LATENT_WIDTH)[tid];
  }
}

// Stage one MXFP4 block per column. Contraction shares the longer
// reduction across two simdgroups and reuses the stage for the scatter.
template<bool Up>
union LatentBatchStage {
  static constexpr ushort columns() { return Up ? LATENT_EXPAND_TILE : LATENT_CONTRACT_TILE; }
  alignas(16) bfloat w[columns() * 32];
  uint tile_routes[64];
};

template<bool Up, ushort M>
__attribute__((noinline)) void latent_batch_m(device bfloat *rows_x, device const uchar *expert_packed,
                                              device const uchar *expert_scales, device const uint *grouped_routes,
                                              uint col0, uint start, uint row_count,
                                              threadgroup LatentBatchStage<Up> &stage,
                                              uint tid, device bfloat *out) {
  constexpr uint inputs = Up ? LATENT_WIDTH : LATENT_HIDDEN;
  constexpr uint outputs = Up ? LATENT_HIDDEN : LATENT_WIDTH;
  constexpr ushort N = LatentBatchStage<Up>::columns(), K = 32;
  auto a = tensor(rows_x, dextents<int, 2>{int(inputs), int(M)}, array<int, 2>{1, int(inputs)});
  tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> bt(
      stage.w, dextents<int, 2>{int(K), int(N)}, array<int, 2>{1, int(K)});
  auto b = bt.template slice<K, N>(0, 0);
  constexpr auto descriptor = matmul2d_descriptor(M, N, K, false, true, false,
                                                   matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descriptor, execution_simdgroups<N / 32>> operation;
  auto accum = operation.template get_destination_cooperative_tensor<decltype(a.template slice<K, M>(0, 0)), decltype(b), float>();
#pragma unroll
  for (ushort i = 0; i < accum.get_capacity(); ++i) accum[i] = 0.0f;

  const ulong base = ulong(col0 + tid) * inputs;
  threadgroup bfloat4 *dst = reinterpret_cast<threadgroup bfloat4 *>(stage.w + tid * K);
  constexpr uint steps = inputs / K;
  uint4 words = *reinterpret_cast<device const uint4 *>(expert_packed + base / 2);
  uchar sc_byte = expert_scales[base / 32];

  for (uint s = 0; s < steps; ++s) {
    const float scale = as_type<float>(uint(sc_byte) << 23);
#pragma unroll
    for (uint q = 0; q < 4u; ++q) {
      dst[q * 2 + 0] = decode_mxfp4_4(words[q], scale);
      dst[q * 2 + 1] = decode_mxfp4_4(words[q] >> 16, scale);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (s + 1u < steps) {
      const ulong nbase = base + (s + 1u) * K;
      words = *reinterpret_cast<device const uint4 *>(expert_packed + nbase / 2);
      sc_byte = expert_scales[nbase / 32];
    }
    auto as = a.template slice<K, M>(int(s * K), 0);
    operation.run(as, b, accum);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if constexpr (!Up) {
    if (tid < row_count) stage.tile_routes[tid] = grouped_routes[start + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
#pragma unroll
  for (ushort i = 0; i < accum.get_capacity(); ++i) {
    if (!accum.is_valid_element(i)) continue;
    const auto index = accum.get_multidimensional_index(i);
    const uint r = index[1];
    if (r >= row_count) continue;
    const bfloat value = bfloat(accum[i]);
    const uint col = col0 + index[0];
    if constexpr (Up) {
      out[ulong(start + r) * outputs + col] = bfloat(clamped_square(float(value)));
    } else {
      out[ulong(stage.tile_routes[r]) * outputs + col] = value;
    }
  }
}

#define LATENT_BATCH(name, up) \
kernel void name(device bfloat *x [[buffer(0)]], device const uchar *weight [[buffer(1)]], \
                 device const uchar *scale [[buffer(2)]], device const uint *grouped_routes [[buffer(3)]], \
                 device const uint4 *tile_descs [[buffer(4)]], device bfloat *y [[buffer(5)]], \
                 uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { \
  threadgroup LatentBatchStage<up> stage; \
  if (g.y >= tile_descs[0].y) return; \
  const uint4 desc = tile_descs[2 + g.y]; \
  constexpr uint inputs = up ? LATENT_WIDTH : LATENT_HIDDEN; \
  constexpr ulong kCodes = up ? ulong(LATENT_W1_CODES_BYTES) : ulong(LATENT_W2_CODES_BYTES); \
  constexpr ulong kScales = up ? ulong(LATENT_W1_SCALES_BYTES) : ulong(LATENT_W2_SCALES_BYTES); \
  device const uchar *ep = weight + ulong(desc.x) * kCodes; \
  device const uchar *es = scale + ulong(desc.x) * kScales; \
  device bfloat *rx = x + ulong(desc.y) * inputs; \
  const uint col0 = g.x * LatentBatchStage<up>::columns(); \
  if (desc.z <= 8u)       latent_batch_m<up, 8>(rx, ep, es, grouped_routes, col0, desc.y, desc.z, stage, tid, y); \
  else if (desc.z <= 16u) latent_batch_m<up, 16>(rx, ep, es, grouped_routes, col0, desc.y, desc.z, stage, tid, y); \
  else if (desc.z <= 32u) latent_batch_m<up, 32>(rx, ep, es, grouped_routes, col0, desc.y, desc.z, stage, tid, y); \
  else if (desc.z <= 48u) latent_batch_m<up, 48>(rx, ep, es, grouped_routes, col0, desc.y, desc.z, stage, tid, y); \
  else                    latent_batch_m<up, 64>(rx, ep, es, grouped_routes, col0, desc.y, desc.z, stage, tid, y); \
}
LATENT_BATCH(latent_expand_batch, true)
LATENT_BATCH(latent_contract_batch, false)

#define LATENT_BATCH_STREAMED(name, up) \
kernel void name(device bfloat *x [[buffer(0)]], device const uint *slot_table [[buffer(1)]], \
                 device const uint *grouped_routes [[buffer(2)]], device const uint4 *tile_descs [[buffer(3)]], \
                 device bfloat *y [[buffer(4)]], constant ulong *chunk_addrs [[buffer(5)]], \
                 uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { \
  threadgroup LatentBatchStage<up> stage; \
  if (g.y >= tile_descs[0].y) return; \
  const uint4 desc = tile_descs[2 + g.y]; \
  constexpr uint inputs = up ? LATENT_WIDTH : LATENT_HIDDEN; \
  device const uchar *ep, *es; \
  latent_streamed_ptrs<up>(slot_table, chunk_addrs, desc.x, ep, es); \
  device bfloat *rx = x + ulong(desc.y) * inputs; \
  const uint col0 = g.x * LatentBatchStage<up>::columns(); \
  if (desc.z <= 8u)       latent_batch_m<up, 8>(rx, ep, es, grouped_routes, col0, desc.y, desc.z, stage, tid, y); \
  else if (desc.z <= 16u) latent_batch_m<up, 16>(rx, ep, es, grouped_routes, col0, desc.y, desc.z, stage, tid, y); \
  else if (desc.z <= 32u) latent_batch_m<up, 32>(rx, ep, es, grouped_routes, col0, desc.y, desc.z, stage, tid, y); \
  else if (desc.z <= 48u) latent_batch_m<up, 48>(rx, ep, es, grouped_routes, col0, desc.y, desc.z, stage, tid, y); \
  else                    latent_batch_m<up, 64>(rx, ep, es, grouped_routes, col0, desc.y, desc.z, stage, tid, y); \
}
LATENT_BATCH_STREAMED(latent_expand_batch_streamed, true)
LATENT_BATCH_STREAMED(latent_contract_batch_streamed, false)

// Prediction pairs the next embedding with the preceding target readout.
// Both halves have their own RMS scale.
kernel void prediction_pair(device const uint *tokens [[buffer(0)]], device const bfloat *table [[buffer(1)]],
                            device const bfloat *hidden [[buffer(2)]], device const bfloat *norm_e [[buffer(3)]],
                            device const bfloat *norm_h [[buffer(4)]], device bfloat *pair [[buffer(5)]],
                            uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float partial[8];
  device const bfloat *x = group.x ? hidden + group.y * WIDE_WIDTH : table + tokens[group.y] * WIDE_WIDTH;
  device const bfloat *norm = group.x ? norm_h : norm_e;
  float square = 0;
  for (uint c = tid; c < WIDE_WIDTH; c += 256) square += float(x[c]) * float(x[c]);
  const float scale = rsqrt(text_reduce(square, partial, lane, sg) / WIDE_WIDTH + 1e-5f);
  for (uint c = tid; c < WIDE_WIDTH; c += 256)
    pair[(2 * group.y + group.x) * WIDE_WIDTH + c] = bfloat(float(x[c]) * scale * float(norm[c]));
}

template<typename ScaleT>
inline void prediction_pair_q8_impl(device const uint *tokens, device const char *codes, device const ScaleT *scales,
                                    device const bfloat *hidden, device const bfloat *norm_e,
                                    device const bfloat *norm_h, device bfloat *pair, threadgroup float *partial,
                                    uint2 group, uint tid, uint lane, uint sg) {
  device const bfloat *norm = group.x ? norm_h : norm_e;
  float vals[WIDE_WIDTH / 256];
  float square = 0;
  if (group.x) {
    device const bfloat *x = hidden + ulong(group.y) * WIDE_WIDTH;
    for (uint i = 0; i < WIDE_WIDTH / 256; ++i) {
      const float v = float(x[i * 256u + tid]);
      vals[i] = v;
      square += v * v;
    }
  } else {
    const ulong row = ulong(tokens[group.y]);
    device const char *c_row = codes + row * WIDE_WIDTH;
    device const ScaleT *s_row = scales + row * (WIDE_WIDTH / 32u);
    for (uint i = 0; i < WIDE_WIDTH / 256; ++i) {
      const uint c = i * 256u + tid;
      const float v = float(bfloat(float(c_row[c]) * float(s_row[c >> 5])));
      vals[i] = v;
      square += v * v;
    }
  }
  const float scale = rsqrt(text_reduce(square, partial, lane, sg) / WIDE_WIDTH + 1e-5f);
  for (uint i = 0; i < WIDE_WIDTH / 256; ++i) {
    const uint c = i * 256u + tid;
    pair[(2 * group.y + group.x) * WIDE_WIDTH + c] = bfloat(vals[i] * scale * float(norm[c]));
  }
}

kernel void prediction_pair_q8(device const uint *tokens [[buffer(0)]], device const char *codes [[buffer(1)]],
                               device const bfloat *scales [[buffer(2)]], device const bfloat *hidden [[buffer(3)]],
                               device const bfloat *norm_e [[buffer(4)]], device const bfloat *norm_h [[buffer(5)]],
                               device bfloat *pair [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float partial[8];
  prediction_pair_q8_impl(tokens, codes, scales, hidden, norm_e, norm_h, pair, partial, group, tid, lane, sg);
}

kernel void prediction_pair_q8_f16(device const uint *tokens [[buffer(0)]], device const char *codes [[buffer(1)]],
                                   device const half *scales [[buffer(2)]], device const bfloat *hidden [[buffer(3)]],
                                   device const bfloat *norm_e [[buffer(4)]], device const bfloat *norm_h [[buffer(5)]],
                                   device bfloat *pair [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float partial[8];
  prediction_pair_q8_impl(tokens, codes, scales, hidden, norm_e, norm_h, pair, partial, group, tid, lane, sg);
}

kernel void prediction_norm(device const bfloat *row [[buffer(0)]], device const bfloat *norm [[buffer(1)]],
                            device bfloat *out [[buffer(2)]], uint r [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float partial[8];
  float square = 0;
  for (uint c = tid; c < WIDE_WIDTH; c += 256) {
    const float x = float(row[r * WIDE_WIDTH + c]);
    square += x * x;
  }
  const float scale = rsqrt(text_reduce(square, partial, lane, sg) / WIDE_WIDTH + 1e-5f);
  for (uint c = tid; c < WIDE_WIDTH; c += 256)
    out[r * WIDE_WIDTH + c] = bfloat(float(row[r * WIDE_WIDTH + c]) * scale * float(norm[c]));
}

// Pack each lane's anchor token and drafted proposals into contiguous target verify IDs.
// meta[l] = {targetRowOffset, proposals, predSlot, predCount}.
kernel void pack_verify_ids(device const uint *anchor_ids [[buffer(0)]], device const uint *draft_ids [[buffer(1)]],
                            device const uint4 *meta [[buffer(2)]], device uint *target_ids [[buffer(3)]],
                            constant uint &lanes [[buffer(4)]], uint tid [[thread_index_in_threadgroup]]) {
  if (tid >= lanes) return;
  const uint4 m = meta[tid];
  target_ids[m.x] = anchor_ids[tid];
  for (uint j = 0; j < m.y; ++j) target_ids[m.x + 1u + j] = draft_ids[(j + 1u) * m.w + m.z];
}

// Pack anchor + up to m.y DFlash2 tree tokens (clamped to tree_sizes[tid]) into target_ids.
// meta[p] = {dstRowOff, proposals, treeStride, 0}.
kernel void pack_dflash_verify_ids(device const uint *tree_tokens [[buffer(0)]],
                                   device const uint *tree_sizes [[buffer(1)]],
                                   device const uint4 *meta [[buffer(2)]], device uint *target_ids [[buffer(3)]],
                                   constant uint &lanes [[buffer(4)]], uint tid [[thread_index_in_threadgroup]]) {
  if (tid >= lanes) return;
  const uint4 m = meta[tid];
  const uint base = tid * m.z;
  const uint anchor = tree_tokens[base];
  const uint avail = tree_sizes[tid];
  target_ids[m.x] = anchor;
  for (uint j = 0; j < m.y; ++j)
    target_ids[m.x + 1u + j] = (j + 1u < avail) ? tree_tokens[base + 1u + j] : anchor;
}

// Pack per-lane (token, target readout) rows for batched MTP KV-cache rebuild.
// meta[l] = {dstRowOff, srcRowOff, count, (skip << 31) | laneIndex}.
kernel void pack_mtp_cache_rows(device const uint *target_ids [[buffer(0)]],
                                device const bfloat *batch_readout [[buffer(1)]],
                                device const bfloat *prev_readouts [[buffer(2)]],
                                device const uint4 *meta [[buffer(3)]], device uint *mtp_tokens [[buffer(4)]],
                                device bfloat *mtp_hidden [[buffer(5)]], constant TextPackCacheParams &p [[buffer(6)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
  const uint k = group.x;
  const uint l = group.y;
  if (l >= p.lanes) return;
  const uint4 m = meta[l];
  if (k >= m.z) return;
  const uint skip = m.w >> 31;
  const uint lane_idx = m.w & 0x7fffffffu;
  const uint dst_row = m.x + k;
  if (!tid) mtp_tokens[dst_row] = target_ids[m.y + k + skip];
  device const bfloat *src = (!skip && k == 0u) ? (prev_readouts + ulong(lane_idx) * p.width)
                                                : (batch_readout + ulong(m.y + k - (1u - skip)) * p.width);
  device const uint4 *src4 = reinterpret_cast<device const uint4 *>(src);
  device uint4 *dst4 = reinterpret_cast<device uint4 *>(mtp_hidden + ulong(dst_row) * p.width);
  const uint quads = p.width / 8u;
  for (uint q = tid; q < quads; q += 256u) dst4[q] = src4[q];
}

// Gather selected BF16 rows into a contiguous destination buffer.
kernel void gather_bf16_rows(device const bfloat *src [[buffer(0)]], device const uint *indices [[buffer(1)]],
                             device bfloat *dst [[buffer(2)]], constant uint &width [[buffer(3)]],
                             uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  const uint src_row = indices[group];
  device const uint4 *src4 = reinterpret_cast<device const uint4 *>(src + ulong(src_row) * width);
  device uint4 *dst4 = reinterpret_cast<device uint4 *>(dst + ulong(group) * width);
  const uint quads = width / 8u;
  for (uint q = tid; q < quads; q += 256u) dst4[q] = src4[q];
}

