#include "metal/kernels/common/text_common.h"

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

template<class OutT, uint Ep>
inline void text_store_ep(device OutT *dst, float s) {
  if constexpr (Ep == 1u) {
    *dst = OutT(clamped_square(float(bfloat(s))));
  } else if constexpr (Ep == 2u) {
    *dst = OutT(float(*dst) + float(bfloat(s)));
  } else {
    *dst = OutT(s);
  }
}

// High-bandwidth BF16/FP32 register GEMV for decode/verify rows 1..8:
// 4 simdgroups x 1 output column per TG (grid = ceil(N/4)) keeps low register
// pressure, full occupancy on narrow projections (N=512..768), and bit-identical
// accumulation across all row counts 1..8.
template<uint Rows, class Store>
inline void text_project_single_fn(device const bfloat *x, device const bfloat *weight, uint inputs, uint outputs,
                                   uint group, uint lane, uint sg, Store store) {
  const uint col = group * 4u + sg;
  if (col >= outputs) return;
  const uint chunks = inputs / 8u;
  device const uint4 *xb = reinterpret_cast<device const uint4 *>(x);
  device const uint4 *w = reinterpret_cast<device const uint4 *>(weight + ulong(col) * inputs);
  float a[Rows];
#pragma unroll
  for (uint r = 0; r < Rows; ++r) a[r] = 0.0f;
  for (uint j = lane; j < chunks; j += 32u) {
    const uint4 wv = w[j];
    const float4 wa = float4(as_type<bfloat4>(wv.xy)), wb = float4(as_type<bfloat4>(wv.zw));
#pragma unroll
    for (uint r = 0; r < Rows; ++r) {
      const uint4 xv = xb[r * chunks + j];
      a[r] += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb);
    }
  }
#pragma unroll
  for (uint r = 0; r < Rows; ++r) {
    const float s = simd_sum(a[r]);
    if (!lane) store(r, col, s);
  }
}

template<uint Rows, class OutT, uint Ep>
inline void text_project_single(device const bfloat *x, device const bfloat *weight, device OutT *y,
                                constant TextProjectionParams &p, uint group, uint lane, uint sg) {
  text_project_single_fn<Rows>(x, weight, p.inputs, p.outputs, group, lane, sg,
                               [&](uint r, uint c, float s) { text_store_ep<OutT, Ep>(y + ulong(r) * p.outputs + c, s); });
}

template<uint Rows, class Out0, class Out1>
inline void text_project_split2(device const bfloat *x, device const bfloat *weight, device Out0 *y0, device Out1 *y1,
                                constant TextSplit2Params &p, uint group, uint lane, uint sg) {
  text_project_single_fn<Rows>(x, weight, p.inputs, p.out0 + p.out1, group, lane, sg, [&](uint r, uint c, float s) {
    if (c < p.out0) y0[ulong(r) * p.out0 + c] = Out0(s);
    else y1[ulong(r) * p.out1 + (c - p.out0)] = Out1(s);
  });
}

template<uint Rows>
inline void text_project_split3(device const bfloat *x, device const bfloat *weight, device bfloat *y0,
                                device bfloat *y1, device bfloat *y2, constant TextSplit3Params &p, uint group,
                                uint lane, uint sg) {
  const uint split1 = p.out0 + p.out1;
  text_project_single_fn<Rows>(x, weight, p.inputs, split1 + p.out2, group, lane, sg, [&](uint r, uint c, float s) {
    if (c < p.out0) y0[ulong(r) * p.out0 + c] = bfloat(s);
    else if (c < split1) y1[ulong(r) * p.out1 + (c - p.out0)] = bfloat(s);
    else y2[ulong(r) * p.out2 + (c - split1)] = bfloat(s);
  });
}

#define TEXT_PROJECT_SINGLE(name, R, OutT, Ep) \
kernel void name(device const bfloat *x [[buffer(0)]], device const bfloat *weight [[buffer(1)]], \
                 device OutT *y [[buffer(2)]], constant TextProjectionParams &p [[buffer(3)]], \
                 uint g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], \
                 uint sg [[simdgroup_index_in_threadgroup]]) { text_project_single<R, OutT, Ep>(x, weight, y, p, g, lane, sg); }
#define TEXT_PROJECT_SPLIT2(name, R, Out0, Out1) \
kernel void name(device const bfloat *x [[buffer(0)]], device const bfloat *weight [[buffer(1)]], \
                 device Out0 *y0 [[buffer(2)]], device Out1 *y1 [[buffer(3)]], \
                 constant TextSplit2Params &p [[buffer(4)]], uint g [[threadgroup_position_in_grid]], \
                 uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) { \
  text_project_split2<R, Out0, Out1>(x, weight, y0, y1, p, g, lane, sg); }
#define TEXT_PROJECT_SPLIT3(name, R) \
kernel void name(device const bfloat *x [[buffer(0)]], device const bfloat *weight [[buffer(1)]], \
                 device bfloat *y0 [[buffer(2)]], device bfloat *y1 [[buffer(3)]], device bfloat *y2 [[buffer(4)]], \
                 constant TextSplit3Params &p [[buffer(5)]], uint g [[threadgroup_position_in_grid]], \
                 uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) { \
  text_project_split3<R>(x, weight, y0, y1, y2, p, g, lane, sg); }
#define TEXT_PROJECT_BF16_FAMILY(prefix, OutT, Ep) \
  TEXT_PROJECT_SINGLE(prefix##1, 1, OutT, Ep) TEXT_PROJECT_SINGLE(prefix##2, 2, OutT, Ep) \
  TEXT_PROJECT_SINGLE(prefix##3, 3, OutT, Ep) TEXT_PROJECT_SINGLE(prefix##4, 4, OutT, Ep) \
  TEXT_PROJECT_SINGLE(prefix##5, 5, OutT, Ep) TEXT_PROJECT_SINGLE(prefix##6, 6, OutT, Ep) \
  TEXT_PROJECT_SINGLE(prefix##7, 7, OutT, Ep) TEXT_PROJECT_SINGLE(prefix##8, 8, OutT, Ep)
#define TEXT_PROJECT_SPLIT2_FAMILY(prefix, Out0, Out1) \
  TEXT_PROJECT_SPLIT2(prefix##1, 1, Out0, Out1) TEXT_PROJECT_SPLIT2(prefix##2, 2, Out0, Out1) \
  TEXT_PROJECT_SPLIT2(prefix##3, 3, Out0, Out1) TEXT_PROJECT_SPLIT2(prefix##4, 4, Out0, Out1) \
  TEXT_PROJECT_SPLIT2(prefix##5, 5, Out0, Out1) TEXT_PROJECT_SPLIT2(prefix##6, 6, Out0, Out1) \
  TEXT_PROJECT_SPLIT2(prefix##7, 7, Out0, Out1) TEXT_PROJECT_SPLIT2(prefix##8, 8, Out0, Out1)
TEXT_PROJECT_BF16_FAMILY(text_project_bf16_r, bfloat, 0)
TEXT_PROJECT_BF16_FAMILY(text_project_bf16_relu2_r, bfloat, 1)
TEXT_PROJECT_BF16_FAMILY(text_project_bf16_add_r, bfloat, 2)
TEXT_PROJECT_BF16_FAMILY(text_project_f32_r, float, 0)
TEXT_PROJECT_SPLIT2_FAMILY(text_project_bf16_split_f32_bf16_r, float, bfloat)
TEXT_PROJECT_SPLIT2_FAMILY(text_project_bf16_split2_r, bfloat, bfloat)
TEXT_PROJECT_SPLIT3(text_project_bf16_split3_r1, 1) TEXT_PROJECT_SPLIT3(text_project_bf16_split3_r2, 2)
TEXT_PROJECT_SPLIT3(text_project_bf16_split3_r3, 3) TEXT_PROJECT_SPLIT3(text_project_bf16_split3_r4, 4)
TEXT_PROJECT_SPLIT3(text_project_bf16_split3_r5, 5) TEXT_PROJECT_SPLIT3(text_project_bf16_split3_r6, 6)
TEXT_PROJECT_SPLIT3(text_project_bf16_split3_r7, 7) TEXT_PROJECT_SPLIT3(text_project_bf16_split3_r8, 8)

// ============================================================================
// Q8_0 trunk projections: symmetric block-32 int8 codes with BF16 scales
// (1.0625 B/weight, <0.06% rel RMSE vs BF16).
// 4 simdgroups x 1 output column per TG (grid = ceil(N/4)) unpacks 8 weights
// (2x char4) per step and reuses them across all live rows 1..8 without spill.
// ============================================================================

template<uint Rows, class Store>
inline void text_project_q8_single_fn(device const bfloat *x, device const uchar *codes, device const bfloat *scales,
                                      uint inputs, uint outputs, uint group, uint lane, uint sg, Store store) {
  const uint col = group * 4u + sg;
  if (col >= outputs) return;
  const uint blocks = inputs / 32u;
  const uint row_quads = blocks * 4u;
  device const uint4 *xb = reinterpret_cast<device const uint4 *>(x);
  device const uint4 *w = reinterpret_cast<device const uint4 *>(codes + ulong(col) * inputs);
  device const bfloat *s = scales + ulong(col) * blocks;
  float a[Rows];
#pragma unroll
  for (uint r = 0; r < Rows; ++r) a[r] = 0.0f;
  for (uint j = lane; j < blocks; j += 32u) {
    const uint4 w_lo = w[j * 2u + 0u], w_hi = w[j * 2u + 1u];
    const float sc = float(s[j]);
    const uint q0 = j * 4u;
    if constexpr (Rows == 1u) {
      a[0] += q8_dot_block(xb + q0, w_lo, w_hi) * sc;
    } else {
      float d[Rows];
#pragma unroll
      for (uint r = 0; r < Rows; ++r) d[r] = 0.0f;
      auto quad = [&](uint q, uint wx, uint wy) {
        const float4 wa = float4(as_type<char4>(wx)), wb = float4(as_type<char4>(wy));
#pragma unroll
        for (uint r = 0; r < Rows; ++r) {
          const uint4 xv = xb[r * row_quads + q0 + q];
          d[r] += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb);
        }
      };
      quad(0u, w_lo.x, w_lo.y);
      quad(1u, w_lo.z, w_lo.w);
      quad(2u, w_hi.x, w_hi.y);
      quad(3u, w_hi.z, w_hi.w);
#pragma unroll
      for (uint r = 0; r < Rows; ++r) a[r] += d[r] * sc;
    }
  }
#pragma unroll
  for (uint r = 0; r < Rows; ++r) {
    const float v = simd_sum(a[r]);
    if (!lane) store(r, col, v);
  }
}

template<uint Rows, class OutT, uint Ep>
inline void text_project_q8_ep(device const bfloat *x, device const uchar *codes, device const bfloat *scales,
                               device OutT *y, constant TextProjectionParams &p, uint group, uint lane, uint sg) {
  text_project_q8_single_fn<Rows>(x, codes, scales, p.inputs, p.outputs, group, lane, sg,
                                  [&](uint r, uint c, float s) { text_store_ep<OutT, Ep>(y + ulong(r) * p.outputs + c, s); });
}

template<uint Rows>
inline void text_project_q8_split3_impl(device const bfloat *x, device const uchar *codes, device const bfloat *scales,
                                        device bfloat *y0, device bfloat *y1, device bfloat *y2,
                                        constant TextSplit3Params &p, uint group, uint lane, uint sg) {
  const uint split1 = p.out0 + p.out1;
  text_project_q8_single_fn<Rows>(x, codes, scales, p.inputs, split1 + p.out2, group, lane, sg,
                                  [&](uint r, uint c, float s) {
                                    if (c < p.out0) y0[ulong(r) * p.out0 + c] = bfloat(s);
                                    else if (c < split1) y1[ulong(r) * p.out1 + (c - p.out0)] = bfloat(s);
                                    else y2[ulong(r) * p.out2 + (c - split1)] = bfloat(s);
                                  });
}

#define TEXT_PROJECT_Q8(name, R, OutT, Ep) \
kernel void name(device const bfloat *x [[buffer(0)]], device const uchar *codes [[buffer(1)]], \
                 device const bfloat *scales [[buffer(2)]], device OutT *y [[buffer(3)]], \
                 constant TextProjectionParams &p [[buffer(4)]], uint g [[threadgroup_position_in_grid]], \
                 uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) { \
  text_project_q8_ep<R, OutT, Ep>(x, codes, scales, y, p, g, lane, sg); }
#define TEXT_PROJECT_Q8_FAMILY(prefix, OutT, Ep) \
  TEXT_PROJECT_Q8(prefix##1, 1, OutT, Ep) TEXT_PROJECT_Q8(prefix##2, 2, OutT, Ep) \
  TEXT_PROJECT_Q8(prefix##3, 3, OutT, Ep) TEXT_PROJECT_Q8(prefix##4, 4, OutT, Ep) \
  TEXT_PROJECT_Q8(prefix##5, 5, OutT, Ep) TEXT_PROJECT_Q8(prefix##6, 6, OutT, Ep) \
  TEXT_PROJECT_Q8(prefix##7, 7, OutT, Ep) TEXT_PROJECT_Q8(prefix##8, 8, OutT, Ep)
#define TEXT_PROJECT_Q8_SPLIT3(name, R) \
kernel void name(device const bfloat *x [[buffer(0)]], device const uchar *codes [[buffer(1)]], \
                 device const bfloat *scales [[buffer(2)]], device bfloat *y0 [[buffer(3)]], \
                 device bfloat *y1 [[buffer(4)]], device bfloat *y2 [[buffer(5)]], \
                 constant TextSplit3Params &p [[buffer(6)]], uint g [[threadgroup_position_in_grid]], \
                 uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) { \
  text_project_q8_split3_impl<R>(x, codes, scales, y0, y1, y2, p, g, lane, sg); }
TEXT_PROJECT_Q8_FAMILY(text_project_q8_r, bfloat, 0)
TEXT_PROJECT_Q8_FAMILY(text_project_q8_f32_r, float, 0)
TEXT_PROJECT_Q8_FAMILY(text_project_q8_relu2_r, bfloat, 1)
TEXT_PROJECT_Q8_FAMILY(text_project_q8_add_r, bfloat, 2)
TEXT_PROJECT_Q8_SPLIT3(text_project_q8_split3_r1, 1) TEXT_PROJECT_Q8_SPLIT3(text_project_q8_split3_r2, 2)
TEXT_PROJECT_Q8_SPLIT3(text_project_q8_split3_r3, 3) TEXT_PROJECT_Q8_SPLIT3(text_project_q8_split3_r4, 4)
TEXT_PROJECT_Q8_SPLIT3(text_project_q8_split3_r5, 5) TEXT_PROJECT_Q8_SPLIT3(text_project_q8_split3_r6, 6)
TEXT_PROJECT_Q8_SPLIT3(text_project_q8_split3_r7, 7) TEXT_PROJECT_Q8_SPLIT3(text_project_q8_split3_r8, 8)

// Long prefills share one expansion across all row tiles. Match the tiled
// path's rounding to BF16 after multiplying by the block's scale.
kernel void text_unpack_q8(device const char4 *codes [[buffer(0)]], device const bfloat *scales [[buffer(1)]],
                           device bfloat4 *weights [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  weights[i] = bfloat4(float4(codes[i]) * float(scales[i / 8]));
}

// Q8_0 prefill MPP tile (M in {16, 64}, N=64, K=64, 4 SGs):
// 8 KiB single-buffered BF16 weight stage + software-pipelined prefetch.
template<ushort M, ushort N, ushort SGs, uint Ep = 0u>
inline void text_project_q8_tile_impl(device bfloat *x, device const uchar *codes, device const bfloat *scales,
                                      device bfloat *y, constant TextProjectionParams &p,
                                      threadgroup bfloat *w_stage, uint2 g, uint tid) {
  const uint c0 = g.x * uint(N);
  const uint r0 = g.y * M;
  if (r0 >= p.rows || c0 >= p.outputs) return;
  auto a = tensor(x + ulong(r0) * p.inputs, dextents<int, 2>{int(p.inputs), int(M)}, array<int, 2>{1, int(p.inputs)});
  tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> bt(w_stage, dextents<int, 2>{64, int(N)}, array<int, 2>{1, 64});
  auto b = bt.template slice<64, N>(0, 0);
  constexpr auto desc = matmul2d_descriptor(M, N, 64, false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<SGs>> op;
  auto acc = op.template get_destination_cooperative_tensor<decltype(a.template slice<64, M>(0, 0)), decltype(b), float>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

  const uint col_local = tid >> 1;
  const uint half_k = tid & 1u;
  const uint blocks = p.inputs / 32u;
  const ulong row_idx = ulong(c0 + col_local);
  device const uint4 *w_q = reinterpret_cast<device const uint4 *>(codes + row_idx * p.inputs);
  device const bfloat *s_row = scales + row_idx * blocks;
  threadgroup bfloat4 *dst = reinterpret_cast<threadgroup bfloat4 *>(w_stage + col_local * 64u + half_k * 32u);
  const uint steps = p.inputs / 64u;

  uint4 lo = w_q[half_k * 2u + 0u];
  uint4 hi = w_q[half_k * 2u + 1u];
  bfloat sc_bf = s_row[half_k];

  for (uint s = 0; s < steps; ++s) {
    const float fsc = float(sc_bf);
    dst[0] = bfloat4(float4(as_type<char4>(lo.x)) * fsc);
    dst[1] = bfloat4(float4(as_type<char4>(lo.y)) * fsc);
    dst[2] = bfloat4(float4(as_type<char4>(lo.z)) * fsc);
    dst[3] = bfloat4(float4(as_type<char4>(lo.w)) * fsc);
    dst[4] = bfloat4(float4(as_type<char4>(hi.x)) * fsc);
    dst[5] = bfloat4(float4(as_type<char4>(hi.y)) * fsc);
    dst[6] = bfloat4(float4(as_type<char4>(hi.z)) * fsc);
    dst[7] = bfloat4(float4(as_type<char4>(hi.w)) * fsc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (s + 1u < steps) {
      const uint blk = (s + 1u) * 2u + half_k;
      lo = w_q[blk * 2u + 0u];
      hi = w_q[blk * 2u + 1u];
      sc_bf = s_row[blk];
    }
    auto as = a.template slice<64, M>(int(s * 64u), 0);
    op.run(as, b, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    const auto idx = acc.get_multidimensional_index(i);
    const uint row = r0 + uint(idx[1]);
    if (row < p.rows) text_store_ep<bfloat, Ep>(y + ulong(row) * p.outputs + c0 + uint(idx[0]), acc[i]);
  }
}

kernel void text_project_q8_m16(device bfloat *x [[buffer(0)]], device const uchar *codes [[buffer(1)]],
                                device const bfloat *scales [[buffer(2)]], device bfloat *y [[buffer(3)]],
                                constant TextProjectionParams &p [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
  alignas(16) threadgroup bfloat w_stage[64 * 64]; // 8 KiB
  text_project_q8_tile_impl<16, 64, 4, 0>(x, codes, scales, y, p, w_stage, g, tid);
}

kernel void text_project_q8_m64(device bfloat *x [[buffer(0)]], device const uchar *codes [[buffer(1)]],
                                device const bfloat *scales [[buffer(2)]], device bfloat *y [[buffer(3)]],
                                constant TextProjectionParams &p [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
  alignas(16) threadgroup bfloat w_stage[64 * 64]; // 8 KiB
  text_project_q8_tile_impl<64, 64, 4, 0>(x, codes, scales, y, p, w_stage, g, tid);
}

// Generic Q8_0 projection fallback for unaligned outputs or unpadded inputs.
template<class OutT>
inline void text_project_q8_generic_impl(device const bfloat *x, device const uchar *codes, device const bfloat *scales,
                                         device OutT *y, constant TextProjectionParams &p, uint2 group, uint lane,
                                         uint sg) {
  const uint col = group.x * 8u + sg;
  if (col >= p.outputs) return;
  const uint row0 = group.y * 8u;
  if (row0 >= p.rows) return;
  const uint live = min(8u, p.rows - row0);
  const uint blocks = p.inputs / 32u;
  const uint row_quads = blocks * 4u;
  device const uint4 *xb = reinterpret_cast<device const uint4 *>(x + ulong(row0) * p.inputs);
  device const uint4 *w = reinterpret_cast<device const uint4 *>(codes + ulong(col) * p.inputs);
  device const bfloat *s = scales + ulong(col) * blocks;
  float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
  for (uint j = lane; j < blocks; j += 32u) {
    const uint4 w_lo = w[j * 2u + 0u], w_hi = w[j * 2u + 1u];
    const float sc = float(s[j]);
    const uint q0 = j * 4u;
    a0 += q8_dot_block(xb + q0, w_lo, w_hi) * sc;
    if (live > 1u) a1 += q8_dot_block(xb + row_quads + q0, w_lo, w_hi) * sc;
    if (live > 2u) a2 += q8_dot_block(xb + 2u * row_quads + q0, w_lo, w_hi) * sc;
    if (live > 3u) a3 += q8_dot_block(xb + 3u * row_quads + q0, w_lo, w_hi) * sc;
    if (live > 4u) a4 += q8_dot_block(xb + 4u * row_quads + q0, w_lo, w_hi) * sc;
    if (live > 5u) a5 += q8_dot_block(xb + 5u * row_quads + q0, w_lo, w_hi) * sc;
    if (live > 6u) a6 += q8_dot_block(xb + 6u * row_quads + q0, w_lo, w_hi) * sc;
    if (live > 7u) a7 += q8_dot_block(xb + 7u * row_quads + q0, w_lo, w_hi) * sc;
  }
  { const float v = simd_sum(a0); if (!lane) y[ulong(row0 + 0u) * p.outputs + col] = OutT(v); }
  if (live > 1u) { const float v = simd_sum(a1); if (!lane) y[ulong(row0 + 1u) * p.outputs + col] = OutT(v); }
  if (live > 2u) { const float v = simd_sum(a2); if (!lane) y[ulong(row0 + 2u) * p.outputs + col] = OutT(v); }
  if (live > 3u) { const float v = simd_sum(a3); if (!lane) y[ulong(row0 + 3u) * p.outputs + col] = OutT(v); }
  if (live > 4u) { const float v = simd_sum(a4); if (!lane) y[ulong(row0 + 4u) * p.outputs + col] = OutT(v); }
  if (live > 5u) { const float v = simd_sum(a5); if (!lane) y[ulong(row0 + 5u) * p.outputs + col] = OutT(v); }
  if (live > 6u) { const float v = simd_sum(a6); if (!lane) y[ulong(row0 + 6u) * p.outputs + col] = OutT(v); }
  if (live > 7u) { const float v = simd_sum(a7); if (!lane) y[ulong(row0 + 7u) * p.outputs + col] = OutT(v); }
}

kernel void text_project_q8_bf16(device const bfloat *x [[buffer(0)]], device const uchar *codes [[buffer(1)]],
                                 device const bfloat *scales [[buffer(2)]], device bfloat *y [[buffer(3)]],
                                 constant TextProjectionParams &p [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  text_project_q8_generic_impl(x, codes, scales, y, p, g, lane, sg);
}

kernel void text_project_q8_f32(device const bfloat *x [[buffer(0)]], device const uchar *codes [[buffer(1)]],
                                device const bfloat *scales [[buffer(2)]], device float *y [[buffer(3)]],
                                constant TextProjectionParams &p [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  text_project_q8_generic_impl(x, codes, scales, y, p, g, lane, sg);
}

// MPP 8x64x128 tile for rows 5..15 (438 GB/s, single weight pass per 8 rows).
kernel void text_project_bf16_mpp8(device bfloat *x [[buffer(0)]], device bfloat *weight [[buffer(1)]],
                                   device bfloat *y [[buffer(2)]], constant TextProjectionParams &p [[buffer(3)]],
                                   uint2 g [[threadgroup_position_in_grid]]) {
  const uint r0 = g.y * 8u;
  const uint c0 = g.x * 64u;
  if (r0 >= p.rows || c0 >= p.outputs) return;
  auto a = tensor(x + ulong(r0) * p.inputs, dextents<int, 2>{int(p.inputs), 8}, array<int, 2>{1, int(p.inputs)});
  auto b = tensor(weight + ulong(c0) * p.inputs, dextents<int, 2>{int(p.inputs), 64}, array<int, 2>{1, int(p.inputs)});
  constexpr auto desc = matmul2d_descriptor(8, 64, 128, false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<8>> op;
  auto a0 = a.template slice<128, 8>(0, 0);
  auto b0 = b.template slice<128, 64>(0, 0);
  auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
  for (uint k = 0; k < p.inputs; k += 128u) {
    auto as = a.template slice<128, 8>(int(k), 0);
    auto bs = b.template slice<128, 64>(int(k), 0);
    op.run(as, bs, acc);
  }
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    const auto idx = acc.get_multidimensional_index(i);
    const uint row = r0 + uint(idx[1]);
    if (row < p.rows) y[ulong(row) * p.outputs + c0 + uint(idx[0])] = bfloat(acc[i]);
  }
}

// Generic projection for unaligned inputs (e.g. Pixtral 588) or fp32 outputs.
template<class T>
inline void text_project(device const bfloat *x, device const bfloat *weight, device T *y,
                         constant TextProjectionParams &p, uint2 group, uint lane, uint sg) {
  const uint column = group.x * 8 + sg;
  if (column >= p.outputs) return;
  const uint row0 = group.y * 8;
  if (row0 >= p.rows) return;
  const uint live = min(8u, p.rows - row0);
  float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
  if ((p.inputs & 7u) == 0u) {
    const uint chunks = p.inputs / 8;
    device const uint4 *w = reinterpret_cast<device const uint4 *>(weight + ulong(column) * p.inputs);
    device const uint4 *xb = reinterpret_cast<device const uint4 *>(x + ulong(row0) * p.inputs);
    for (uint j = lane; j < chunks; j += 32) {
      const uint4 wv = w[j];
      const float4 wa = float4(as_type<bfloat4>(wv.xy));
      const float4 wb = float4(as_type<bfloat4>(wv.zw));
      { const uint4 xv = xb[j]; a0 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
      if (live > 1u) { const uint4 xv = xb[chunks + j]; a1 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
      if (live > 2u) { const uint4 xv = xb[2u * chunks + j]; a2 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
      if (live > 3u) { const uint4 xv = xb[3u * chunks + j]; a3 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
      if (live > 4u) { const uint4 xv = xb[4u * chunks + j]; a4 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
      if (live > 5u) { const uint4 xv = xb[5u * chunks + j]; a5 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
      if (live > 6u) { const uint4 xv = xb[6u * chunks + j]; a6 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
      if (live > 7u) { const uint4 xv = xb[7u * chunks + j]; a7 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
    }
  } else {
    const uint width = p.inputs / 4;
    device const bfloat4 *w = reinterpret_cast<device const bfloat4 *>(weight + ulong(column) * p.inputs);
    device const bfloat4 *x4 = reinterpret_cast<device const bfloat4 *>(x + ulong(row0) * p.inputs);
    for (uint j = lane; j < width; j += 32) {
      const float4 wv = float4(w[j]);
      a0 += dot(float4(x4[j]), wv);
      if (live > 1u) a1 += dot(float4(x4[width + j]), wv);
      if (live > 2u) a2 += dot(float4(x4[2u * width + j]), wv);
      if (live > 3u) a3 += dot(float4(x4[3u * width + j]), wv);
      if (live > 4u) a4 += dot(float4(x4[4u * width + j]), wv);
      if (live > 5u) a5 += dot(float4(x4[5u * width + j]), wv);
      if (live > 6u) a6 += dot(float4(x4[6u * width + j]), wv);
      if (live > 7u) a7 += dot(float4(x4[7u * width + j]), wv);
    }
  }
  { const float s = simd_sum(a0); if (!lane) y[ulong(row0 + 0u) * p.outputs + column] = T(s); }
  if (live > 1u) { const float s = simd_sum(a1); if (!lane) y[ulong(row0 + 1u) * p.outputs + column] = T(s); }
  if (live > 2u) { const float s = simd_sum(a2); if (!lane) y[ulong(row0 + 2u) * p.outputs + column] = T(s); }
  if (live > 3u) { const float s = simd_sum(a3); if (!lane) y[ulong(row0 + 3u) * p.outputs + column] = T(s); }
  if (live > 4u) { const float s = simd_sum(a4); if (!lane) y[ulong(row0 + 4u) * p.outputs + column] = T(s); }
  if (live > 5u) { const float s = simd_sum(a5); if (!lane) y[ulong(row0 + 5u) * p.outputs + column] = T(s); }
  if (live > 6u) { const float s = simd_sum(a6); if (!lane) y[ulong(row0 + 6u) * p.outputs + column] = T(s); }
  if (live > 7u) { const float s = simd_sum(a7); if (!lane) y[ulong(row0 + 7u) * p.outputs + column] = T(s); }
}

#define TEXT_PROJECT(name, type) \
kernel void name(device const bfloat *x [[buffer(0)]], device const bfloat *weight [[buffer(1)]], \
                 device type *y [[buffer(2)]], constant TextProjectionParams &p [[buffer(3)]], \
                 uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], \
                 uint sg [[simdgroup_index_in_threadgroup]]) { text_project(x, weight, y, p, g, lane, sg); }
TEXT_PROJECT(text_project_bf16, bfloat)
TEXT_PROJECT(text_project_f32, float)

