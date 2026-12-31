// Metal 4 mpp::tensor_ops::matmul2d (MPP) prefill, verify, and expert-bucketed
// grouped MoE kernels for FV51MAC1 weights (Neutrino-2 / Inkling-2-Mini).

#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#include "metal/kernels/common/fv51.h"

namespace {

template <typename CbPtr>
__attribute__((always_inline)) inline void trellis_store4_signed(ushort4 s0, CbPtr cb128k,
                                                                 threadgroup half4 *dst) {
  half4 w0, w1, w2, w3;
  trellis_load4_signed(s0, cb128k, w0, w1, w2, w3);
  dst[0] = w0;
  dst[1] = w1;
  dst[2] = w2;
  dst[3] = w3;
}

__attribute__((always_inline)) inline void stage_nf4_half64(uint4 w0, uint4 w1, half scale,
                                                            threadgroup half4 *dst) {
  auto emit_u32 = [&](uint word, uint out_idx) __attribute__((always_inline)) {
    dst[out_idx + 0u] = half4(kNf4H2[word & 255u], kNf4H2[(word >> 8) & 255u]) * scale;
    dst[out_idx + 1u] = half4(kNf4H2[(word >> 16) & 255u], kNf4H2[word >> 24]) * scale;
  };
  emit_u32(w0.x, 0u);
  emit_u32(w0.y, 2u);
  emit_u32(w0.z, 4u);
  emit_u32(w0.w, 6u);
  emit_u32(w1.x, 8u);
  emit_u32(w1.y, 10u);
  emit_u32(w1.z, 12u);
  emit_u32(w1.w, 14u);
}

__attribute__((always_inline)) inline void stage_nf5_half64(const device uchar *pay, const device half *sc,
                                                            uint rb, uint g, uint lane, threadgroup half4 *b4) {
  const ulong idx_g = ulong(rb) * 36ul + ulong(g);
  const half scale = sc[idx_g * 32ul + ulong(lane)];
  const device uchar *gp = pay + idx_g * 1280ul;
  const uint4 lo0 = reinterpret_cast<const device uint4 *>(gp)[lane];
  const uint4 lo1 = reinterpret_cast<const device uint4 *>(gp + 512u)[lane];
  const uint2 hi = reinterpret_cast<const device uint2 *>(gp + 1024u)[lane];
  const uint lo_words[8] = {lo0.x, lo0.y, lo0.z, lo0.w, lo1.x, lo1.y, lo1.z, lo1.w};
#pragma unroll
  for (uint k = 0u; k < 8u; ++k) {
    const uint lw = lo_words[k];
    const uint hw = ((k < 4u) ? hi.x : hi.y) >> ((k & 3u) * 8u);
    b4[k * 2u + 0u] = half4(kNf5H[(lw & 15u) | ((hw << 4) & 16u)],
                            kNf5H[((lw >> 4) & 15u) | ((hw << 3) & 16u)],
                            kNf5H[((lw >> 8) & 15u) | ((hw << 2) & 16u)],
                            kNf5H[((lw >> 12) & 15u) | ((hw << 1) & 16u)]) * scale;
    b4[k * 2u + 1u] = half4(kNf5H[((lw >> 16) & 15u) | (hw & 16u)],
                            kNf5H[((lw >> 20) & 15u) | ((hw >> 1) & 16u)],
                            kNf5H[((lw >> 24) & 15u) | ((hw >> 2) & 16u)],
                            kNf5H[((lw >> 28) & 15u) | ((hw >> 3) & 16u)]) * scale;
  }
}

__attribute__((always_inline)) inline void stage_a_contiguous(const device half4 *x_base, uint row_stride_h4,
                                                              uint k_h4, uint live, uint tile_m, uint tid,
                                                              threadgroup half *a_stage) {
  threadgroup half4 *a4 = reinterpret_cast<threadgroup half4 *>(a_stage);
  const uint total_h4 = tile_m * 16u;
  for (uint idx = tid; idx < total_h4; idx += 128u) {
    uint m = idx >> 4;
    uint q = idx & 15u;
    a4[idx] = (m < live) ? x_base[ulong(m) * ulong(row_stride_h4) + ulong(k_h4 + q)] : half4(0.0h);
  }
}

__attribute__((always_inline)) inline void fv51_qkv_nf4_route_blk(
    uint blk, constant Fv51AttnQkvParams &p,
    const device uint4 *q_pay, const device half *q_sc,
    const device uint4 *og_pay, const device half *og_sc,
    const device uint4 *rel_pay, const device half *rel_sc,
    const device uint4 *k_pay, const device half *k_sc,
    const device uint4 *v_pay, const device half *v_sc,
    thread const device uint4 *&pay, thread const device half *&sc,
    thread ulong &slot_off, thread uint &rb, thread uint &kind) {
  slot_off = 0ul;
  if (blk < 96u) {
    pay = q_pay; sc = q_sc; rb = blk; kind = 0u;
  } else if (blk < 192u) {
    pay = og_pay; sc = og_sc; rb = blk - 96u; kind = 1u;
  } else if (blk < 204u) {
    pay = rel_pay; sc = rel_sc; rb = blk - 192u; kind = 2u;
  } else {
    const bool inc_k = (p.include_kv & 1u) != 0u;
    if (inc_k && blk < 236u) {
      pay = k_pay; sc = k_sc; rb = blk - 204u; kind = 3u;
      slot_off = ulong(p.k_bits * p.rows);
    } else {
      pay = v_pay; sc = v_sc; rb = blk - (inc_k ? 236u : 204u); kind = 4u;
      slot_off = ulong(p.v_bits * p.rows);
    }
  }
}

__attribute__((always_inline)) inline void fv51_qkv_nf4_store(
    uint kind, uint rb, uint c_local, uint row, float val, constant Fv51AttnQkvParams &p,
    const device half4 *q_eora_a, const device float4 *q_eora_t,
    device bfloat *full_packed, device bfloat *keys_out, device bfloat *values_out) {
  const uint col = rb * 32u + c_local;
  if (kind == 0u) {
    if (p.has_eora) val += eora_a_dot(q_eora_a, q_eora_t, rb, c_local, row);
    full_packed[ulong(row) * ulong(p.full_stride) + ulong(col)] = bfloat(val);
  } else if (kind == 1u) {
    full_packed[ulong(row) * ulong(p.full_stride) + 3072ul + ulong(col)] = bfloat(val);
  } else if (kind == 2u) {
    full_packed[ulong(row) * ulong(p.full_stride) + 6144ul + ulong(col)] = bfloat(val);
  } else if (kind == 3u) {
    keys_out[ulong(row) * 1024ul + ulong(col)] = bfloat(val);
  } else {
    values_out[ulong(row) * 1024ul + ulong(col)] = bfloat(val);
  }
}

template <ushort FragM, bool TwoFrags, typename StepFn, typename EpilogueFn>
__attribute__((always_inline)) inline void run_mpp_tile(threadgroup half *a_stage,
                                                        threadgroup half *b_own,
                                                        StepFn step_fn,
                                                        EpilogueFn epilogue_fn) {
  constexpr auto desc = matmul2d_descriptor(
      FragM, 32, 64, false, true, false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> a0_t(
      a_stage, dextents<int, 2>{64, FragM}, array<int, 2>{1, 64});
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> a1_t(
      a_stage + FragM * 64, dextents<int, 2>{64, FragM}, array<int, 2>{1, 64});
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> b_t(
      b_own, dextents<int, 2>{64, 32}, array<int, 2>{1, 64});
  auto a0_s = a0_t.template slice<64, FragM>(0, 0);
  auto a1_s = a1_t.template slice<64, FragM>(0, 0);
  auto b_s = b_t.template slice<64, 32>(0, 0);

  auto acc0 = op.template get_destination_cooperative_tensor<decltype(a0_s), decltype(b_s), float>();
  auto acc1 = op.template get_destination_cooperative_tensor<decltype(a1_s), decltype(b_s), float>();
#pragma unroll
  for (ushort e = 0; e < acc0.get_capacity(); ++e) {
    acc0[e] = 0.0f;
    if constexpr (TwoFrags) acc1[e] = 0.0f;
  }

  step_fn([&]() __attribute__((always_inline)) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op.run(a0_s, b_s, acc0);
    if constexpr (TwoFrags) op.run(a1_s, b_s, acc1);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  });

#pragma unroll
  for (ushort e = 0; e < acc0.get_capacity(); ++e) {
    if (!acc0.is_valid_element(e)) continue;
    auto idx = acc0.get_multidimensional_index(e);
    epilogue_fn(uint(idx[1]), uint(idx[0]), float(acc0[e]));
  }
  if constexpr (TwoFrags) {
#pragma unroll
    for (ushort e = 0; e < acc1.get_capacity(); ++e) {
      if (!acc1.is_valid_element(e)) continue;
      auto idx = acc1.get_multidimensional_index(e);
      epilogue_fn(FragM + uint(idx[1]), uint(idx[0]), float(acc1[e]));
    }
  }
}

template <uint InCols, typename StepFn, typename EpilogueFn>
__attribute__((always_inline)) inline void run_mpp_direct_a_32(const device half *x_base,
                                                               threadgroup half *b_own,
                                                               StepFn step_fn,
                                                               EpilogueFn epilogue_fn) {
  constexpr auto desc = matmul2d_descriptor(
      16, 32, 64, false, true, false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  device half *rows0 = const_cast<device half *>(x_base);
  device half *rows1 = rows0 + ulong(16u) * ulong(InCols);
  auto a0 = tensor(rows0, dextents<int, 2>{int(InCols), 16}, array<int, 2>{1, int(InCols)});
  auto a1 = tensor(rows1, dextents<int, 2>{int(InCols), 16}, array<int, 2>{1, int(InCols)});
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> b_t(
      b_own, dextents<int, 2>{64, 32}, array<int, 2>{1, 64});
  auto b_s = b_t.template slice<64, 32>(0, 0);
  auto a0_0 = a0.template slice<64, 16>(0, 0);
  auto acc0 = op.template get_destination_cooperative_tensor<decltype(a0_0), decltype(b_s), float>();
  auto acc1 = op.template get_destination_cooperative_tensor<decltype(a0_0), decltype(b_s), float>();
#pragma unroll
  for (ushort e = 0; e < acc0.get_capacity(); ++e) {
    acc0[e] = 0.0f;
    acc1[e] = 0.0f;
  }

  step_fn([&](uint k_off) __attribute__((always_inline)) {
    simdgroup_barrier(mem_flags::mem_threadgroup);
    auto s0 = a0.template slice<64, 16>(int(k_off), 0);
    auto s1 = a1.template slice<64, 16>(int(k_off), 0);
    op.run(s0, b_s, acc0);
    op.run(s1, b_s, acc1);
    simdgroup_barrier(mem_flags::mem_threadgroup);
  });

#pragma unroll
  for (ushort e = 0; e < acc0.get_capacity(); ++e) {
    if (!acc0.is_valid_element(e)) continue;
    auto idx = acc0.get_multidimensional_index(e);
    epilogue_fn(uint(idx[1]), uint(idx[0]), float(acc0[e]));
  }
#pragma unroll
  for (ushort e = 0; e < acc1.get_capacity(); ++e) {
    if (!acc1.is_valid_element(e)) continue;
    auto idx = acc1.get_multidimensional_index(e);
    epilogue_fn(16u + uint(idx[1]), uint(idx[0]), float(acc1[e]));
  }
}

template <uint InCols, ushort FragM, typename StepFn, typename EpilogueFn>
__attribute__((always_inline)) inline void run_mpp_direct_a_small(const device half *x_base,
                                                                  threadgroup half *b_own,
                                                                  StepFn step_fn,
                                                                  EpilogueFn epilogue_fn) {
  constexpr auto desc = matmul2d_descriptor(
      FragM, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  device half *rows0 = const_cast<device half *>(x_base);
  auto a0 = tensor(rows0, dextents<int, 2>{int(InCols), FragM}, array<int, 2>{1, int(InCols)});
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> b_t(
      b_own, dextents<int, 2>{64, 32}, array<int, 2>{1, 64});
  auto b_s = b_t.template slice<64, 32>(0, 0);
  auto a0_0 = a0.template slice<64, FragM>(0, 0);
  auto acc = op.template get_destination_cooperative_tensor<decltype(a0_0), decltype(b_s), float>();
#pragma unroll
  for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;

  step_fn([&](uint k_off) __attribute__((always_inline)) {
    simdgroup_barrier(mem_flags::mem_threadgroup);
    auto s0 = a0.template slice<64, FragM>(int(k_off), 0);
    op.run(s0, b_s, acc);
    simdgroup_barrier(mem_flags::mem_threadgroup);
  });

#pragma unroll
  for (ushort e = 0; e < acc.get_capacity(); ++e) {
    if (!acc.is_valid_element(e)) continue;
    auto idx = acc.get_multidimensional_index(e);
    epilogue_fn(uint(idx[1]), uint(idx[0]), float(acc[e]));
  }
}

template <typename StepFn, typename EpilogueFn>
__attribute__((always_inline)) inline void dispatch_mpp_adaptive(uint live,
                                                                 threadgroup half *a_stage,
                                                                 threadgroup half *b_own,
                                                                 StepFn step_fn,
                                                                 EpilogueFn epilogue_fn) {
  if (live <= 8u) {
    run_mpp_tile<8, false>(a_stage, b_own, step_fn, epilogue_fn);
  } else if (live <= 16u) {
    run_mpp_tile<16, false>(a_stage, b_own, step_fn, epilogue_fn);
  } else {
    run_mpp_tile<16, true>(a_stage, b_own, step_fn, epilogue_fn);
  }
}

template <uint InCols, typename AccT = float, typename StepFn, typename EpilogueFn>
__attribute__((always_inline)) inline void run_mpp_direct_a_128(const device half *x_base, uint sg_m, uint sg_n,
                                                                threadgroup half (&b_stage)[2][2][32 * 64],
                                                                StepFn step_fn, EpilogueFn epilogue_fn) {
  constexpr auto desc = matmul2d_descriptor(
      16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  device half *r0 = const_cast<device half *>(x_base) + ulong(sg_m * 64u) * ulong(InCols);
  device half *r1 = r0 + ulong(16u) * ulong(InCols);
  device half *r2 = r0 + ulong(32u) * ulong(InCols);
  device half *r3 = r0 + ulong(48u) * ulong(InCols);
  auto a0 = tensor(r0, dextents<int, 2>{int(InCols), 16}, array<int, 2>{1, int(InCols)});
  auto a1 = tensor(r1, dextents<int, 2>{int(InCols), 16}, array<int, 2>{1, int(InCols)});
  auto a2 = tensor(r2, dextents<int, 2>{int(InCols), 16}, array<int, 2>{1, int(InCols)});
  auto a3 = tensor(r3, dextents<int, 2>{int(InCols), 16}, array<int, 2>{1, int(InCols)});
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> b0_t(
      b_stage[sg_n][0], dextents<int, 2>{64, 32}, array<int, 2>{1, 64});
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> b1_t(
      b_stage[sg_n][1], dextents<int, 2>{64, 32}, array<int, 2>{1, 64});
  auto b0_s = b0_t.template slice<64, 32>(0, 0);
  auto b1_s = b1_t.template slice<64, 32>(0, 0);
  auto a0_0 = a0.template slice<64, 16>(0, 0);
  auto acc0 = op.template get_destination_cooperative_tensor<decltype(a0_0), decltype(b0_s), AccT>();
  auto acc1 = op.template get_destination_cooperative_tensor<decltype(a0_0), decltype(b0_s), AccT>();
  auto acc2 = op.template get_destination_cooperative_tensor<decltype(a0_0), decltype(b0_s), AccT>();
  auto acc3 = op.template get_destination_cooperative_tensor<decltype(a0_0), decltype(b0_s), AccT>();
#pragma unroll
  for (ushort e = 0; e < acc0.get_capacity(); ++e) {
    acc0[e] = AccT(0); acc1[e] = AccT(0); acc2[e] = AccT(0); acc3[e] = AccT(0);
  }

  step_fn([&](uint k_off) __attribute__((always_inline)) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto s0a = a0.template slice<64, 16>(int(k_off), 0);
    auto s1a = a1.template slice<64, 16>(int(k_off), 0);
    auto s2a = a2.template slice<64, 16>(int(k_off), 0);
    auto s3a = a3.template slice<64, 16>(int(k_off), 0);
    op.run(s0a, b0_s, acc0); op.run(s1a, b0_s, acc1);
    op.run(s2a, b0_s, acc2); op.run(s3a, b0_s, acc3);
    auto s0b = a0.template slice<64, 16>(int(k_off + 64u), 0);
    auto s1b = a1.template slice<64, 16>(int(k_off + 64u), 0);
    auto s2b = a2.template slice<64, 16>(int(k_off + 64u), 0);
    auto s3b = a3.template slice<64, 16>(int(k_off + 64u), 0);
    op.run(s0b, b1_s, acc0); op.run(s1b, b1_s, acc1);
    op.run(s2b, b1_s, acc2); op.run(s3b, b1_s, acc3);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  });

  const uint base_m = sg_m * 64u;
  auto emit = [&](uint m_off, thread auto &acc) __attribute__((always_inline)) {
#pragma unroll
    for (ushort e = 0; e < acc.get_capacity(); ++e) {
      if (!acc.is_valid_element(e)) continue;
      auto idx = acc.get_multidimensional_index(e);
      epilogue_fn(base_m + m_off + uint(idx[1]), uint(idx[0]), float(acc[e]));
    }
  };
  emit(0u, acc0); emit(16u, acc1); emit(32u, acc2); emit(48u, acc3);
}

} // namespace

// ============================================================================
// NF4-g128 Q/OG/REL(+K/V) MPP projection (M <= 32 tiles)
// Grid: (nf4Tgs / 4, (rows + 31) / 32, 1), TG: (128, 1, 1).
// ============================================================================
kernel void fv51_attn_qkv_nf4_mpp(const device uint4 *q_pay [[buffer(0)]],
                                  const device half *q_sc [[buffer(1)]],
                                  const device uint4 *og_pay [[buffer(2)]],
                                  const device half *og_sc [[buffer(3)]],
                                  const device uint4 *rel_pay [[buffer(4)]],
                                  const device half *rel_sc [[buffer(5)]],
                                  const device uint4 *k_pay [[buffer(6)]],
                                  const device half *k_sc [[buffer(7)]],
                                  const device uint4 *v_pay [[buffer(8)]],
                                  const device half *v_sc [[buffer(9)]],
                                  const device half4 *q_eora_a [[buffer(10)]],
                                  const device float4 *q_eora_t [[buffer(11)]],
                                  const device half4 *x_rot [[buffer(12)]],
                                  device bfloat *full_packed [[buffer(13)]],
                                  device bfloat *keys_out [[buffer(14)]],
                                  device bfloat *values_out [[buffer(15)]],
                                  constant Fv51AttnQkvParams &p [[buffer(16)]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint2 tg [[threadgroup_position_in_grid]]) {
  const uint row_base = tg.y * 32u;
  if (row_base >= p.rows) return;
  const uint live = min(p.rows - row_base, 32u);
  const uint blk = tg.x * 4u + sg;

  const device uint4 *pay;
  const device half *sc;
  ulong slot_off;
  uint rb, kind;
  fv51_qkv_nf4_route_blk(blk, p, q_pay, q_sc, og_pay, og_sc, rel_pay, rel_sc, k_pay, k_sc, v_pay, v_sc,
                         pay, sc, slot_off, rb, kind);

  alignas(16) threadgroup half a_stage[32 * 64];
  alignas(16) threadgroup half b_stage[4][32 * 64];
  threadgroup half *b_own = b_stage[sg];
  threadgroup half4 *b4 = reinterpret_cast<threadgroup half4 *>(b_own) + lane * 16u;
  const device half4 *x_base = x_rot + (slot_off + ulong(row_base)) * 576ul;
  const uint tile_m = (live <= 8u) ? 8u : ((live <= 16u) ? 16u : 32u);

  auto epilogue = [&](uint m_idx, uint c_local, float val) __attribute__((always_inline)) {
    if (m_idx >= live) return;
    fv51_qkv_nf4_store(kind, rb, c_local, row_base + m_idx, val, p, q_eora_a, q_eora_t,
                       full_packed, keys_out, values_out);
  };

  if (live == 32u) {
    auto step_direct = [&](auto matmul_step) __attribute__((always_inline)) {
      for (uint g = 0u; g < 18u; ++g) {
        const ulong idx_g = ulong(rb) * 18ul + ulong(g);
        const half scale = sc[idx_g * 32ul + ulong(lane)];
        const device uint4 *wp = pay + idx_g * 128ul + ulong(lane);
        for (uint h = 0u; h < 2u; ++h) {
          stage_nf4_half64(wp[(h * 2u) * 32u], wp[(h * 2u + 1u) * 32u], scale, b4);
          matmul_step(g * 128u + h * 64u);
        }
      }
    };
    run_mpp_direct_a_32<2304u>(reinterpret_cast<const device half *>(x_base), b_own, step_direct, epilogue);
  } else {
    auto step_fn = [&](auto matmul_step) __attribute__((always_inline)) {
      for (uint g = 0u; g < 18u; ++g) {
        const ulong idx_g = ulong(rb) * 18ul + ulong(g);
        const half scale = sc[idx_g * 32ul + ulong(lane)];
        const device uint4 *wp = pay + idx_g * 128ul + ulong(lane);
        for (uint h = 0u; h < 2u; ++h) {
          stage_a_contiguous(x_base, 576u, g * 32u + h * 16u, live, tile_m, tid, a_stage);
          stage_nf4_half64(wp[(h * 2u) * 32u], wp[(h * 2u + 1u) * 32u], scale, b4);
          matmul_step();
        }
      }
    };
    dispatch_mpp_adaptive(live, a_stage, b_own, step_fn, epilogue);
  }
}

// ============================================================================
// NF4-g128 o_proj MPP projection (in_cols = 3072, out_cols = 2304, M <= 32 tiles)
// Grid: (18, (rows + 31) / 32, 1), TG: (128, 1, 1).
// ============================================================================
kernel void fv51_nf4_g128_o_mpp(const device uint4 *pay [[buffer(0)]],
                                const device half *sc [[buffer(1)]],
                                const device half4 *x [[buffer(2)]],
                                device bfloat *out [[buffer(3)]],
                                const device half4 *eora_a [[buffer(4)]],
                                const device float4 *eora_t [[buffer(5)]],
                                constant Fv51LinearParams &p [[buffer(6)]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint2 tg [[threadgroup_position_in_grid]]) {
  const uint row_base = tg.y * 32u;
  if (row_base >= p.rows) return;
  const uint live = min(p.rows - row_base, 32u);
  const uint rb = tg.x * 4u + sg;

  alignas(16) threadgroup half a_stage[32 * 64];
  alignas(16) threadgroup half b_stage[4][32 * 64];
  threadgroup half *b_own = b_stage[sg];
  threadgroup half4 *b4 = reinterpret_cast<threadgroup half4 *>(b_own) + lane * 16u;
  const device half4 *x_base = x + ulong(row_base) * 768ul;
  const uint tile_m = (live <= 8u) ? 8u : ((live <= 16u) ? 16u : 32u);

  auto epilogue = [&](uint m_idx, uint c_local, float val) __attribute__((always_inline)) {
    if (m_idx >= live) return;
    const uint row = row_base + m_idx;
    const uint col = rb * 32u + c_local;
    if (col >= p.out_cols) return;
    if (p.has_eora) val += eora_a_dot(eora_a, eora_t, rb, c_local, row);
    out[ulong(row) * ulong(p.out_stride) + ulong(p.out_offset + col)] = bfloat(val);
  };

  if (live == 32u) {
    auto step_direct = [&](auto matmul_step) __attribute__((always_inline)) {
      for (uint g = 0u; g < 24u; ++g) {
        const ulong idx_g = ulong(rb) * 24ul + ulong(g);
        const half scale = sc[idx_g * 32ul + ulong(lane)];
        const device uint4 *wp = pay + idx_g * 128ul + ulong(lane);
        for (uint h = 0u; h < 2u; ++h) {
          stage_nf4_half64(wp[(h * 2u) * 32u], wp[(h * 2u + 1u) * 32u], scale, b4);
          matmul_step(g * 128u + h * 64u);
        }
      }
    };
    run_mpp_direct_a_32<3072u>(reinterpret_cast<const device half *>(x_base), b_own, step_direct, epilogue);
  } else {
    auto step_fn = [&](auto matmul_step) __attribute__((always_inline)) {
      for (uint g = 0u; g < 24u; ++g) {
        const ulong idx_g = ulong(rb) * 24ul + ulong(g);
        const half scale = sc[idx_g * 32ul + ulong(lane)];
        const device uint4 *wp = pay + idx_g * 128ul + ulong(lane);
        for (uint h = 0u; h < 2u; ++h) {
          stage_a_contiguous(x_base, 768u, g * 32u + h * 16u, live, tile_m, tid, a_stage);
          stage_nf4_half64(wp[(h * 2u) * 32u], wp[(h * 2u + 1u) * 32u], scale, b4);
          matmul_step();
        }
      }
    };
    dispatch_mpp_adaptive(live, a_stage, b_own, step_fn, epilogue);
  }
}

// ============================================================================
// NF5-g64 K/V MPP projection (in_cols = 2304, out_cols = 1024 each, M <= 32 tiles)
// Grid: (nf5Tgs / 4, (rows + 31) / 32, 1), TG: (128, 1, 1).
// ============================================================================
kernel void fv51_attn_kv_nf5_mpp(const device uchar *k_pay [[buffer(0)]],
                                 const device half *k_sc [[buffer(1)]],
                                 const device uchar *v_pay [[buffer(2)]],
                                 const device half *v_sc [[buffer(3)]],
                                 const device half4 *x_rot [[buffer(4)]],
                                 device bfloat *keys_out [[buffer(5)]],
                                 device bfloat *values_out [[buffer(6)]],
                                 constant Fv51AttnQkvParams &p [[buffer(7)]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint2 tg [[threadgroup_position_in_grid]]) {
  const uint row_base = tg.y * 32u;
  if (row_base >= p.rows) return;
  const uint live = min(p.rows - row_base, 32u);
  const uint blk = tg.x * 4u + sg;
  const bool do_k = (p.include_kv & 4u) != 0u;
  const bool is_v = !do_k || (blk >= 32u);
  const uint rb = (do_k && is_v) ? (blk - 32u) : blk;
  const ulong slot_off = ulong((is_v ? p.v_bits : p.k_bits) * p.rows);
  const device uchar *pay = is_v ? v_pay : k_pay;
  const device half *sc = is_v ? v_sc : k_sc;
  device bfloat *dst = is_v ? values_out : keys_out;

  alignas(16) threadgroup half a_stage[32 * 64];
  alignas(16) threadgroup half b_stage[4][32 * 64];
  threadgroup half *b_own = b_stage[sg];
  threadgroup half4 *b4 = reinterpret_cast<threadgroup half4 *>(b_own) + lane * 16u;
  const device half4 *x_base = x_rot + (slot_off + ulong(row_base)) * 576ul;
  const uint tile_m = (live <= 8u) ? 8u : ((live <= 16u) ? 16u : 32u);

  auto epilogue = [&](uint m_idx, uint c_local, float val) __attribute__((always_inline)) {
    if (m_idx >= live) return;
    const uint row = row_base + m_idx;
    const uint col = rb * 32u + c_local;
    dst[ulong(row) * 1024ul + ulong(col)] = bfloat(val);
  };

  if (live == 32u) {
    auto step_direct = [&](auto matmul_step) __attribute__((always_inline)) {
      for (uint g = 0u; g < 36u; ++g) {
        stage_nf5_half64(pay, sc, rb, g, lane, b4);
        matmul_step(g * 64u);
      }
    };
    run_mpp_direct_a_32<2304u>(reinterpret_cast<const device half *>(x_base), b_own, step_direct, epilogue);
  } else {
    auto step_fn = [&](auto matmul_step) __attribute__((always_inline)) {
      for (uint g = 0u; g < 36u; ++g) {
        stage_a_contiguous(x_base, 576u, g * 16u, live, tile_m, tid, a_stage);
        stage_nf5_half64(pay, sc, rb, g, lane, b4);
        matmul_step();
      }
    };
    dispatch_mpp_adaptive(live, a_stage, b_own, step_fn, epilogue);
  }
}

// ============================================================================
// 2x2 SG (M=128, N=64, K_step=128) Direct-A Attention Linear MPP kernels
// Tail overlap guarantees live == 128 with zero a_stage and zero OOB reads.
// ============================================================================
kernel void fv51_attn_qkv_nf4_mpp128(const device uint4 *q_pay [[buffer(0)]],
                                     const device half *q_sc [[buffer(1)]],
                                     const device uint4 *og_pay [[buffer(2)]],
                                     const device half *og_sc [[buffer(3)]],
                                     const device uint4 *rel_pay [[buffer(4)]],
                                     const device half *rel_sc [[buffer(5)]],
                                     const device uint4 *k_pay [[buffer(6)]],
                                     const device half *k_sc [[buffer(7)]],
                                     const device uint4 *v_pay [[buffer(8)]],
                                     const device half *v_sc [[buffer(9)]],
                                     const device half4 *q_eora_a [[buffer(10)]],
                                     const device float4 *q_eora_t [[buffer(11)]],
                                     const device half4 *x_rot [[buffer(12)]],
                                     device bfloat *full_packed [[buffer(13)]],
                                     device bfloat *keys_out [[buffer(14)]],
                                     device bfloat *values_out [[buffer(15)]],
                                     constant Fv51AttnQkvParams &p [[buffer(16)]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]],
                                     uint2 tg [[threadgroup_position_in_grid]]) {
  (void)tid;
  const uint out_start = tg.y * 128u;
  if (out_start >= p.rows || p.rows < 128u) return;
  const uint row_base = min(out_start, p.rows - 128u);
  const uint write_from = out_start - row_base;
  const uint sg_m = sg >> 1;
  const uint sg_n = sg & 1u;
  const uint blk = tg.x * 2u + sg_n;

  const device uint4 *pay;
  const device half *sc;
  ulong slot_off;
  uint rb, kind;
  fv51_qkv_nf4_route_blk(blk, p, q_pay, q_sc, og_pay, og_sc, rel_pay, rel_sc, k_pay, k_sc, v_pay, v_sc,
                         pay, sc, slot_off, rb, kind);

  alignas(16) threadgroup half b_stage[2][2][32 * 64];
  threadgroup half4 *b4 = reinterpret_cast<threadgroup half4 *>(b_stage[sg_n][sg_m]) + lane * 16u;
  const device half4 *x_base = x_rot + (slot_off + ulong(row_base)) * 576ul;

  auto epilogue = [&](uint m_idx, uint c_local, float val) __attribute__((always_inline)) {
    if (m_idx < write_from) return;
    fv51_qkv_nf4_store(kind, rb, c_local, row_base + m_idx, val, p, q_eora_a, q_eora_t,
                       full_packed, keys_out, values_out);
  };

  auto step_fn = [&](auto matmul_step) __attribute__((always_inline)) {
    for (uint g = 0u; g < 18u; ++g) {
      const ulong idx_g = ulong(rb) * 18ul + ulong(g);
      const half scale = sc[idx_g * 32ul + ulong(lane)];
      const device uint4 *wp = pay + idx_g * 128ul + ulong(lane);
      stage_nf4_half64(wp[(sg_m * 2u) * 32u], wp[(sg_m * 2u + 1u) * 32u], scale, b4);
      matmul_step(g * 128u);
    }
  };
  run_mpp_direct_a_128<2304u>(reinterpret_cast<const device half *>(x_base), sg_m, sg_n, b_stage, step_fn, epilogue);
}

kernel void fv51_nf4_g128_o_mpp128(const device uint4 *pay [[buffer(0)]],
                                   const device half *sc [[buffer(1)]],
                                   const device half4 *x [[buffer(2)]],
                                   device bfloat *out [[buffer(3)]],
                                   const device half4 *eora_a [[buffer(4)]],
                                   const device float4 *eora_t [[buffer(5)]],
                                   constant Fv51LinearParams &p [[buffer(6)]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint2 tg [[threadgroup_position_in_grid]]) {
  (void)tid;
  const uint out_start = tg.y * 128u;
  if (out_start >= p.rows || p.rows < 128u) return;
  const uint row_base = min(out_start, p.rows - 128u);
  const uint write_from = out_start - row_base;
  const uint sg_m = sg >> 1;
  const uint sg_n = sg & 1u;
  const uint rb = tg.x * 2u + sg_n;

  alignas(16) threadgroup half b_stage[2][2][32 * 64];
  threadgroup half4 *b4 = reinterpret_cast<threadgroup half4 *>(b_stage[sg_n][sg_m]) + lane * 16u;
  const device half4 *x_base = x + ulong(row_base) * 768ul;

  auto epilogue = [&](uint m_idx, uint c_local, float val) __attribute__((always_inline)) {
    if (m_idx < write_from) return;
    const uint row = row_base + m_idx;
    const uint col = rb * 32u + c_local;
    if (col >= p.out_cols) return;
    if (p.has_eora) val += eora_a_dot(eora_a, eora_t, rb, c_local, row);
    out[ulong(row) * ulong(p.out_stride) + ulong(p.out_offset + col)] = bfloat(val);
  };

  auto step_fn = [&](auto matmul_step) __attribute__((always_inline)) {
    for (uint g = 0u; g < 24u; ++g) {
      const ulong idx_g = ulong(rb) * 24ul + ulong(g);
      const half scale = sc[idx_g * 32ul + ulong(lane)];
      const device uint4 *wp = pay + idx_g * 128ul + ulong(lane);
      stage_nf4_half64(wp[(sg_m * 2u) * 32u], wp[(sg_m * 2u + 1u) * 32u], scale, b4);
      matmul_step(g * 128u);
    }
  };
  run_mpp_direct_a_128<3072u>(reinterpret_cast<const device half *>(x_base), sg_m, sg_n, b_stage, step_fn, epilogue);
}

kernel void fv51_attn_kv_nf5_mpp128(const device uchar *k_pay [[buffer(0)]],
                                    const device half *k_sc [[buffer(1)]],
                                    const device uchar *v_pay [[buffer(2)]],
                                    const device half *v_sc [[buffer(3)]],
                                    const device half4 *x_rot [[buffer(4)]],
                                    device bfloat *keys_out [[buffer(5)]],
                                    device bfloat *values_out [[buffer(6)]],
                                    constant Fv51AttnQkvParams &p [[buffer(7)]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint2 tg [[threadgroup_position_in_grid]]) {
  (void)tid;
  const uint out_start = tg.y * 128u;
  if (out_start >= p.rows || p.rows < 128u) return;
  const uint row_base = min(out_start, p.rows - 128u);
  const uint write_from = out_start - row_base;
  const uint sg_m = sg >> 1;
  const uint sg_n = sg & 1u;
  const uint blk = tg.x * 2u + sg_n;
  const bool do_k = (p.include_kv & 4u) != 0u;
  const bool is_v = !do_k || (blk >= 32u);
  const uint rb = (do_k && is_v) ? (blk - 32u) : blk;
  const ulong slot_off = ulong((is_v ? p.v_bits : p.k_bits) * p.rows);
  const device uchar *pay = is_v ? v_pay : k_pay;
  const device half *sc = is_v ? v_sc : k_sc;
  device bfloat *dst = is_v ? values_out : keys_out;

  alignas(16) threadgroup half b_stage[2][2][32 * 64];
  threadgroup half4 *b4 = reinterpret_cast<threadgroup half4 *>(b_stage[sg_n][sg_m]) + lane * 16u;
  const device half4 *x_base = x_rot + (slot_off + ulong(row_base)) * 576ul;

  auto epilogue = [&](uint m_idx, uint c_local, float val) __attribute__((always_inline)) {
    if (m_idx < write_from) return;
    const uint row = row_base + m_idx;
    dst[ulong(row) * 1024ul + ulong(rb * 32u + c_local)] = bfloat(val);
  };

  auto step_fn = [&](auto matmul_step) __attribute__((always_inline)) {
    for (uint gp = 0u; gp < 18u; ++gp) {
      stage_nf5_half64(pay, sc, rb, gp * 2u + sg_m, lane, b4);
      matmul_step(gp * 128u);
    }
  };
  run_mpp_direct_a_128<2304u>(reinterpret_cast<const device half *>(x_base), sg_m, sg_n, b_stage, step_fn, epilogue);
}

// ============================================================================
// Contiguous Sorted-Route Direct-A MoE MPP (zero a_stage, 3-bucket tiles)
// Layout in moe_tiles:
//   [0]                             = uint4(72, total1, 1, 0)
//   [1]                             = uint4(72, total2, 1, 0)
//   [2]                             = uint4(18, total32, 1, 0)
//   [3 .. 3 + totalRoutes - 1]      = 1r: uint4(expert, sidx0, 0, 0)
//   [3 + totalRoutes ..]            = 2r: uint4(expert, sidx0, sidx1, 0)
//   [3 + 2 * totalRoutes ..]        = mpp32_direct (4..32 routes)
// ============================================================================
kernel void fv51_moe_group_tiles_v4_m32(const device uint *selected [[buffer(0)]],
                                        device uint4 *moe_tiles [[buffer(1)]],
                                        device uint *sorted_routes [[buffer(2)]],
                                        constant Fv51MoeParams &p [[buffer(3)]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        uint sg [[simdgroup_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]]) {
  threadgroup atomic_uint tg_cnt[128], tg_cursor[128];
  threadgroup uint sg_cnt[4], sg_1[4], sg_2[4], sg_32[4];
  const uint total_routes = p.rows * p.routes_per_row;
  atomic_store_explicit(&tg_cnt[tid], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint r = tid; r < total_routes; r += 128u) {
    const uint e = selected[r];
    if (e < 128u) atomic_fetch_add_explicit(&tg_cnt[e], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint cnt = atomic_load_explicit(&tg_cnt[tid], memory_order_relaxed);
  const uint my_n32_full = cnt >> 5;
  const uint rem32 = cnt & 31u;
  const uint my_n32 = my_n32_full + ((rem32 >= 4u) ? 1u : 0u);
  const uint my_n2 = (rem32 >= 2u && rem32 < 4u) ? 1u : 0u;
  const uint my_n1 = (rem32 == 1u || rem32 == 3u) ? 1u : 0u;

  const uint excl_cnt = simd_prefix_exclusive_sum(cnt), sum_cnt = simd_sum(cnt);
  const uint excl1 = simd_prefix_exclusive_sum(my_n1), sum1 = simd_sum(my_n1);
  const uint excl2 = simd_prefix_exclusive_sum(my_n2), sum2 = simd_sum(my_n2);
  const uint excl32 = simd_prefix_exclusive_sum(my_n32), sum32 = simd_sum(my_n32);
  if (lane == 0u) {
    sg_cnt[sg] = sum_cnt; sg_1[sg] = sum1; sg_2[sg] = sum2; sg_32[sg] = sum32;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint off_cnt = 0u, off1 = 0u, off2 = 0u, off32 = 0u;
  for (uint s = 0u; s < sg; ++s) {
    off_cnt += sg_cnt[s]; off1 += sg_1[s]; off2 += sg_2[s]; off32 += sg_32[s];
  }
  const uint base_off = off_cnt + excl_cnt;
  const uint base1 = off1 + excl1, base2 = off2 + excl2, base32 = off32 + excl32;

  atomic_store_explicit(&tg_cursor[tid], base_off, memory_order_relaxed);
  if (tid == 0u) {
    moe_tiles[0] = uint4(72u, sg_1[0] + sg_1[1] + sg_1[2] + sg_1[3], 1u, 0u);
    moe_tiles[1] = uint4(72u, sg_2[0] + sg_2[1] + sg_2[2] + sg_2[3], 1u, 0u);
    moe_tiles[2] = uint4(18u, sg_32[0] + sg_32[1] + sg_32[2] + sg_32[3], 1u, 0u);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint r = tid; r < total_routes; r += 128u) {
    const uint e = selected[r];
    if (e < 128u) {
      const uint dst = atomic_fetch_add_explicit(&tg_cursor[e], 1u, memory_order_relaxed);
      sorted_routes[dst] = r;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (cnt == 0u) return;
  const uint kOff1 = 3u, kOff2 = 3u + total_routes, kOff32 = 3u + 2u * total_routes;
  uint cur = base_off;
  for (uint t = 0u; t < my_n32_full; ++t) {
    moe_tiles[kOff32 + base32 + t] = uint4(tid, cur, 32u, 0u);
    cur += 32u;
  }
  if (rem32 >= 4u) {
    moe_tiles[kOff32 + base32 + my_n32_full] = uint4(tid, cur, rem32, 0u);
    return;
  }
  if (rem32 >= 2u) {
    moe_tiles[kOff2 + base2] = uint4(tid, cur, cur + 1u, 0u);
    cur += 2u;
  }
  if (rem32 == 1u || rem32 == 3u) {
    moe_tiles[kOff1 + base1] = uint4(tid, cur, 0u, 0u);
  }
}

// Gather x_rot into contiguous sorted_x_rot + zero 128 padding rows in sorted_x_rot and moe_dn_rot.
// Grid: (totalRoutes + 128, 1, 1), TG: (128, 1, 1).
kernel void fv51_moe_gather_sorted_x(const device uint *sorted_routes [[buffer(0)]],
                                     const device half4 *x_rot [[buffer(1)]],
                                     device half4 *sorted_x_rot [[buffer(2)]],
                                     device half4 *dn_rot [[buffer(3)]],
                                     constant Fv51MoeParams &p [[buffer(4)]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint sidx [[threadgroup_position_in_grid]]) {
  const uint total_routes = p.rows * p.routes_per_row;
  if (sidx < total_routes) {
    const uint src_row = sorted_routes[sidx] / p.routes_per_row;
    const device half4 *src = x_rot + ulong(src_row) * 576ul;
    device half4 *dst = sorted_x_rot + ulong(sidx) * 576ul;
    for (uint k = tid; k < 576u; k += 128u) dst[k] = src[k];
  } else if (sidx < total_routes + 128u) {
    device half4 *dst_x = sorted_x_rot + ulong(sidx) * 576ul;
    device half4 *dst_d = dn_rot + ulong(sidx) * 288ul;
    for (uint k = tid; k < 576u; k += 128u) dst_x[k] = half4(0.0h);
    for (uint k = tid; k < 288u; k += 128u) dst_d[k] = half4(0.0h);
  }
}

kernel void fv51_moe_gu_1r_v4(const device uchar *gu_pay [[buffer(0)]],
                              const device half *gu_al [[buffer(1)]],
                              const device uint4 *meta [[buffer(2)]],
                              const device uint4 *moe_tiles [[buffer(3)]],
                              const device half4 *sorted_x_rot [[buffer(4)]],
                              const constant half4 *exp_cb128k [[buffer(5)]],
                              device float *gu_out [[buffer(6)]],
                              constant Fv51MoeParams &p [[buffer(7)]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint2 tg [[threadgroup_position_in_grid]]) {
  (void)p;
  const uint4 tile = moe_tiles[3u + tg.y];
  const uint expert = tile.x, sidx = tile.y;
  const uint sg = tid >> 5, lane = tid & 31u;
  const uint4 m = meta[expert];
  const device uchar *chunk = gu_pay + ulong(m.z) + (ulong(tg.x) * 4ul + ulong(sg)) * ulong(m.x * 576u);
  threadgroup float red[128];
  red[tid] = trellis_chunk_576<float4>(chunk, m.x, lane, sorted_x_rot + ulong(sidx) * 576ul + ulong(sg) * 144ul,
                                       exp_cb128k);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 32u) {
    const uint col = tg.x * 32u + lane;
    gu_out[ulong(sidx) * 2304ul + ulong(col)] =
        (red[lane] + red[lane + 32u] + red[lane + 64u] + red[lane + 96u]) *
        (float(gu_al[ulong(expert) * 2304ul + ulong(col)]) * kTrellisScale);
  }
}

kernel void fv51_moe_gu_2r_v4(const device uchar *gu_pay [[buffer(0)]],
                              const device half *gu_al [[buffer(1)]],
                              const device uint4 *meta [[buffer(2)]],
                              const device uint4 *moe_tiles [[buffer(3)]],
                              const device half4 *sorted_x_rot [[buffer(4)]],
                              const constant half4 *exp_cb128k [[buffer(5)]],
                              device float *gu_out [[buffer(6)]],
                              constant Fv51MoeParams &p [[buffer(7)]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint2 tg [[threadgroup_position_in_grid]]) {
  const uint total_routes = p.rows * p.routes_per_row;
  const uint4 tile = moe_tiles[3u + total_routes + tg.y];
  const uint expert = tile.x, s0 = tile.y, s1 = tile.z;
  const uint sg = tid >> 5, lane = tid & 31u;
  const uint4 m = meta[expert];
  const device uchar *chunk = gu_pay + ulong(m.z) + (ulong(tg.x) * 4ul + ulong(sg)) * ulong(m.x * 576u);
  const ulong sg_off = ulong(sg) * 144ul;
  const float2 partial = trellis_chunk_576_2r<float4>(chunk, m.x, lane,
                                                      sorted_x_rot + ulong(s0) * 576ul + sg_off,
                                                      sorted_x_rot + ulong(s1) * 576ul + sg_off, exp_cb128k);
  threadgroup float2 red2[4][32];
  red2[sg][lane] = partial;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 32u) {
    const uint col = tg.x * 32u + lane;
    const float2 sum = (red2[0][lane] + red2[1][lane] + red2[2][lane] + red2[3][lane]) *
                       (float(gu_al[ulong(expert) * 2304ul + ulong(col)]) * kTrellisScale);
    gu_out[ulong(s0) * 2304ul + ulong(col)] = sum.x;
    gu_out[ulong(s1) * 2304ul + ulong(col)] = sum.y;
  }
}

kernel void fv51_moe_dn_1r_v4(const device uchar *dn_pay [[buffer(0)]],
                              const device half *dn_al [[buffer(1)]],
                              const device uint4 *meta [[buffer(2)]],
                              const device uint4 *moe_tiles [[buffer(3)]],
                              const device uint *sorted_routes [[buffer(4)]],
                              const device uint *route_rows [[buffer(5)]],
                              const device half4 *dn_rot [[buffer(6)]],
                              const constant half4 *exp_cb128k [[buffer(7)]],
                              device bfloat *expert_out [[buffer(8)]],
                              constant Fv51MoeParams &p [[buffer(9)]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint2 tg [[threadgroup_position_in_grid]]) {
  (void)p;
  const uint4 tile = moe_tiles[3u + tg.y];
  const uint expert = tile.x, sidx = tile.y;
  const uint sg = tid >> 5, lane = tid & 31u;
  const uint4 m = meta[expert];
  const device uchar *chunk = dn_pay + ulong(m.w) + (ulong(tg.x) * 2ul + ulong(sg)) * ulong(m.y * 576u);
  threadgroup float red[64];
  red[tid] = trellis_chunk_576<float4>(chunk, m.y, lane, dn_rot + ulong(sidx) * 288ul + ulong(sg) * 144ul,
                                       exp_cb128k);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 32u) {
    const uint col = tg.x * 32u + lane;
    const uint dst_row = route_rows[sorted_routes[sidx]];
    expert_out[ulong(dst_row) * 2304ul + ulong(col)] =
        bfloat((red[lane] + red[lane + 32u]) * (float(dn_al[ulong(expert) * 2304ul + ulong(col)]) * kTrellisScale));
  }
}

kernel void fv51_moe_dn_2r_v4(const device uchar *dn_pay [[buffer(0)]],
                              const device half *dn_al [[buffer(1)]],
                              const device uint4 *meta [[buffer(2)]],
                              const device uint4 *moe_tiles [[buffer(3)]],
                              const device uint *sorted_routes [[buffer(4)]],
                              const device uint *route_rows [[buffer(5)]],
                              const device half4 *dn_rot [[buffer(6)]],
                              const constant half4 *exp_cb128k [[buffer(7)]],
                              device bfloat *expert_out [[buffer(8)]],
                              constant Fv51MoeParams &p [[buffer(9)]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint2 tg [[threadgroup_position_in_grid]]) {
  const uint total_routes = p.rows * p.routes_per_row;
  const uint4 tile = moe_tiles[3u + total_routes + tg.y];
  const uint expert = tile.x, s0 = tile.y, s1 = tile.z;
  const uint sg = tid >> 5, lane = tid & 31u;
  const uint4 m = meta[expert];
  const device uchar *chunk = dn_pay + ulong(m.w) + (ulong(tg.x) * 2ul + ulong(sg)) * ulong(m.y * 576u);
  const ulong sg_off = ulong(sg) * 144ul;
  const float2 partial = trellis_chunk_576_2r<float4>(chunk, m.y, lane,
                                                      dn_rot + ulong(s0) * 288ul + sg_off,
                                                      dn_rot + ulong(s1) * 288ul + sg_off, exp_cb128k);
  threadgroup float2 red2[2][32];
  red2[sg][lane] = partial;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 32u) {
    const uint col = tg.x * 32u + lane;
    const float2 sum = (red2[0][lane] + red2[1][lane]) *
                       (float(dn_al[ulong(expert) * 2304ul + ulong(col)]) * kTrellisScale);
    expert_out[ulong(route_rows[sorted_routes[s0]]) * 2304ul + ulong(col)] = bfloat(sum.x);
    expert_out[ulong(route_rows[sorted_routes[s1]]) * 2304ul + ulong(col)] = bfloat(sum.y);
  }
}

// Zero-a_stage, zero-threadgroup_barrier direct-A MoE MPP32 (4..32 contiguous routes).
kernel void fv51_moe_gu_mpp32_direct(const device uchar *gu_pay [[buffer(0)]],
                                     const device half *gu_al [[buffer(1)]],
                                     const device uint4 *meta [[buffer(2)]],
                                     const device uint4 *moe_tiles [[buffer(3)]],
                                     const device half *sorted_x_rot [[buffer(4)]],
                                     const constant half4 *exp_cb128k [[buffer(5)]],
                                     device float *gu_out [[buffer(6)]],
                                     constant Fv51MoeParams &p [[buffer(7)]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]],
                                     uint2 tg [[threadgroup_position_in_grid]]) {
  (void)tid;
  const uint total_routes = p.rows * p.routes_per_row;
  const uint4 tile = moe_tiles[3u + 2u * total_routes + tg.y];
  const uint expert = tile.x, sidx_start = tile.y, live = tile.z;
  const uint row_blk = tg.x * 4u + sg;
  if (row_blk >= 72u || live == 0u) return;
  const uint4 m = meta[expert];
  const uint r = m.x;
  const ulong off = ulong(m.z);

  alignas(16) threadgroup half b_stage[4][32 * 64];
  threadgroup float tg_scale[4][32];
  tg_scale[sg][lane] = float(gu_al[ulong(expert) * 2304ul + ulong(row_blk * 32u + lane)]) * kTrellisScale;
  simdgroup_barrier(mem_flags::mem_threadgroup);

  threadgroup half *b_own = b_stage[sg];
  threadgroup half4 *b4 = reinterpret_cast<threadgroup half4 *>(b_own) + lane * 16u;
  const device half *x_base = sorted_x_rot + ulong(sidx_start) * 2304ul;

  auto epilogue = [&](uint m_idx, uint c_local, float val) __attribute__((always_inline)) {
    if (m_idx >= live) return;
    gu_out[ulong(sidx_start + m_idx) * 2304ul + ulong(row_blk * 32u + c_local)] = val * tg_scale[sg][c_local];
  };
  auto step_fn = [&](auto matmul_step) __attribute__((always_inline)) {
    for (uint c = 0u; c < 4u; ++c) {
      const device uchar *chunk = gu_pay + off + (ulong(row_blk) * 4ul + ulong(c)) * ulong(r * 576u);
      trellis_walk_chunk_576_grp(chunk, r, lane,
                                 [&](uint g, ushort4 s0, ushort4 s1, ushort4 s2, ushort4 s3)
                                     __attribute__((always_inline)) {
                                   trellis_store4_signed(s0, exp_cb128k, b4 + 0u);
                                   trellis_store4_signed(s1, exp_cb128k, b4 + 4u);
                                   trellis_store4_signed(s2, exp_cb128k, b4 + 8u);
                                   trellis_store4_signed(s3, exp_cb128k, b4 + 12u);
                                   matmul_step(c * 576u + g * 64u);
                                 });
    }
  };
  if (live <= 8u) run_mpp_direct_a_small<2304u, 8>(x_base, b_own, step_fn, epilogue);
  else if (live <= 16u) run_mpp_direct_a_small<2304u, 16>(x_base, b_own, step_fn, epilogue);
  else run_mpp_direct_a_32<2304u>(x_base, b_own, step_fn, epilogue);
}

kernel void fv51_moe_dn_mpp32_direct(const device uchar *dn_pay [[buffer(0)]],
                                     const device half *dn_al [[buffer(1)]],
                                     const device uint4 *meta [[buffer(2)]],
                                     const device uint4 *moe_tiles [[buffer(3)]],
                                     const device uint *sorted_routes [[buffer(4)]],
                                     const device uint *route_rows [[buffer(5)]],
                                     const device half *dn_rot [[buffer(6)]],
                                     const constant half4 *exp_cb128k [[buffer(7)]],
                                     device bfloat *expert_out [[buffer(8)]],
                                     constant Fv51MoeParams &p [[buffer(9)]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]],
                                     uint2 tg [[threadgroup_position_in_grid]]) {
  const uint total_routes = p.rows * p.routes_per_row;
  const uint4 tile = moe_tiles[3u + 2u * total_routes + tg.y];
  const uint expert = tile.x, sidx_start = tile.y, live = tile.z;
  const uint row_blk = tg.x * 4u + sg;
  if (row_blk >= 72u || live == 0u) return;
  const uint4 m = meta[expert];
  const uint r = m.y;
  const ulong off = ulong(m.w);

  alignas(16) threadgroup half b_stage[4][32 * 64];
  threadgroup uint tg_dst_row[32];
  threadgroup float tg_scale[4][32];
  if (tid < live) tg_dst_row[tid] = route_rows[sorted_routes[sidx_start + tid]];
  tg_scale[sg][lane] = float(dn_al[ulong(expert) * 2304ul + ulong(row_blk * 32u + lane)]) * kTrellisScale;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  threadgroup half *b_own = b_stage[sg];
  threadgroup half4 *b4 = reinterpret_cast<threadgroup half4 *>(b_own) + lane * 16u;
  const device half *x_base = dn_rot + ulong(sidx_start) * 1152ul;

  auto epilogue = [&](uint m_idx, uint c_local, float val) __attribute__((always_inline)) {
    if (m_idx >= live) return;
    expert_out[ulong(tg_dst_row[m_idx]) * 2304ul + ulong(row_blk * 32u + c_local)] =
        bfloat(val * tg_scale[sg][c_local]);
  };
  auto step_fn = [&](auto matmul_step) __attribute__((always_inline)) {
    for (uint c = 0u; c < 2u; ++c) {
      const device uchar *chunk = dn_pay + off + (ulong(row_blk) * 2ul + ulong(c)) * ulong(r * 576u);
      trellis_walk_chunk_576_grp(chunk, r, lane,
                                 [&](uint g, ushort4 s0, ushort4 s1, ushort4 s2, ushort4 s3)
                                     __attribute__((always_inline)) {
                                   trellis_store4_signed(s0, exp_cb128k, b4 + 0u);
                                   trellis_store4_signed(s1, exp_cb128k, b4 + 4u);
                                   trellis_store4_signed(s2, exp_cb128k, b4 + 8u);
                                   trellis_store4_signed(s3, exp_cb128k, b4 + 12u);
                                   matmul_step(c * 576u + g * 64u);
                                 });
    }
  };
  if (live <= 8u) run_mpp_direct_a_small<1152u, 8>(x_base, b_own, step_fn, epilogue);
  else if (live <= 16u) run_mpp_direct_a_small<1152u, 16>(x_base, b_own, step_fn, epilogue);
  else run_mpp_direct_a_32<1152u>(x_base, b_own, step_fn, epilogue);
}
