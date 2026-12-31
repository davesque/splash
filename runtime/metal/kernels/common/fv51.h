#pragma once

#include <metal_stdlib>
using namespace metal;

#include "metal/abi/Fv51.h"
#include "metal/kernels/common/hadamard.h"
#include "metal/kernels/common/softcapped_swiglu.h"

// Shared constants, codebook LUTs, FWHT/R51 blocks, EoRA/router helpers,
// and trellis chunk walkers used across FV51 kernel translation units.

constant constexpr half kNf4H[16] = {
    -2.73242h, -2.06836h, -1.61816h, -1.25586h, -0.942382h, -0.656738h, -0.387939h, -0.128418h,
     0.128418h, 0.387939h, 0.656738h, 0.942382h, 1.25586h,   1.61816h,   2.06836h,   2.73242h,
};

constant constexpr half kNf3H[8] = {
    -2.15234h, -1.34375h, -0.755859h, -0.245117h, 0.245117h, 0.755859h, 1.34375h, 2.15234h,
};

constant constexpr half kNf5H[32] = {
    -3.26172h, -2.69141h, -2.31836h, -2.02930h, -1.78809h, -1.57715h, -1.38770h, -1.21289h,
    -1.04980h, -0.895507h, -0.748046h, -0.605469h, -0.467285h, -0.331787h, -0.198364h, -0.065979h,
     0.065979h, 0.198364h, 0.331787h, 0.467285h, 0.605469h, 0.748046h, 0.895507h, 1.04980h,
     1.21289h,  1.38770h,  1.57715h,  1.78809h,  2.02930h,  2.31836h,  2.69141h,  3.26172h,
};

// Pairwise LUTs cut lookup count and shift/mask ALU 2x on NF3/NF4 decoders.
#define FV51_NF4_PAIR_ROW(h)                                                                                          \
  half2(kNf4H[0], kNf4H[h]),  half2(kNf4H[1], kNf4H[h]),  half2(kNf4H[2], kNf4H[h]),  half2(kNf4H[3], kNf4H[h]),     \
  half2(kNf4H[4], kNf4H[h]),  half2(kNf4H[5], kNf4H[h]),  half2(kNf4H[6], kNf4H[h]),  half2(kNf4H[7], kNf4H[h]),     \
  half2(kNf4H[8], kNf4H[h]),  half2(kNf4H[9], kNf4H[h]),  half2(kNf4H[10], kNf4H[h]), half2(kNf4H[11], kNf4H[h]),    \
  half2(kNf4H[12], kNf4H[h]), half2(kNf4H[13], kNf4H[h]), half2(kNf4H[14], kNf4H[h]), half2(kNf4H[15], kNf4H[h])

constant constexpr half2 kNf4H2[256] = {
    FV51_NF4_PAIR_ROW(0),  FV51_NF4_PAIR_ROW(1),  FV51_NF4_PAIR_ROW(2),  FV51_NF4_PAIR_ROW(3),
    FV51_NF4_PAIR_ROW(4),  FV51_NF4_PAIR_ROW(5),  FV51_NF4_PAIR_ROW(6),  FV51_NF4_PAIR_ROW(7),
    FV51_NF4_PAIR_ROW(8),  FV51_NF4_PAIR_ROW(9),  FV51_NF4_PAIR_ROW(10), FV51_NF4_PAIR_ROW(11),
    FV51_NF4_PAIR_ROW(12), FV51_NF4_PAIR_ROW(13), FV51_NF4_PAIR_ROW(14), FV51_NF4_PAIR_ROW(15),
};
#undef FV51_NF4_PAIR_ROW

#define FV51_NF3_PAIR_ROW(h)                                                                                          \
  half2(kNf3H[0], kNf3H[h]), half2(kNf3H[1], kNf3H[h]), half2(kNf3H[2], kNf3H[h]), half2(kNf3H[3], kNf3H[h]),        \
  half2(kNf3H[4], kNf3H[h]), half2(kNf3H[5], kNf3H[h]), half2(kNf3H[6], kNf3H[h]), half2(kNf3H[7], kNf3H[h])

constant constexpr half2 kNf3H2[64] = {
    FV51_NF3_PAIR_ROW(0), FV51_NF3_PAIR_ROW(1), FV51_NF3_PAIR_ROW(2), FV51_NF3_PAIR_ROW(3),
    FV51_NF3_PAIR_ROW(4), FV51_NF3_PAIR_ROW(5), FV51_NF3_PAIR_ROW(6), FV51_NF3_PAIR_ROW(7),
};
#undef FV51_NF3_PAIR_ROW

constant constexpr float kTrellisScale = 8.0f / 9.0f;
constant constexpr float kInvSqrt128 = 0.08838834764831845f;
constant constexpr float kInvSqrt8 = 0.35355339059327373f;

__attribute__((always_inline)) inline half2 nf3_pair(uint l4, uint h2) {
  return kNf3H2[(l4 & 3u) | ((h2 << 2) & 4u) | ((l4 << 1) & 24u) | ((h2 << 4) & 32u)];
}

// Unpacks 16 NF3 weights (4 half4 vectors) from one 32-bit low word and 16-bit high word.
__attribute__((always_inline)) inline void nf3_decode16(uint lw, uint hw, thread half4 &w0, thread half4 &w1,
                                                        thread half4 &w2, thread half4 &w3) {
  w0 = half4(nf3_pair(lw, hw),             nf3_pair(lw >> 4, hw >> 2));
  w1 = half4(nf3_pair(lw >> 8, hw >> 4),   nf3_pair(lw >> 12, hw >> 6));
  w2 = half4(nf3_pair(lw >> 16, hw >> 8),  nf3_pair(lw >> 20, hw >> 10));
  w3 = half4(nf3_pair(lw >> 24, hw >> 12), nf3_pair(lw >> 28, hw >> 14));
}

inline float fwht128_tg(float v, uint sg, uint lane, threadgroup float buf[4][32]) {
  v = hadamard32(v, lane);
  buf[sg][lane] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float v0 = buf[0][lane], v1 = buf[1][lane], v2 = buf[2][lane], v3 = buf[3][lane];
  float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
  float r = (sg == 0u) ? (a0 + a2) : (sg == 1u) ? (a1 + a3) : (sg == 2u) ? (a0 - a2) : (a1 - a3);
  return r * kInvSqrt128;
}

inline float fwht256_tg(float v, uint sg, uint lane, threadgroup float buf[8][32]) {
  v = hadamard32(v, lane);
  buf[sg][lane] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float x0 = buf[0][lane], x1 = buf[1][lane], x2 = buf[2][lane], x3 = buf[3][lane];
  float x4 = buf[4][lane], x5 = buf[5][lane], x6 = buf[6][lane], x7 = buf[7][lane];
  float a0 = x0 + x1, a1 = x0 - x1, a2 = x2 + x3, a3 = x2 - x3;
  float a4 = x4 + x5, a5 = x4 - x5, a6 = x6 + x7, a7 = x6 - x7;
  float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
  float b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;
  float r;
  switch (sg) {
  case 0u: r = b0 + b4; break;
  case 1u: r = b1 + b5; break;
  case 2u: r = b2 + b6; break;
  case 3u: r = b3 + b7; break;
  case 4u: r = b0 - b4; break;
  case 5u: r = b1 - b5; break;
  case 6u: r = b2 - b6; break;
  default: r = b3 - b7; break;
  }
  return r * 0.0625f;
}

// Computes one 256-element R51-2304 output block: Q9 mixing, sign flip, and 256-pt FWHT.
__attribute__((always_inline)) inline half r51_block_2304(const device bfloat *xr, const device float *signs,
                                                          const device float *q9, uint blk, uint tid, uint sg,
                                                          uint lane, threadgroup float (&buf)[8][32]) {
  float acc = 0.0f;
  for (uint j = 0u; j < 9u; ++j) {
    uint idx = j * 256u + tid;
    acc = fma(q9[blk * 9u + j], signs[idx] * float(xr[idx]), acc);
  }
  return half(clamp(fwht256_tg(acc, sg, lane, buf), -65504.0f, 65504.0f));
}

// Threadgroup dot product for one EoRA-B rank row against a BF16 activation row.
template <uint VecCount, uint Threads>
__attribute__((always_inline)) inline void fv51_eora_b_dot(const device half4 *br4, const device bfloat4 *xr4,
                                                           device float *dst, uint tid, uint sg, uint lane,
                                                           threadgroup float *red) {
  float4 acc4 = float4(0.0f);
  for (uint k = tid; k < VecCount; k += Threads) {
    acc4 = fma(float4(br4[k]), float4(xr4[k]), acc4);
  }
  float acc = simd_sum(acc4.x + acc4.y + acc4.z + acc4.w);
  constexpr uint kSgs = Threads / 32u;
  if (lane == 0u) red[sg] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float total = 0.0f;
#pragma unroll
    for (uint s = 0u; s < kSgs; ++s) total += red[s];
    *dst = total;
  }
}

// Threadgroup dot product for one FP32 attention-sink row against a 2304-wide BF16 activation row.
__attribute__((always_inline)) inline void fv51_sink_dot_2304(const device float4 *wr4, const device bfloat4 *xr4,
                                                              device bfloat *dst, uint tid, uint sg, uint lane,
                                                              threadgroup float *red) {
  float4 acc4 = float4(0.0f);
  for (uint k = tid; k < 576u; k += 256u) {
    acc4 = fma(wr4[k], float4(xr4[k]), acc4);
  }
  float acc = simd_sum(acc4.x + acc4.y + acc4.z + acc4.w);
  if (lane == 0u) red[sg] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float total = red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7];
    *dst = bfloat(total);
  }
}

// Single-simdgroup BF16 dot product for one MoE router expert row (width 2304).
__attribute__((always_inline)) inline float fv51_router_expert_dot(const device bfloat *router_w,
                                                                   const device bfloat *xr, uint expert, uint lane) {
  const device bfloat4 *wr4 = reinterpret_cast<const device bfloat4 *>(router_w + ulong(expert) * 2304ul);
  const device bfloat4 *xr4 = reinterpret_cast<const device bfloat4 *>(xr);
  float4 acc4 = float4(0.0f);
  for (uint k = lane; k < 576u; k += 32u) {
    acc4 = fma(float4(wr4[k]), float4(xr4[k]), acc4);
  }
  return simd_sum(acc4.x + acc4.y + acc4.z + acc4.w);
}

// Top-8 biased sigmoid selection in simdgroup 0 over 128 shared ranked/sigmoid scores.
__attribute__((always_inline)) inline void fv51_topk8_select_sg0(const threadgroup float *sh_ranked,
                                                                 const threadgroup float *sh_sig,
                                                                 threadgroup float *ordered, device uint *selected,
                                                                 device float *routing_weights,
                                                                 device uint *route_rows, ulong base, uint lane) {
  float ls[4];
  for (uint s = 0u; s < 4u; ++s) ls[s] = sh_ranked[lane + s * 32u];

  for (uint rank = 0u; rank < 8u; ++rank) {
    float best = -INFINITY;
    uint best_s = 0u;
    for (uint s = 0u; s < 4u; ++s) {
      if (ls[s] > best) {
        best = ls[s];
        best_s = s;
      }
    }
    const float row_best = simd_max(best);
    const uint cand = (best == row_best) ? (lane + best_s * 32u) : 0xFFFFFFFFu;
    uint winner = simd_min(cand);
    if (winner >= 128u) winner = rank;
    if (cand == winner) ls[best_s] = -INFINITY;
    if (lane == 0u) {
      ordered[rank] = sh_sig[winner];
      selected[base + rank] = winner;
      route_rows[base + rank] = uint(base + rank);
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  if (lane < 8u) {
    const float denom = ordered[0] + ordered[1] + ordered[2] + ordered[3] +
                        ordered[4] + ordered[5] + ordered[6] + ordered[7];
    routing_weights[base + lane] = (ordered[lane] / (denom + 1e-20f)) * 8.0f;
  }
}

inline float eora_a_dot(const device half4 *eora_a, const device float4 *t_in, uint row_blk, uint col_in_32, uint row) {
  const device half4 *ap = eora_a + ulong(row_blk) * 256ul + ulong(col_in_32);
  const device float4 *tp = t_in + ulong(row) * 8ul;
  float4 acc = float4(0.0f);
  for (uint k = 0u; k < 8u; ++k) {
    acc = fma(float4(ap[k * 32u]), tp[k], acc);
  }
  return acc.x + acc.y + acc.z + acc.w;
}

inline uint fshl32(uint hi, uint lo, uint shift) {
  return (hi << shift) | (lo >> (32u - shift));
}

// 4-step trellis hash: maps 4 state indices to 128 KB codebook indices and returns sign bits in h0.
__attribute__((always_inline)) inline ushort4 trellis_hash4(ushort4 s0, thread ushort4 &h0) {
  h0 = (s0 ^ (s0 >> 8)) * ushort4(34997u);
  h0 = (h0 ^ (h0 >> 7)) * ushort4(56109u);
  ushort4 u0 = h0 ^ (h0 >> 9);
  return (u0 & ushort4(0x0FFFu)) | ((u0 >> 2) & ushort4(0x3000u));
}

// Decodes 4 trellis weights with sign flips applied once to reuse across multiple rows or tile staging.
template <typename CbPtr>
__attribute__((always_inline)) inline void trellis_load4_signed(ushort4 s0, CbPtr cb128k,
                                                                thread half4 &w0, thread half4 &w1,
                                                                thread half4 &w2, thread half4 &w3) {
  ushort4 h0;
  ushort4 i0 = trellis_hash4(s0, h0);
  w0 = cb128k[i0.x]; w1 = cb128k[i0.y]; w2 = cb128k[i0.z]; w3 = cb128k[i0.w];
  w0 = as_type<half4>(as_type<ushort4>(w0) ^ ushort4(0u, 0u, (h0.x & 0x1000u) << 3, (h0.x & 0x2000u) << 2));
  w1 = as_type<half4>(as_type<ushort4>(w1) ^ ushort4(0u, 0u, (h0.y & 0x1000u) << 3, (h0.y & 0x2000u) << 2));
  w2 = as_type<half4>(as_type<ushort4>(w2) ^ ushort4(0u, 0u, (h0.z & 0x1000u) << 3, (h0.z & 0x2000u) << 2));
  w3 = as_type<half4>(as_type<ushort4>(w3) ^ ushort4(0u, 0u, (h0.w & 0x1000u) << 3, (h0.w & 0x2000u) << 2));
}

// Unpacks one 576-element trellis chunk (9 groups x 16 states) for bit-rate r in 4..8,
// invoking emit_group(g, s0, s1, s2, s3) per 16-state group.
template <typename Emit>
__attribute__((always_inline)) inline void trellis_walk_chunk_576_grp(const device uchar *chunk, uint r, uint lane,
                                                                      Emit emit_group) {
  if (r == 4u) {
    const device uint2 *p = reinterpret_cast<const device uint2 *>(chunk);
    uint prev = p[256u + lane].y;
    for (uint g = 0u; g < 9u; ++g) {
      uint2 v = p[g * 32u + lane];
      uint a = v.x, b = v.y;
      ushort4 s0 = ushort4(ushort(fshl32(prev, a, 4u)), ushort(fshl32(prev, a, 8u)),
                           ushort(fshl32(prev, a, 12u)), ushort(a >> 16));
      ushort4 s1 = ushort4(ushort(a >> 12), ushort(a >> 8), ushort(a >> 4), ushort(a));
      ushort4 s2 = ushort4(ushort(fshl32(a, b, 4u)), ushort(fshl32(a, b, 8u)),
                           ushort(fshl32(a, b, 12u)), ushort(b >> 16));
      ushort4 s3 = ushort4(ushort(b >> 12), ushort(b >> 8), ushort(b >> 4), ushort(b));
      emit_group(g, s0, s1, s2, s3);
      prev = b;
    }
  } else if (r == 5u) {
    uint prev = uint(reinterpret_cast<const device ushort *>(chunk + 2816u)[lane]);
    for (uint g = 0u; g < 9u; ++g) {
      const device uchar *gp = chunk + g * 320u;
      uint2 v = reinterpret_cast<const device uint2 *>(gp)[lane];
      ushort w2s = reinterpret_cast<const device ushort *>(gp + 256u)[lane];
      uint a = v.x, b = v.y, c = uint(w2s);
      ushort4 s0 = ushort4(ushort(fshl32(prev, a, 5u)), ushort(fshl32(prev, a, 10u)),
                           ushort(fshl32(prev, a, 15u)), ushort(a >> 12));
      ushort4 s1 = ushort4(ushort(a >> 7), ushort(a >> 2),
                           ushort(fshl32(a, b, 3u)), ushort(fshl32(a, b, 8u)));
      ushort4 s2 = ushort4(ushort(fshl32(a, b, 13u)), ushort(b >> 14),
                           ushort(b >> 9), ushort(b >> 4));
      ushort4 s3 = ushort4(ushort((b << 1) | (c >> 15)), ushort((b << 6) | (c >> 10)),
                           ushort((b << 11) | (c >> 5)), w2s);
      emit_group(g, s0, s1, s2, s3);
      prev = c;
    }
  } else if (r == 6u) {
    uint prev = reinterpret_cast<const device uint *>(chunk + 3328u)[lane];
    for (uint g = 0u; g < 9u; ++g) {
      const device uchar *gp = chunk + g * 384u;
      uint2 v = reinterpret_cast<const device uint2 *>(gp)[lane];
      uint c = reinterpret_cast<const device uint *>(gp + 256u)[lane];
      uint a = v.x, b = v.y;
      ushort4 s0 = ushort4(ushort(fshl32(prev, a, 6u)), ushort(fshl32(prev, a, 12u)),
                           ushort(a >> 14), ushort(a >> 8));
      ushort4 s1 = ushort4(ushort(a >> 2), ushort(fshl32(a, b, 4u)),
                           ushort(fshl32(a, b, 10u)), ushort(b >> 16));
      ushort4 s2 = ushort4(ushort(b >> 10), ushort(b >> 4),
                           ushort(fshl32(b, c, 2u)), ushort(fshl32(b, c, 8u)));
      ushort4 s3 = ushort4(ushort(fshl32(b, c, 14u)), ushort(c >> 12),
                           ushort(c >> 6), ushort(c));
      emit_group(g, s0, s1, s2, s3);
      prev = c;
    }
  } else if (r == 7u) {
    uint prev = uint(reinterpret_cast<const device ushort *>(chunk + 3968u)[lane]);
    for (uint g = 0u; g < 9u; ++g) {
      const device uchar *gp = chunk + g * 448u;
      uint2 v = reinterpret_cast<const device uint2 *>(gp)[lane];
      uint c = reinterpret_cast<const device uint *>(gp + 256u)[lane];
      ushort d_s = reinterpret_cast<const device ushort *>(gp + 384u)[lane];
      uint a = v.x, b = v.y, d = uint(d_s);
      ushort4 s0 = ushort4(ushort(fshl32(prev, a, 7u)), ushort(fshl32(prev, a, 14u)),
                           ushort(a >> 11), ushort(a >> 4));
      ushort4 s1 = ushort4(ushort(fshl32(a, b, 3u)), ushort(fshl32(a, b, 10u)),
                           ushort(b >> 15), ushort(b >> 8));
      ushort4 s2 = ushort4(ushort(b >> 1), ushort(fshl32(b, c, 6u)),
                           ushort(fshl32(b, c, 13u)), ushort(c >> 12));
      ushort4 s3 = ushort4(ushort(c >> 5), ushort((c << 2) | (d >> 14)),
                           ushort((c << 9) | (d >> 7)), d_s);
      emit_group(g, s0, s1, s2, s3);
      prev = d;
    }
  } else { // r == 8u
    const device uint4 *p = reinterpret_cast<const device uint4 *>(chunk);
    uint prev = p[256u + lane].w;
    for (uint g = 0u; g < 9u; ++g) {
      uint4 v = p[g * 32u + lane];
      uint a = v.x, b = v.y, c = v.z, d = v.w;
      ushort4 s0 = ushort4(ushort(fshl32(prev, a, 8u)), ushort(a >> 16), ushort(a >> 8), ushort(a));
      ushort4 s1 = ushort4(ushort(fshl32(a, b, 8u)), ushort(b >> 16), ushort(b >> 8), ushort(b));
      ushort4 s2 = ushort4(ushort(fshl32(b, c, 8u)), ushort(c >> 16), ushort(c >> 8), ushort(c));
      ushort4 s3 = ushort4(ushort(fshl32(c, d, 8u)), ushort(d >> 16), ushort(d >> 8), ushort(d));
      emit_group(g, s0, s1, s2, s3);
      prev = d;
    }
  }
}

template <typename Emit>
__attribute__((always_inline)) inline void trellis_walk_chunk_576(const device uchar *chunk, uint r, uint lane,
                                                                  Emit emit) {
  trellis_walk_chunk_576_grp(chunk, r, lane,
                             [&](uint g, ushort4 s0, ushort4 s1, ushort4 s2, ushort4 s3)
                                 __attribute__((always_inline)) {
                               emit(s0, s1, g * 16u);
                               emit(s2, s3, g * 16u + 8u);
                             });
}

// 1-row 4-step trellis decode; sign-flips x so the ALU overlaps with L2 codebook loads.
template <typename Acc4, typename XPtr, typename CbPtr>
__attribute__((always_inline)) inline void trellis_acc4(thread Acc4 &acc0, thread Acc4 &acc1, ushort4 s0,
                                                        XPtr x_chunk, CbPtr cb128k, uint x_base) {
  ushort4 h0;
  ushort4 i0 = trellis_hash4(s0, h0);
  half4 w0 = cb128k[i0.x], w1 = cb128k[i0.y], w2 = cb128k[i0.z], w3 = cb128k[i0.w];
  half4 x0 = as_type<half4>(as_type<ushort4>(x_chunk[x_base + 0u]) ^ ushort4(0u, 0u, (h0.x & 0x1000u) << 3, (h0.x & 0x2000u) << 2));
  half4 x1 = as_type<half4>(as_type<ushort4>(x_chunk[x_base + 1u]) ^ ushort4(0u, 0u, (h0.y & 0x1000u) << 3, (h0.y & 0x2000u) << 2));
  half4 x2 = as_type<half4>(as_type<ushort4>(x_chunk[x_base + 2u]) ^ ushort4(0u, 0u, (h0.z & 0x1000u) << 3, (h0.z & 0x2000u) << 2));
  half4 x3 = as_type<half4>(as_type<ushort4>(x_chunk[x_base + 3u]) ^ ushort4(0u, 0u, (h0.w & 0x1000u) << 3, (h0.w & 0x2000u) << 2));
  acc0 = fma(Acc4(w0), Acc4(x0), acc0); acc1 = fma(Acc4(w1), Acc4(x1), acc1);
  acc0 = fma(Acc4(w2), Acc4(x2), acc0); acc1 = fma(Acc4(w3), Acc4(x3), acc1);
}

template <typename Acc4 = half4, typename XPtr, typename CbPtr>
__attribute__((always_inline)) inline float trellis_chunk_576(const device uchar *chunk, uint r, uint lane,
                                                              XPtr x_chunk, CbPtr cb128k) {
  Acc4 acc0 = Acc4(0);
  Acc4 acc1 = Acc4(0);
  trellis_walk_chunk_576(chunk, r, lane, [&](ushort4 s0, ushort4 s1, uint x_base) __attribute__((always_inline)) {
    trellis_acc4<Acc4>(acc0, acc1, s0, x_chunk, cb128k, x_base);
    trellis_acc4<Acc4>(acc0, acc1, s1, x_chunk, cb128k, x_base + 4u);
  });
  float4 sum = float4(acc0) + float4(acc1);
  return sum.x + sum.y + sum.z + sum.w;
}

// 2-row trellis decode with 2 accumulators and 4 parallel codebook loads.
template <typename Acc4, typename XPtr, typename CbPtr>
__attribute__((always_inline)) inline void trellis_acc4_2r(thread Acc4 &a0, thread Acc4 &a1, ushort4 s0,
                                                           XPtr xr0, XPtr xr1, CbPtr cb128k, uint x_off) {
  half4 w0, w1, w2, w3;
  trellis_load4_signed(s0, cb128k, w0, w1, w2, w3);
  Acc4 fw0 = Acc4(w0), fw1 = Acc4(w1), fw2 = Acc4(w2), fw3 = Acc4(w3);
  a0 = fma(fw0, Acc4(xr0[x_off + 0u]), a0); a0 = fma(fw1, Acc4(xr0[x_off + 1u]), a0);
  a0 = fma(fw2, Acc4(xr0[x_off + 2u]), a0); a0 = fma(fw3, Acc4(xr0[x_off + 3u]), a0);
  a1 = fma(fw0, Acc4(xr1[x_off + 0u]), a1); a1 = fma(fw1, Acc4(xr1[x_off + 1u]), a1);
  a1 = fma(fw2, Acc4(xr1[x_off + 2u]), a1); a1 = fma(fw3, Acc4(xr1[x_off + 3u]), a1);
}

template <typename Acc4 = half4, typename XPtr, typename CbPtr>
__attribute__((always_inline)) inline float2 trellis_chunk_576_2r(const device uchar *chunk, uint rate, uint lane,
                                                                  XPtr xr0, XPtr xr1, CbPtr cb128k) {
  Acc4 a0 = Acc4(0), a1 = Acc4(0);
  trellis_walk_chunk_576(chunk, rate, lane, [&](ushort4 s0, ushort4 s1, uint x_base) __attribute__((always_inline)) {
    trellis_acc4_2r<Acc4>(a0, a1, s0, xr0, xr1, cb128k, x_base);
    trellis_acc4_2r<Acc4>(a0, a1, s1, xr0, xr1, cb128k, x_base + 4u);
  });
  float4 s0 = float4(a0), s1 = float4(a1);
  return float2(s0.x + s0.y + s0.z + s0.w, s1.x + s1.y + s1.z + s1.w);
}
