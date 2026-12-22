#include "metal/kernels/common/text_common.h"

// ============================================================================
// 2-bit unshrunk least-squares proxy draft head + exact Top-64 rescore
// ============================================================================

inline void text_proxy_quantize_block(thread const float (&w)[32], thread uint &out_lo, thread uint &out_hi,
                                      thread half &out_scale) {
  float max_abs = 0.0f;
  float w_norm2 = 0.0f;
  for (uint k = 0; k < 32u; ++k) {
    const float v = w[k];
    max_abs = max(max_abs, fabs(v));
    w_norm2 += v * v;
  }
  uint best_lo = 0u, best_hi = 0u;
  float best_obj = -1.0f;
  float best_nc2 = 1.0f;
  float best_dot = 0.0f;
  if (max_abs > 1e-8f && isfinite(w_norm2) && w_norm2 > 0.0f) {
    constexpr float fracs[6] = {0.48f, 0.54f, 0.60f, 0.66f, 0.72f, 0.78f};
    for (uint s = 0; s < 6u; ++s) {
      const float step = max_abs * fracs[s];
      float d = 0.0f, nc2 = 0.0f;
      uint lo = 0u, hi = 0u;
      for (uint k = 0; k < 32u; ++k) {
        const float v = w[k];
        const uint q = (v < -step) ? 0u : ((v < 0.0f) ? 1u : ((v < step) ? 2u : 3u));
        const float c = float(q) - 1.5f;
        d += v * c;
        nc2 += c * c;
        if (k < 16u) lo |= (q << (2u * k));
        else hi |= (q << (2u * (k - 16u)));
      }
      const float obj = (d > 0.0f) ? (d * d / nc2) : -1.0f;
      if (obj > best_obj) {
        best_obj = obj;
        best_nc2 = nc2;
        best_dot = d;
        best_lo = lo;
        best_hi = hi;
      }
    }
  }
  out_lo = best_lo;
  out_hi = best_hi;
  out_scale = (best_dot > 0.0f && best_nc2 > 0.0f) ? half(sqrt(w_norm2 / best_nc2)) : half(0.0f);
}

inline void text_proxy_pack_store(uint dst_row, uint src_tok, uint lo, uint hi, half sc,
                                  threadgroup uint (&tg_lo)[TEXT_PROXY_BLOCKS],
                                  threadgroup uint (&tg_hi)[TEXT_PROXY_BLOCKS],
                                  threadgroup half (&tg_sc)[TEXT_PROXY_BLOCKS],
                                  device uint4 *proxy_codes, device half2 *proxy_scales, device uint *dv2v,
                                  uint tid) {
  tg_lo[tid] = lo;
  tg_hi[tid] = hi;
  tg_sc[tid] = sc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < TEXT_PROXY_GPS) {
    const uint tile = dst_row >> 5;
    const uint lane_in_tile = dst_row & 31u;
    const ulong out_idx = (ulong(tile) * TEXT_PROXY_GPS + tid) * 32u + lane_in_tile;
    proxy_codes[out_idx] = uint4(tg_lo[2u * tid], tg_hi[2u * tid], tg_lo[2u * tid + 1u], tg_hi[2u * tid + 1u]);
    proxy_scales[out_idx] = half2(tg_sc[2u * tid], tg_sc[2u * tid + 1u]);
  }
  if (!tid) dv2v[dst_row] = src_tok;
}

kernel void text_proxy_pack_rows_q8(device const uchar *codes [[buffer(0)]],
                                    device const bfloat *scales [[buffer(1)]],
                                    device const uint2 *pairs [[buffer(2)]],
                                    device uint4 *proxy_codes [[buffer(3)]],
                                    device half2 *proxy_scales [[buffer(4)]],
                                    device uint *dv2v [[buffer(5)]],
                                    constant TextProxyPackParams &p [[buffer(6)]],
                                    uint g [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup uint tg_lo[TEXT_PROXY_BLOCKS];
  threadgroup uint tg_hi[TEXT_PROXY_BLOCKS];
  threadgroup half tg_sc[TEXT_PROXY_BLOCKS];
  if (g >= p.count) return;
  const uint dst_row = p.sequential ? (p.base_row + g) : pairs[g].x;
  const uint src_tok = p.sequential ? (p.base_row + g) : pairs[g].y;
  const float sc = float(scales[ulong(src_tok) * TEXT_PROXY_BLOCKS + tid]);
  device const char *c_ptr = reinterpret_cast<device const char *>(codes + ulong(src_tok) * WIDE_WIDTH + ulong(tid) * 32u);
  float w[32];
  for (uint k = 0; k < 32u; ++k) w[k] = float(c_ptr[k]) * sc;
  uint lo = 0u, hi = 0u;
  half qsc = half(0.0f);
  text_proxy_quantize_block(w, lo, hi, qsc);
  text_proxy_pack_store(dst_row, src_tok, lo, hi, qsc, tg_lo, tg_hi, tg_sc, proxy_codes, proxy_scales, dv2v, tid);
}

kernel void text_proxy_pack_rows_bf16(device const bfloat *weight [[buffer(0)]],
                                      device const uint2 *pairs [[buffer(1)]],
                                      device uint4 *proxy_codes [[buffer(2)]],
                                      device half2 *proxy_scales [[buffer(3)]],
                                      device uint *dv2v [[buffer(4)]],
                                      constant TextProxyPackParams &p [[buffer(5)]],
                                      uint g [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
  threadgroup uint tg_lo[TEXT_PROXY_BLOCKS];
  threadgroup uint tg_hi[TEXT_PROXY_BLOCKS];
  threadgroup half tg_sc[TEXT_PROXY_BLOCKS];
  if (g >= p.count) return;
  const uint dst_row = p.sequential ? (p.base_row + g) : pairs[g].x;
  const uint src_tok = p.sequential ? (p.base_row + g) : pairs[g].y;
  device const bfloat *w_ptr = weight + ulong(src_tok) * WIDE_WIDTH + ulong(tid) * 32u;
  float w[32];
  for (uint k = 0; k < 32u; ++k) w[k] = float(w_ptr[k]);
  uint lo = 0u, hi = 0u;
  half qsc = half(0.0f);
  text_proxy_quantize_block(w, lo, hi, qsc);
  text_proxy_pack_store(dst_row, src_tok, lo, hi, qsc, tg_lo, tg_hi, tg_sc, proxy_codes, proxy_scales, dv2v, tid);
}

kernel void text_proxy_prep_x(device const bfloat *x [[buffer(0)]],
                              device half4 *x_half [[buffer(1)]],
                              device float *x_bias [[buffer(2)]],
                              uint2 g [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint kSgs = TEXT_PROXY_BLOCKS / 32u;
  threadgroup float sg_max[kSgs];
  const uint row = g.y;
  device const uint4 *xq = reinterpret_cast<device const uint4 *>(x + ulong(row) * WIDE_WIDTH + ulong(tid) * 32u);
  float vals[32];
  float bmax = 0.0f;
  float bsum = 0.0f;
  for (uint q = 0; q < 4u; ++q) {
    const uint4 xv = xq[q];
    const float4 a = float4(as_type<bfloat4>(xv.xy));
    const float4 c = float4(as_type<bfloat4>(xv.zw));
    vals[q * 8u + 0u] = a.x; vals[q * 8u + 1u] = a.y; vals[q * 8u + 2u] = a.z; vals[q * 8u + 3u] = a.w;
    vals[q * 8u + 4u] = c.x; vals[q * 8u + 5u] = c.y; vals[q * 8u + 6u] = c.z; vals[q * 8u + 7u] = c.w;
    bmax = max(bmax, max(max(fabs(a.x), fabs(a.y)), max(fabs(a.z), fabs(a.w))));
    bmax = max(bmax, max(max(fabs(c.x), fabs(c.y)), max(fabs(c.z), fabs(c.w))));
    bsum += (a.x + a.y + a.z + a.w) + (c.x + c.y + c.z + c.w);
  }
  const float sm = simd_max(bmax);
  if (!lane) sg_max[sg] = sm;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float row_max = 0.0f;
  for (uint s = 0; s < kSgs; ++s) row_max = max(row_max, sg_max[s]);
  const float inv = (row_max > 0.0f && isfinite(row_max)) ? (1.0f / row_max) : 1.0f;
  device half4 *xh = x_half + ulong(row) * (WIDE_WIDTH / 4u) + ulong(tid) * 8u;
  for (uint q = 0; q < 8u; ++q) {
    xh[q] = half4(vals[q * 4u + 0u] * inv, vals[q * 4u + 1u] * inv, vals[q * 4u + 2u] * inv, vals[q * 4u + 3u] * inv);
  }
  x_bias[ulong(row) * TEXT_PROXY_BLOCKS + tid] = -1.5f * bsum * inv;
}

inline float text_proxy_dot16(uint word, device const half4 *xh) {
  const half4 w0 = half4(word & 3u, (word >> 2) & 3u, (word >> 4) & 3u, (word >> 6) & 3u);
  const half4 w1 = half4((word >> 8) & 3u, (word >> 10) & 3u, (word >> 12) & 3u, (word >> 14) & 3u);
  const half4 w2 = half4((word >> 16) & 3u, (word >> 18) & 3u, (word >> 20) & 3u, (word >> 22) & 3u);
  const half4 w3 = half4((word >> 24) & 3u, (word >> 26) & 3u, (word >> 28) & 3u, (word >> 30) & 3u);
  half4 s = w0 * xh[0];
  s = fma(w1, xh[1], s);
  s = fma(w2, xh[2], s);
  s = fma(w3, xh[3], s);
  return float(s.x + s.y) + float(s.z + s.w);
}

template<uint Live>
inline void text_proxy_score_rows(device const half4 *x_half, device const float *x_bias,
                                  device const uint4 *proxy_codes, device const half2 *proxy_scales,
                                  device const uint *dv2v, device const TextDraftRowParams *row_params,
                                  device float *cand_val, device uint *cand_row,
                                  constant TextProxyScoreParams &p, uint tile, uint lane, uint sg,
                                  threadgroup float (&tg_acc)[4][32]) {
  constexpr uint kRowHalf4 = WIDE_WIDTH / 4u;
  float acc[Live];
#pragma unroll
  for (uint r = 0; r < Live; ++r) acc[r] = 0.0f;
  const ulong tile_base = ulong(tile) * TEXT_PROXY_GPS * 32u + lane;
  for (uint gp = sg; gp < TEXT_PROXY_GPS; gp += 4u) {
    const ulong idx = tile_base + ulong(gp) * 32u;
    const uint4 q = proxy_codes[idx];
    const half2 sc = proxy_scales[idx];
    const float sc0 = float(sc.x), sc1 = float(sc.y);
    const uint h_off = gp * 16u;
    const uint b_off = gp * 2u;
#pragma unroll
    for (uint r = 0; r < Live; ++r) {
      device const half4 *xh = x_half + ulong(r) * kRowHalf4 + h_off;
      const float d0 = (text_proxy_dot16(q.x, xh) + text_proxy_dot16(q.y, xh + 4u)) +
                       x_bias[ulong(r) * TEXT_PROXY_BLOCKS + b_off];
      const float d1 = (text_proxy_dot16(q.z, xh + 8u) + text_proxy_dot16(q.w, xh + 12u)) +
                       x_bias[ulong(r) * TEXT_PROXY_BLOCKS + b_off + 1u];
      acc[r] = fma(sc0, d0, fma(sc1, d1, acc[r]));
    }
  }
  const uint proxy_r = tile * TEXT_PROXY_TILE_ROWS + lane;
  const uint tok = dv2v[proxy_r];
  for (uint r = 0; r < Live; ++r) {
    tg_acc[sg][lane] = acc[r];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg) {
      const float raw = (tg_acc[0][lane] + tg_acc[1][lane]) + (tg_acc[2][lane] + tg_acc[3][lane]);
      const bool ok = (tok < p.vocab_size) && text_token_allowed(tok, row_params[r].allow_mask) && isfinite(raw);
      float v = ok ? raw : -INFINITY;
      for (uint k = 0; k < 4u; ++k) {
        const float best = simd_max(v);
        const uint win = simd_min(v == best ? lane : 32u);
        if (!lane) {
          const ulong out_off = (ulong(r) * p.n_tiles + tile) * 4u + k;
          cand_val[out_off] = best;
          cand_row[out_off] = (best > -INFINITY && win < 32u) ? (tile * TEXT_PROXY_TILE_ROWS + win) : UINT_MAX;
        }
        if (lane == win) v = -INFINITY;
      }
    }
    if constexpr (Live > 1u) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

kernel void text_proxy_score(device const half4 *x_half [[buffer(0)]],
                             device const float *x_bias [[buffer(1)]],
                             device const uint4 *proxy_codes [[buffer(2)]],
                             device const half2 *proxy_scales [[buffer(3)]],
                             device const uint *dv2v [[buffer(4)]],
                             device const TextDraftRowParams *row_params [[buffer(5)]],
                             device float *cand_val [[buffer(6)]],
                             device uint *cand_row [[buffer(7)]],
                             constant TextProxyScoreParams &p [[buffer(8)]],
                             uint tile [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]]) {
  if (tile >= p.n_tiles) return;
  threadgroup float tg_acc[4][32];
  const uint live = min(8u, p.rows);
  if (live == 1u) {
    text_proxy_score_rows<1>(x_half, x_bias, proxy_codes, proxy_scales, dv2v, row_params, cand_val, cand_row, p, tile,
                             lane, sg, tg_acc);
  } else if (live == 2u) {
    text_proxy_score_rows<2>(x_half, x_bias, proxy_codes, proxy_scales, dv2v, row_params, cand_val, cand_row, p, tile,
                             lane, sg, tg_acc);
  } else if (live == 3u) {
    text_proxy_score_rows<3>(x_half, x_bias, proxy_codes, proxy_scales, dv2v, row_params, cand_val, cand_row, p, tile,
                             lane, sg, tg_acc);
  } else if (live == 4u) {
    text_proxy_score_rows<4>(x_half, x_bias, proxy_codes, proxy_scales, dv2v, row_params, cand_val, cand_row, p, tile,
                             lane, sg, tg_acc);
  } else if (live == 5u) {
    text_proxy_score_rows<5>(x_half, x_bias, proxy_codes, proxy_scales, dv2v, row_params, cand_val, cand_row, p, tile,
                             lane, sg, tg_acc);
  } else if (live == 6u) {
    text_proxy_score_rows<6>(x_half, x_bias, proxy_codes, proxy_scales, dv2v, row_params, cand_val, cand_row, p, tile,
                             lane, sg, tg_acc);
  } else if (live == 7u) {
    text_proxy_score_rows<7>(x_half, x_bias, proxy_codes, proxy_scales, dv2v, row_params, cand_val, cand_row, p, tile,
                             lane, sg, tg_acc);
  } else {
    text_proxy_score_rows<8>(x_half, x_bias, proxy_codes, proxy_scales, dv2v, row_params, cand_val, cand_row, p, tile,
                             lane, sg, tg_acc);
  }
}

inline void text_proxy_select_top64(device const float *cand_val, device const uint *cand_row,
                                    device const uint *dv2v, uint row, uint n_cands,
                                    threadgroup float (&tg_val)[256], threadgroup uint (&tg_row)[256],
                                    threadgroup uint (&tg_tok)[TEXT_PROXY_TOP_CANDS],
                                    threadgroup float (&tg_exact)[TEXT_PROXY_TOP_CANDS],
                                    uint tid, uint lane, uint sg) {
  device const float *cv = cand_val + ulong(row) * n_cands;
  device const uint *cr = cand_row + ulong(row) * n_cands;
  float lv[9];
  uint lr[9];
  for (uint k = 0; k < 9u; ++k) {
    const uint idx = k * 512u + tid;
    if (idx < n_cands) {
      const float v = cv[idx];
      lv[k] = isfinite(v) ? v : -INFINITY;
      lr[k] = isfinite(v) ? cr[idx] : UINT_MAX;
    } else {
      lv[k] = -INFINITY;
      lr[k] = UINT_MAX;
    }
  }
  for (uint m = 0; m < 16u; ++m) {
    float t_best = -INFINITY;
    uint t_row = UINT_MAX;
    uint t_pos = 0u;
    for (uint k = 0; k < 9u; ++k) {
      if (lv[k] > t_best || (lv[k] == t_best && lr[k] < t_row)) {
        t_best = lv[k];
        t_row = lr[k];
        t_pos = k;
      }
    }
    const float s_max = simd_max(t_best);
    const uint win_lane = simd_min(t_best == s_max ? lane : 32u);
    const uint win_row = simd_broadcast(t_row, win_lane);
    if (!lane) {
      tg_val[sg * 16u + m] = s_max;
      tg_row[sg * 16u + m] = win_row;
    }
    if (lane == win_lane && s_max > -INFINITY) lv[t_pos] = -INFINITY;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint size = 2u; size <= 256u; size <<= 1) {
    for (uint stride = size >> 1; stride > 0u; stride >>= 1) {
      if (tid < 256u) {
        const uint partner = tid ^ stride;
        if (partner > tid) {
          const bool descending = ((tid & size) == 0u);
          const float va = tg_val[tid], vb = tg_val[partner];
          const uint ra = tg_row[tid], rb = tg_row[partner];
          const bool a_better = (va > vb) || (va == vb && ra < rb);
          const bool swap = descending ? !a_better : a_better;
          if (swap) {
            tg_val[tid] = vb; tg_val[partner] = va;
            tg_row[tid] = rb; tg_row[partner] = ra;
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  if (tid < TEXT_PROXY_TOP_CANDS) {
    const uint pr = tg_row[tid];
    const uint max_proxy_rows = n_cands * 8u;
    tg_tok[tid] = (pr < max_proxy_rows && tg_val[tid] > -INFINITY) ? dv2v[pr] : UINT_MAX;
    tg_exact[tid] = -INFINITY;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline void text_proxy_finalize(uint row, uint vocab_size, device const TextDraftRowParams *row_params,
                                threadgroup const uint (&tg_tok)[TEXT_PROXY_TOP_CANDS],
                                threadgroup const float (&tg_exact)[TEXT_PROXY_TOP_CANDS],
                                device uint *ids_out, device TextProxySampleDist *sample_dist) {
  const TextDraftRowParams rp = row_params[row];
  if (rp.inv_temperature > 0.0f) {
    uint valid_tok[TEXT_PROXY_TOP_CANDS];
    float valid_val[TEXT_PROXY_TOP_CANDS];
    uint n_valid = 0u;
    float max_v = -INFINITY;
    for (uint k = 0; k < TEXT_PROXY_TOP_CANDS; ++k) {
      const uint tok = tg_tok[k];
      const float v = tg_exact[k];
      if (tok < vocab_size && text_token_allowed(tok, rp.allow_mask) && isfinite(v)) {
        valid_tok[n_valid] = tok;
        valid_val[n_valid] = v;
        if (v > max_v) max_v = v;
        ++n_valid;
      }
    }
    if (n_valid == 0u) {
      ids_out[row] = 1000u;
      sample_dist[row].token = 1000u;
      sample_dist[row].count = 0u;
      return;
    }
    float w[TEXT_PROXY_TOP_CANDS];
    float total = 0.0f;
    for (uint i = 0; i < n_valid; ++i) {
      w[i] = exp((valid_val[i] - max_v) * rp.inv_temperature);
      total += w[i];
    }
    const float inv_tot = total > 0.0f ? (1.0f / total) : (1.0f / float(n_valid));
    ulong z = ulong(rp.seed_lo) | (ulong(rp.seed_hi) << 32);
    z += 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z ^= (z >> 31);
    const float u = (float(uint(z >> 40)) + 0.5f) * (1.0f / 16777216.0f);
    float cdf = 0.0f;
    uint chosen = valid_tok[n_valid - 1u];
    bool picked = false;
    for (uint i = 0; i < n_valid; ++i) {
      const float pr = w[i] * inv_tot;
      sample_dist[row].ids[i] = valid_tok[i];
      sample_dist[row].probs[i] = pr;
      cdf += pr;
      if (!picked && u <= cdf) {
        chosen = valid_tok[i];
        picked = true;
      }
    }
    ids_out[row] = chosen;
    sample_dist[row].token = chosen;
    sample_dist[row].count = n_valid;
  } else {
    float best_v = -INFINITY;
    uint best_tok = UINT_MAX;
    for (uint k = 0; k < TEXT_PROXY_TOP_CANDS; ++k) {
      const uint tok = tg_tok[k];
      const float v = tg_exact[k];
      if (tok < vocab_size && text_token_allowed(tok, rp.allow_mask) && isfinite(v)) {
        if (v > best_v || (v == best_v && tok < best_tok)) {
          best_v = v;
          best_tok = tok;
        }
      }
    }
    ids_out[row] = (best_tok != UINT_MAX) ? best_tok : 1000u;
  }
}

kernel void text_proxy_rescore_q8(device const bfloat *x [[buffer(0)]],
                                  device const uchar *codes [[buffer(1)]],
                                  device const bfloat *scales [[buffer(2)]],
                                  device const uint *dv2v [[buffer(3)]],
                                  device const float *cand_val [[buffer(4)]],
                                  device const uint *cand_row [[buffer(5)]],
                                  device const TextDraftRowParams *row_params [[buffer(6)]],
                                  device uint *ids_out [[buffer(7)]],
                                  device TextProxySampleDist *sample_dist [[buffer(8)]],
                                  constant TextProxyRescoreParams &p [[buffer(9)]],
                                  uint2 g [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]]) {
  alignas(16) threadgroup bfloat x_tg[WIDE_WIDTH];
  threadgroup float tg_val[256];
  threadgroup uint tg_row[256];
  threadgroup uint tg_tok[TEXT_PROXY_TOP_CANDS];
  threadgroup float tg_exact[TEXT_PROXY_TOP_CANDS];
  const uint row = g.y;
  if (row >= p.rows) return;
  for (uint i = tid; i < WIDE_WIDTH; i += 512u) x_tg[i] = x[ulong(row) * WIDE_WIDTH + i];
  text_proxy_select_top64(cand_val, cand_row, dv2v, row, p.n_cands, tg_val, tg_row, tg_tok, tg_exact, tid, lane, sg);
  threadgroup const uint4 *x_quads = reinterpret_cast<threadgroup const uint4 *>(x_tg);
  constexpr uint blocks = WIDE_WIDTH / 32u;
  for (uint pass = 0; pass < TEXT_PROXY_TOP_CANDS / 16u; ++pass) {
    const uint cand = pass * 16u + sg;
    const uint tok = tg_tok[cand];
    if (tok >= p.vocab_size) continue;
    device const uint4 *w = reinterpret_cast<device const uint4 *>(codes + ulong(tok) * WIDE_WIDTH);
    device const bfloat *s = scales + ulong(tok) * blocks;
    float acc = 0.0f;
    for (uint j = lane; j < blocks; j += 32u) {
      const uint4 w_lo = w[j * 2u + 0u], w_hi = w[j * 2u + 1u];
      const float sc = float(s[j]);
      const uint q0 = j * 4u;
      float d = 0.0f;
      { const uint4 xv = x_quads[q0 + 0u]; d += dot(float4(as_type<bfloat4>(xv.xy)), float4(as_type<char4>(w_lo.x))) +
                                                dot(float4(as_type<bfloat4>(xv.zw)), float4(as_type<char4>(w_lo.y))); }
      { const uint4 xv = x_quads[q0 + 1u]; d += dot(float4(as_type<bfloat4>(xv.xy)), float4(as_type<char4>(w_lo.z))) +
                                                dot(float4(as_type<bfloat4>(xv.zw)), float4(as_type<char4>(w_lo.w))); }
      { const uint4 xv = x_quads[q0 + 2u]; d += dot(float4(as_type<bfloat4>(xv.xy)), float4(as_type<char4>(w_hi.x))) +
                                                dot(float4(as_type<bfloat4>(xv.zw)), float4(as_type<char4>(w_hi.y))); }
      { const uint4 xv = x_quads[q0 + 3u]; d += dot(float4(as_type<bfloat4>(xv.xy)), float4(as_type<char4>(w_hi.z))) +
                                                dot(float4(as_type<bfloat4>(xv.zw)), float4(as_type<char4>(w_hi.w))); }
      acc += d * sc;
    }
    const float exact = simd_sum(acc);
    if (!lane) tg_exact[cand] = exact;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!tid) text_proxy_finalize(row, p.vocab_size, row_params, tg_tok, tg_exact, ids_out, sample_dist);
}

kernel void text_proxy_rescore_bf16(device const bfloat *x [[buffer(0)]],
                                    device const bfloat *weight [[buffer(1)]],
                                    device const uint *dv2v [[buffer(2)]],
                                    device const float *cand_val [[buffer(3)]],
                                    device const uint *cand_row [[buffer(4)]],
                                    device const TextDraftRowParams *row_params [[buffer(5)]],
                                    device uint *ids_out [[buffer(6)]],
                                    device TextProxySampleDist *sample_dist [[buffer(7)]],
                                    constant TextProxyRescoreParams &p [[buffer(8)]],
                                    uint2 g [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]]) {
  alignas(16) threadgroup bfloat x_tg[WIDE_WIDTH];
  threadgroup float tg_val[256];
  threadgroup uint tg_row[256];
  threadgroup uint tg_tok[TEXT_PROXY_TOP_CANDS];
  threadgroup float tg_exact[TEXT_PROXY_TOP_CANDS];
  const uint row = g.y;
  if (row >= p.rows) return;
  for (uint i = tid; i < WIDE_WIDTH; i += 512u) x_tg[i] = x[ulong(row) * WIDE_WIDTH + i];
  text_proxy_select_top64(cand_val, cand_row, dv2v, row, p.n_cands, tg_val, tg_row, tg_tok, tg_exact, tid, lane, sg);
  threadgroup const uint4 *x_quads = reinterpret_cast<threadgroup const uint4 *>(x_tg);
  constexpr uint chunks = WIDE_WIDTH / 8u;
  for (uint pass = 0; pass < TEXT_PROXY_TOP_CANDS / 16u; ++pass) {
    const uint cand = pass * 16u + sg;
    const uint tok = tg_tok[cand];
    if (tok >= p.vocab_size) continue;
    device const uint4 *w = reinterpret_cast<device const uint4 *>(weight + ulong(tok) * WIDE_WIDTH);
    float acc = 0.0f;
    for (uint j = lane; j < chunks; j += 32u) {
      const uint4 wv = w[j];
      const uint4 xv = x_quads[j];
      acc += dot(float4(as_type<bfloat4>(xv.xy)), float4(as_type<bfloat4>(wv.xy))) +
             dot(float4(as_type<bfloat4>(xv.zw)), float4(as_type<bfloat4>(wv.zw)));
    }
    const float exact = simd_sum(acc);
    if (!lane) tg_exact[cand] = exact;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!tid) text_proxy_finalize(row, p.vocab_size, row_params, tg_tok, tg_exact, ids_out, sample_dist);
}
