#include "metal/kernels/common/text_common.h"

// Up to eight rows share each BF16 weight load, fused with per-threadgroup argmax
// so greedy verification emits token IDs instead of materializing full logits.
kernel void text_project_argmax(device const bfloat *x [[buffer(0)]], device const bfloat *weight [[buffer(1)]],
                                device float *best_values [[buffer(2)]], device uint *best_indices [[buffer(3)]],
                                constant TextArgmaxParams &p [[buffer(4)]],
                                uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float sg_val[8][8];
  threadgroup uint sg_idx[8][8];
  const uint chunks = p.inputs / 8;
  const uint live = min(8u, p.rows);
  const uint groups = (p.outputs + 63u) / 64u;
  device const uint4 *x_base = reinterpret_cast<device const uint4 *>(x);
  if (!lane) {
    for (uint r = 0; r < live; ++r) {
      sg_val[r][sg] = -INFINITY;
      sg_idx[r][sg] = UINT_MAX;
    }
  }
  uint any_allow = p.allow_mask;
  if (!any_allow) {
    for (uint r = 0; r < live; ++r) any_allow |= p.row_masks[r];
  }
  auto update_row = [&](uint r, float val, uint column) {
    if (!lane) {
      const uint mask = p.allow_mask ? p.allow_mask : p.row_masks[r];
      if (!text_token_allowed(column, mask)) return;
      const float cur = sg_val[r][sg];
      if (!isfinite(val)) {
        sg_val[r][sg] = INFINITY;
        sg_idx[r][sg] = UINT_MAX;
      } else if (cur != INFINITY && (val > cur || (val == cur && column < sg_idx[r][sg]))) {
        sg_val[r][sg] = val;
        sg_idx[r][sg] = column;
      }
    }
  };
  for (uint k = 0; k < 8; ++k) {
    const uint column = group * 64 + k * 8 + sg;
    if (column >= p.outputs) break;
    if (!text_token_allowed(column, any_allow)) continue;
    device const uint4 *w = reinterpret_cast<device const uint4 *>(weight + ulong(column) * p.inputs);
    if (live <= 4u) {
      float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
      for (uint j = lane; j < chunks; j += 32) {
        const uint4 wv = w[j];
        const float4 wa = float4(as_type<bfloat4>(wv.xy));
        const float4 wb = float4(as_type<bfloat4>(wv.zw));
        { const uint4 xv = x_base[j]; a0 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
        if (live > 1u) { const uint4 xv = x_base[chunks + j]; a1 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
        if (live > 2u) { const uint4 xv = x_base[2u * chunks + j]; a2 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
        if (live > 3u) { const uint4 xv = x_base[3u * chunks + j]; a3 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
      }
      update_row(0, simd_sum(a0), column);
      if (live > 1u) update_row(1, simd_sum(a1), column);
      if (live > 2u) update_row(2, simd_sum(a2), column);
      if (live > 3u) update_row(3, simd_sum(a3), column);
    } else {
      float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
      for (uint j = lane; j < chunks; j += 32) {
        const uint4 wv = w[j];
        const float4 wa = float4(as_type<bfloat4>(wv.xy));
        const float4 wb = float4(as_type<bfloat4>(wv.zw));
        { const uint4 xv = x_base[j]; a0 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
        { const uint4 xv = x_base[chunks + j]; a1 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
        { const uint4 xv = x_base[2u * chunks + j]; a2 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
        { const uint4 xv = x_base[3u * chunks + j]; a3 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
        { const uint4 xv = x_base[4u * chunks + j]; a4 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
        if (live > 5u) { const uint4 xv = x_base[5u * chunks + j]; a5 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
        if (live > 6u) { const uint4 xv = x_base[6u * chunks + j]; a6 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
        if (live > 7u) { const uint4 xv = x_base[7u * chunks + j]; a7 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
      }
      update_row(0, simd_sum(a0), column);
      update_row(1, simd_sum(a1), column);
      update_row(2, simd_sum(a2), column);
      update_row(3, simd_sum(a3), column);
      update_row(4, simd_sum(a4), column);
      if (live > 5u) update_row(5, simd_sum(a5), column);
      if (live > 6u) update_row(6, simd_sum(a6), column);
      if (live > 7u) update_row(7, simd_sum(a7), column);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!sg && lane < live) {
    float v = sg_val[lane][0];
    uint idx = sg_idx[lane][0];
    for (uint s = 1; s < 8; ++s) {
      const float sv = sg_val[lane][s];
      const uint si = sg_idx[lane][s];
      if (sv == INFINITY) {
        v = INFINITY;
        idx = UINT_MAX;
      } else if (v != INFINITY && (sv > v || (sv == v && si < idx))) {
        v = sv;
        idx = si;
      }
    }
    best_values[lane * groups + group] = v;
    best_indices[lane * groups + group] = idx;
  }
}

template<uint Rows>
inline void text_project_q8_argmax_rows(device const uint4 *x_base, device const uchar *codes,
                                        device const bfloat *scales, uint inputs, uint outputs, uint blocks,
                                        uint row_quads, uint group, uint lane, uint sg, uint any_allow,
                                        constant TextArgmaxParams &p, threadgroup float (&sg_val)[8][8],
                                        threadgroup uint (&sg_idx)[8][8]) {
  auto update_row = [&](uint r, float val, uint column) {
    if (!lane) {
      const uint mask = p.allow_mask ? p.allow_mask : p.row_masks[r];
      if (!text_token_allowed(column, mask)) return;
      const float cur = sg_val[r][sg];
      if (!isfinite(val)) {
        sg_val[r][sg] = INFINITY;
        sg_idx[r][sg] = UINT_MAX;
      } else if (cur != INFINITY && (val > cur || (val == cur && column < sg_idx[r][sg]))) {
        sg_val[r][sg] = val;
        sg_idx[r][sg] = column;
      }
    }
  };
  for (uint k = 0; k < 8u; ++k) {
    const uint column = group * 64u + k * 8u + sg;
    if (column >= outputs) break;
    if (!text_token_allowed(column, any_allow)) continue;
    device const uint4 *w = reinterpret_cast<device const uint4 *>(codes + ulong(column) * inputs);
    device const bfloat *s = scales + ulong(column) * blocks;
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    for (uint j = lane; j < blocks; j += 32u) {
      const uint4 w_lo = w[j * 2u + 0u], w_hi = w[j * 2u + 1u];
      const float sc = float(s[j]);
      float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
      const uint q0 = j * 4u;
      auto quad = [&](uint q, uint wx, uint wy) {
        const float4 wa = float4(as_type<char4>(wx)), wb = float4(as_type<char4>(wy));
        {
          const uint4 xv = x_base[q0 + q];
          d0 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb);
        }
        if constexpr (Rows > 1u) {
          const uint4 xv = x_base[row_quads + q0 + q];
          d1 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb);
        }
        if constexpr (Rows > 2u) {
          const uint4 xv = x_base[2u * row_quads + q0 + q];
          d2 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb);
        }
        if constexpr (Rows > 3u) {
          const uint4 xv = x_base[3u * row_quads + q0 + q];
          d3 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb);
        }
      };
      quad(0u, w_lo.x, w_lo.y);
      quad(1u, w_lo.z, w_lo.w);
      quad(2u, w_hi.x, w_hi.y);
      quad(3u, w_hi.z, w_hi.w);
      a0 += d0 * sc;
      if constexpr (Rows > 1u) a1 += d1 * sc;
      if constexpr (Rows > 2u) a2 += d2 * sc;
      if constexpr (Rows > 3u) a3 += d3 * sc;
    }
    update_row(0, simd_sum(a0), column);
    if constexpr (Rows > 1u) update_row(1, simd_sum(a1), column);
    if constexpr (Rows > 2u) update_row(2, simd_sum(a2), column);
    if constexpr (Rows > 3u) update_row(3, simd_sum(a3), column);
  }
}

kernel void text_project_q8_argmax(device const bfloat *x [[buffer(0)]], device const uchar *codes [[buffer(1)]],
                                   device const bfloat *scales [[buffer(2)]], device float *best_values [[buffer(3)]],
                                   device uint *best_indices [[buffer(4)]], constant TextArgmaxParams &p [[buffer(5)]],
                                   uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float sg_val[8][8];
  threadgroup uint sg_idx[8][8];
  const uint blocks = p.inputs / 32u;
  const uint row_quads = blocks * 4u;
  const uint live = min(8u, p.rows);
  const uint groups = (p.outputs + 63u) / 64u;
  device const uint4 *x_base = reinterpret_cast<device const uint4 *>(x);
  if (!lane) {
    for (uint r = 0; r < live; ++r) {
      sg_val[r][sg] = -INFINITY;
      sg_idx[r][sg] = UINT_MAX;
    }
  }
  uint any_allow = p.allow_mask;
  if (!any_allow) {
    for (uint r = 0; r < live; ++r) any_allow |= p.row_masks[r];
  }
  if (live == 1u) {
    text_project_q8_argmax_rows<1>(x_base, codes, scales, p.inputs, p.outputs, blocks, row_quads, group, lane, sg,
                                   any_allow, p, sg_val, sg_idx);
  } else if (live == 2u) {
    text_project_q8_argmax_rows<2>(x_base, codes, scales, p.inputs, p.outputs, blocks, row_quads, group, lane, sg,
                                   any_allow, p, sg_val, sg_idx);
  } else if (live == 3u) {
    text_project_q8_argmax_rows<3>(x_base, codes, scales, p.inputs, p.outputs, blocks, row_quads, group, lane, sg,
                                   any_allow, p, sg_val, sg_idx);
  } else if (live == 4u) {
    text_project_q8_argmax_rows<4>(x_base, codes, scales, p.inputs, p.outputs, blocks, row_quads, group, lane, sg,
                                   any_allow, p, sg_val, sg_idx);
  } else {
    auto update_row = [&](uint r, float val, uint column) {
      if (!lane) {
        const uint mask = p.allow_mask ? p.allow_mask : p.row_masks[r];
        if (!text_token_allowed(column, mask)) return;
        const float cur = sg_val[r][sg];
        if (!isfinite(val)) {
          sg_val[r][sg] = INFINITY;
          sg_idx[r][sg] = UINT_MAX;
        } else if (cur != INFINITY && (val > cur || (val == cur && column < sg_idx[r][sg]))) {
          sg_val[r][sg] = val;
          sg_idx[r][sg] = column;
        }
      }
    };
    for (uint k = 0; k < 8; ++k) {
      const uint column = group * 64u + k * 8u + sg;
      if (column >= p.outputs) break;
      if (!text_token_allowed(column, any_allow)) continue;
      device const uint4 *w = reinterpret_cast<device const uint4 *>(codes + ulong(column) * p.inputs);
      device const bfloat *s = scales + ulong(column) * blocks;
      float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
      for (uint j = lane; j < blocks; j += 32u) {
        const uint4 w_lo = w[j * 2u + 0u], w_hi = w[j * 2u + 1u];
        const float sc = float(s[j]);
        const uint q0 = j * 4u;
        a0 += q8_dot_block(x_base + q0, w_lo, w_hi) * sc;
        a1 += q8_dot_block(x_base + row_quads + q0, w_lo, w_hi) * sc;
        a2 += q8_dot_block(x_base + 2u * row_quads + q0, w_lo, w_hi) * sc;
        a3 += q8_dot_block(x_base + 3u * row_quads + q0, w_lo, w_hi) * sc;
        a4 += q8_dot_block(x_base + 4u * row_quads + q0, w_lo, w_hi) * sc;
        if (live > 5u) a5 += q8_dot_block(x_base + 5u * row_quads + q0, w_lo, w_hi) * sc;
        if (live > 6u) a6 += q8_dot_block(x_base + 6u * row_quads + q0, w_lo, w_hi) * sc;
        if (live > 7u) a7 += q8_dot_block(x_base + 7u * row_quads + q0, w_lo, w_hi) * sc;
      }
      update_row(0, simd_sum(a0), column);
      update_row(1, simd_sum(a1), column);
      update_row(2, simd_sum(a2), column);
      update_row(3, simd_sum(a3), column);
      update_row(4, simd_sum(a4), column);
      if (live > 5u) update_row(5, simd_sum(a5), column);
      if (live > 6u) update_row(6, simd_sum(a6), column);
      if (live > 7u) update_row(7, simd_sum(a7), column);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!sg && lane < live) {
    float v = sg_val[lane][0];
    uint idx = sg_idx[lane][0];
    for (uint s = 1; s < 8; ++s) {
      const float sv = sg_val[lane][s];
      const uint si = sg_idx[lane][s];
      if (sv == INFINITY) {
        v = INFINITY;
        idx = UINT_MAX;
      } else if (v != INFINITY && (sv > v || (sv == v && si < idx))) {
        v = sv;
        idx = si;
      }
    }
    best_values[lane * groups + group] = v;
    best_indices[lane * groups + group] = idx;
  }
}

// GPU candidate filtering & exact partition-function reduction for sampled
// (temperature > 0) target and draft logits: eliminates 262K-element CPU scans.
kernel void text_logits_row_max(device const float *logits [[buffer(0)]],
                                device const TextLogitsFilterRow *rows [[buffer(1)]],
                                device float *group_max [[buffer(2)]],
                                constant TextLogitsFilterParams &p [[buffer(3)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float sg_val[8];
  const uint row = group.y;
  const uint g = group.x;
  const uint mask = rows[row].allow_mask;
  device const float *row_logits = logits + ulong(row) * p.outputs;
  float best = -INFINITY;
  const uint stride = p.groups * 256u;
  for (uint col = g * 256u + tid; col < p.outputs; col += stride) {
    if (!text_token_allowed(col, mask)) continue;
    const float v = row_logits[col];
    if (!isfinite(v)) best = INFINITY;
    else if (best != INFINITY && v > best) best = v;
  }
  const float gb = simd_max(best);
  if (!lane) sg_val[sg] = gb;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!tid) {
    float v = sg_val[0];
    for (uint s = 1; s < 8u; ++s) {
      if (sg_val[s] == INFINITY) v = INFINITY;
      else if (v != INFINITY && sg_val[s] > v) v = sg_val[s];
    }
    group_max[ulong(row) * p.groups + g] = v;
  }
}

kernel void text_logits_max_reduce(device const float *group_max [[buffer(0)]],
                                   device TextLogitsSummary *summaries [[buffer(1)]],
                                   constant TextLogitsFilterParams &p [[buffer(2)]],
                                   uint2 group [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float sg_val[8];
  const uint row = group.y;
  device const float *gm = group_max + ulong(row) * p.groups;
  float best = -INFINITY;
  for (uint i = tid; i < p.groups; i += 256u) {
    const float v = gm[i];
    if (v == INFINITY) best = INFINITY;
    else if (best != INFINITY && v > best) best = v;
  }
  const float gb = simd_max(best);
  if (!lane) sg_val[sg] = gb;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!tid) {
    float v = sg_val[0];
    for (uint s = 1; s < 8u; ++s) {
      if (sg_val[s] == INFINITY) v = INFINITY;
      else if (v != INFINITY && sg_val[s] > v) v = sg_val[s];
    }
    summaries[row].max_val = v;
    summaries[row].nonfinite = (v == INFINITY) ? 1u : 0u;
    summaries[row].count = 0u;
    summaries[row].overflow = 0u;
  }
}

kernel void text_logits_row_filter(device const float *logits [[buffer(0)]],
                                   device const TextLogitsFilterRow *rows [[buffer(1)]],
                                   device TextLogitsSummary *summaries [[buffer(2)]],
                                   device float *tg_sums [[buffer(3)]],
                                   device TextCandidate *candidates [[buffer(4)]],
                                   constant TextLogitsFilterParams &p [[buffer(5)]],
                                   uint2 group [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float sg_sum[8];
  const uint row = group.y;
  const uint g = group.x;
  const float max_val = summaries[row].max_val;
  if (summaries[row].nonfinite || !isfinite(max_val)) {
    if (!tid) tg_sums[ulong(row) * p.groups + g] = 0.0f;
    return;
  }
  const TextLogitsFilterRow fr = rows[row];
  const float cutoff = max_val + fr.cutoff_offset;
  device const float *row_logits = logits + ulong(row) * p.outputs;
  device atomic_uint *count_ptr = reinterpret_cast<device atomic_uint *>(&summaries[row].count);
  device atomic_uint *over_ptr = reinterpret_cast<device atomic_uint *>(&summaries[row].overflow);
  device TextCandidate *row_cands = candidates + ulong(row) * p.max_candidates;
  const uint stride = p.groups * 256u;
  const uint full_iters = (p.outputs + stride - 1u) / stride;
  float local_sum = 0.0f;
  for (uint it = 0; it < full_iters; ++it) {
    const uint col = it * stride + g * 256u + tid;
    const bool valid = (col < p.outputs) && text_token_allowed(col, fr.allow_mask);
    const float v = valid ? row_logits[col] : -INFINITY;
    const bool keep = valid && (v >= cutoff);
    if (keep && fr.inv_temperature > 0.0f) local_sum += exp((v - max_val) * fr.inv_temperature);
    if (fr.collect_candidates) {
      const uint mask = uint(static_cast<simd_vote::vote_t>(simd_ballot(keep)));
      if (mask) {
        uint base = 0u;
        if (!lane) base = atomic_fetch_add_explicit(count_ptr, popcount(mask), memory_order_relaxed);
        base = simd_broadcast_first(base);
        if (keep) {
          const uint pos = base + popcount(mask & ((1u << lane) - 1u));
          if (pos < p.max_candidates) row_cands[pos] = TextCandidate{col, v};
          else atomic_store_explicit(over_ptr, 1u, memory_order_relaxed);
        }
      }
    }
  }
  const float ssum = simd_sum(local_sum);
  if (!lane) sg_sum[sg] = ssum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!tid) {
    float total = 0.0f;
    for (uint s = 0; s < 8u; ++s) total += sg_sum[s];
    tg_sums[ulong(row) * p.groups + g] = total;
  }
}

// Per-row masked argmax over materialized FP32 logits (for >8 verify rows or mixed masks).
kernel void text_logits_row_argmax(device const float *logits [[buffer(0)]], device const uint *row_masks [[buffer(1)]],
                                   device float *best_values [[buffer(2)]], device uint *best_indices [[buffer(3)]],
                                   constant TextLogitsArgmaxParams &p [[buffer(4)]],
                                   uint2 group [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float sg_val[8];
  threadgroup uint sg_idx[8];
  const uint row = group.y;
  const uint g = group.x;
  const uint mask = row_masks[row];
  device const float *row_logits = logits + ulong(row) * p.outputs;
  float best = -INFINITY;
  uint best_idx = UINT_MAX;
  const uint stride = p.groups * 256u;
  for (uint col = g * 256u + tid; col < p.outputs; col += stride) {
    if (!text_token_allowed(col, mask)) continue;
    const float v = row_logits[col];
    if (!isfinite(v)) {
      best = INFINITY;
      best_idx = UINT_MAX;
    } else if (best != INFINITY && (v > best || (v == best && col < best_idx))) {
      best = v;
      best_idx = col;
    }
  }
  const float group_best = simd_max(best);
  const uint group_idx = group_best == INFINITY ? UINT_MAX : simd_min(best == group_best ? best_idx : UINT_MAX);
  if (!lane) {
    sg_val[sg] = group_best;
    sg_idx[sg] = group_idx;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!tid) {
    float v = sg_val[0];
    uint idx = sg_idx[0];
    for (uint s = 1; s < 8u; ++s) {
      if (sg_val[s] == INFINITY) {
        v = INFINITY;
        idx = UINT_MAX;
      } else if (v != INFINITY && (sg_val[s] > v || (sg_val[s] == v && sg_idx[s] < idx))) {
        v = sg_val[s];
        idx = sg_idx[s];
      }
    }
    best_values[ulong(row) * p.groups + g] = v;
    best_indices[ulong(row) * p.groups + g] = idx;
  }
}

kernel void prediction_argmax_pairs(device const float *values [[buffer(0)]], device const uint *indices [[buffer(1)]],
                                    device uint *out [[buffer(2)]], constant TextArgmaxReduceParams &p [[buffer(3)]],
                                    uint2 group [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float sg_val[8];
  threadgroup uint sg_idx[8];
  const uint row = group.y;
  device const float *row_vals = values + ulong(row) * p.groups;
  device const uint *row_idxs = indices + ulong(row) * p.groups;
  float best = -INFINITY;
  uint best_idx = UINT_MAX;
  for (uint i = tid; i < p.groups; i += 256) {
    const float v = row_vals[i];
    const uint idx = row_idxs[i];
    if (v == INFINITY) {
      best = INFINITY;
      best_idx = UINT_MAX;
    } else if (best != INFINITY && (v > best || (v == best && idx < best_idx))) {
      best = v;
      best_idx = idx;
    }
  }
  const float group_best = simd_max(best);
  const uint group_idx = group_best == INFINITY ? UINT_MAX : simd_min(best == group_best ? best_idx : UINT_MAX);
  if (!lane) {
    sg_val[sg] = group_best;
    sg_idx[sg] = group_idx;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!tid) {
    float v = sg_val[0];
    uint idx = sg_idx[0];
    for (uint s = 1; s < 8; ++s) {
      if (sg_val[s] == INFINITY) {
        v = INFINITY;
        idx = UINT_MAX;
      } else if (v != INFINITY && (sg_val[s] > v || (sg_val[s] == v && sg_idx[s] < idx))) {
        v = sg_val[s];
        idx = sg_idx[s];
      }
    }
    out[row] = idx;
  }
}

