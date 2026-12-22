#pragma once

#include "metal/abi/LatentExperts.h"

#include <metal_stdlib>
using namespace metal;

inline float text_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }

inline float clamped_square(float x) {
  const float value = 16.0f * tanh(max(0.0f, x) / 16.0f);
  return value * value;
}

inline float q8_dot_block(device const uint4 *xq, uint4 w_lo, uint4 w_hi) {
  float s = 0.0f;
  {
    const uint4 xv = xq[0];
    s += dot(float4(as_type<bfloat4>(xv.xy)), float4(as_type<char4>(w_lo.x))) +
         dot(float4(as_type<bfloat4>(xv.zw)), float4(as_type<char4>(w_lo.y)));
  }
  {
    const uint4 xv = xq[1];
    s += dot(float4(as_type<bfloat4>(xv.xy)), float4(as_type<char4>(w_lo.z))) +
         dot(float4(as_type<bfloat4>(xv.zw)), float4(as_type<char4>(w_lo.w)));
  }
  {
    const uint4 xv = xq[2];
    s += dot(float4(as_type<bfloat4>(xv.xy)), float4(as_type<char4>(w_hi.x))) +
         dot(float4(as_type<bfloat4>(xv.zw)), float4(as_type<char4>(w_hi.y)));
  }
  {
    const uint4 xv = xq[3];
    s += dot(float4(as_type<bfloat4>(xv.xy)), float4(as_type<char4>(w_hi.z))) +
         dot(float4(as_type<bfloat4>(xv.zw)), float4(as_type<char4>(w_hi.w)));
  }
  return s;
}

inline bool text_token_allowed(uint col, uint allow_mask) {
  if (col >= 1000u || (allow_mask & TEXT_ALLOW_ALL)) return true;
  if (col == 2u) return (allow_mask & TEXT_ALLOW_END) != 0u;
  if (col == 35u) return (allow_mask & TEXT_ALLOW_END_THINK) != 0u;
  if (col == 9u) return (allow_mask & TEXT_ALLOW_CALL) != 0u;
  if (col == 32u) return (allow_mask & TEXT_ALLOW_ARGS) != 0u;
  return false;
}
