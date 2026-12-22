#pragma once

#include "metal/MetalBackend.hpp"
#include "model/GgufFile.hpp"
#include "model/GgufImage.hpp"
#include "model/LatentExpertStore.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/WeightImages.hpp"
#include "ops/HybridText.hpp"
#include "ops/Pixtral.hpp"
#include "ops/SparseSelect.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <optional>
#include <string_view>
#include <thread>
#include <variant>
#include <vector>

namespace splash::model {

constexpr std::string_view kNemoLayers = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

struct GgufBlockSpec final {
  bool sparse;
  bool dense;
  bool moe;
};

constexpr std::array<GgufBlockSpec, 40> kNemoGgufBlocks{{
    {false, true, false},  {false, true, false},  {false, false, false}, {true, false, true},
    {false, false, true},  {false, false, true},  {false, false, false}, {true, false, true},
    {false, false, true},  {false, false, true},  {false, false, true},  {false, false, false},
    {true, false, true},   {false, false, true},  {false, false, true},  {false, false, true},
    {false, false, false}, {true, false, true},   {false, false, true},  {false, false, true},
    {false, false, true},  {false, false, false}, {true, false, true},   {false, false, true},
    {false, false, true},  {false, false, true},  {false, false, false}, {true, false, true},
    {false, false, true},  {false, false, true},  {false, false, true},  {false, false, false},
    {true, false, true},   {false, false, true},  {false, false, true},  {false, false, false},
    {true, false, true},   {false, false, true},  {false, true, false},  {false, true, false},
}};

struct NemoDelta final {
  ops::TextMatrix input, output;
  ops::DeltaProductWeights weights;
};

struct NemoMixer final {
  ops::WideReader reader;
  ops::WideWriter writer;
  std::variant<NemoDelta, ops::SparseWeights> attention;
};

struct NemoShortcut final {
  ops::WideReader reader;
  ops::LatentWeights weights;
};

struct NemoFeedForward final {
  ops::WideReader reader;
  ops::WideWriter writer;
  ops::TextMatrix up, down;
  std::optional<NemoShortcut> shortcut;
};

struct NemoLayer final {
  std::optional<NemoMixer> mixer;
  std::optional<NemoFeedForward> ffn;
};

struct NemoWeights final {
  ops::TextMatrix embedding;
  std::vector<NemoLayer> layers;
  ops::WideReader readout;
  ops::TextMatrix output;
  ops::PredictionWeights predictor;
};

inline uint16_t floatToBf16(float f) noexcept {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}

inline float bf16ToFloat(uint16_t b) noexcept {
  const uint32_t u = uint32_t{b} << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

inline void quantizeBf16RowToSplitQ8(const uint16_t *src, int8_t *dstCode, uint16_t *dstScale, uint32_t in) noexcept {
  const uint32_t blocks = in / 32u;
  for (uint32_t b = 0; b < blocks; ++b) {
    float vals[32];
    float maxAbs = 0.0f;
    for (uint32_t k = 0; k < 32u; ++k) {
      const float f = bf16ToFloat(src[b * 32u + k]);
      vals[k] = f;
      const float a = std::fabs(f);
      if (a > maxAbs) maxAbs = a;
    }
    const uint16_t bfScale = floatToBf16(maxAbs / 127.0f);
    dstScale[b] = bfScale;
    const float roundedScale = bf16ToFloat(bfScale);
    const float inv = roundedScale > 0.0f ? 1.0f / roundedScale : 0.0f;
    int8_t *outBlk = dstCode + b * 32u;
    for (uint32_t k = 0; k < 32u; ++k)
      outBlk[k] = static_cast<int8_t>(std::clamp<int>(static_cast<int>(std::lround(vals[k] * inv)), -127, 127));
  }
}

template <typename Fn>
inline void parallelRows(uint64_t count, uint64_t minParallel, Fn &&fn) {
  const uint32_t workers =
      count >= minParallel ? std::min<uint32_t>(8u, std::max<uint32_t>(1u, std::thread::hardware_concurrency())) : 1u;
  const uint32_t wCount = static_cast<uint32_t>(std::min<uint64_t>(workers, count));
  if (wCount <= 1u) {
    fn(0u, count);
    return;
  }
  std::vector<std::thread> threads;
  threads.reserve(wCount);
  const uint64_t chunk = (count + wCount - 1u) / wCount;
  for (uint32_t w = 0; w < wCount; ++w) {
    const uint64_t b = uint64_t{w} * chunk;
    const uint64_t e = std::min(count, b + chunk);
    if (b < e) threads.emplace_back(fn, b, e);
  }
  for (auto &th : threads) th.join();
}

inline metal::MetalBuffer viewOrEmpty(metal::MetalBackend *backend, const metal::MetalBuffer &buf, uint64_t off,
                                      uint64_t len) {
  return buf ? backend->view(buf, off, len) : metal::MetalBuffer{};
}

inline ops::TextMatrix sliceQ8Matrix(metal::MetalBackend *backend, const ops::TextMatrix &m, uint32_t rowOff,
                                     uint32_t rows) {
  return {viewOrEmpty(backend, m.values, uint64_t{rowOff} * m.inputs, uint64_t{rows} * m.inputs), rows, m.inputs,
          viewOrEmpty(backend, m.scales, uint64_t{rowOff} * (m.inputs / 32u) * 2u,
                      uint64_t{rows} * (m.inputs / 32u) * 2u),
          m.fp16Scales};
}

inline ops::TextMatrix sliceBf16Matrix(metal::MetalBackend *backend, const metal::MetalBuffer &buf, uint32_t rowOff,
                                       uint32_t rows, uint32_t cols) {
  return {viewOrEmpty(backend, buf, uint64_t{rowOff} * cols * 2u, uint64_t{rows} * cols * 2u), rows, cols};
}

inline bool ggufShapeMatches(const std::vector<uint64_t> &dims, std::initializer_list<uint64_t> expected) {
  size_t gotLen = dims.size();
  while (gotLen > 1 && dims[gotLen - 1] == 1) --gotLen;
  size_t expLen = expected.size();
  const uint64_t *exp = expected.begin();
  while (expLen > 1 && exp[expLen - 1] == 1) --expLen;
  if (gotLen != expLen) return false;
  for (size_t i = 0; i < gotLen; ++i)
    if (dims[i] != exp[i]) return false;
  return true;
}

NemoWeights loadNemoSafetensors(const SafetensorsCheckpoint &source, WeightImages *storage,
                                metal::MetalBackend *backend = nullptr, bool quantizeTrunk = false,
                                std::vector<std::vector<LatentExpertSource>> *streamSources = nullptr,
                                bool skipPredictor = false);
ops::PixtralWeights loadNemoSafetensorsVision(const SafetensorsCheckpoint &source, WeightImages *storage);

struct NemoGgufResult final {
  NemoWeights weights;
  bool hasPredictor = false;
  gguf::WeightModes weightModes{};
};

NemoGgufResult loadNemoGguf(const GgufFile &target, const GgufFile *mtp, WeightImages *storage,
                            metal::MetalBackend *backend = nullptr, bool quantizeTrunk = false,
                            std::vector<std::vector<LatentExpertSource>> *streamSources = nullptr,
                            bool skipPredictor = false);
ops::PixtralWeights loadNemoGgufVision(const GgufFile &visionFile, WeightImages *storage);

} // namespace splash::model
