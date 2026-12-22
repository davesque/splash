#include "model/NemoChonkInternal.hpp"

#include "model/NemoChonk.hpp"
#include "model/WeightStore.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <span>
#include <string>
#include <vector>

namespace splash::model {
namespace {

using metal::MetalBackend;
using metal::MetalBuffer;
using ops::TextMatrix;

float fp16ToFloat(uint16_t h) noexcept {
  __fp16 v{};
  std::memcpy(&v, &h, sizeof(v));
  return static_cast<float>(v);
}

uint16_t probToLogitBf16(double p) noexcept {
  p = std::clamp(p, 1e-9, 1.0 - 1e-7);
  return floatToBf16(static_cast<float>(std::log(p / (1.0 - p))));
}

void permuteGdpRows(const uint8_t *src, uint8_t *dst, uint32_t dim, uint64_t rowBytes) noexcept {
  for (uint32_t s = 0; s < GDP_STEPS; ++s) {
    for (uint32_t h = 0; h < GDP_HEADS; ++h) {
      const uint64_t srcRow = (uint64_t{s} * GDP_HEADS + h) * dim;
      const uint64_t dstRow = (uint64_t{h} * GDP_STEPS + s) * dim;
      std::memcpy(dst + dstRow * rowBytes, src + srcRow * rowBytes, uint64_t{dim} * rowBytes);
    }
  }
}

void unpackGgmlQ8Row(const uint8_t *rowRaw, int8_t *dstCode, uint16_t *dstScale, uint32_t in,
                     bool keepFp16Scales = false) noexcept {
  const uint32_t blocks = in / 32u;
  for (uint32_t b = 0; b < blocks; ++b) {
    const uint8_t *blk = rowRaw + uint64_t{b} * 34u;
    uint16_t d16 = 0;
    std::memcpy(&d16, blk, 2);
    dstScale[b] = keepFp16Scales ? d16 : floatToBf16(fp16ToFloat(d16));
    std::memcpy(dstCode + b * 32u, blk + 2, 32u);
  }
}

void dequantGgmlQ8RowToBf16(const uint8_t *rowRaw, uint16_t *dstBf16, uint32_t in) noexcept {
  const uint32_t blocks = in / 32u;
  for (uint32_t b = 0; b < blocks; ++b) {
    const uint8_t *blk = rowRaw + uint64_t{b} * 34u;
    uint16_t d16 = 0;
    std::memcpy(&d16, blk, 2);
    const float d = fp16ToFloat(d16);
    const auto *qs = reinterpret_cast<const int8_t *>(blk + 2);
    for (uint32_t k = 0; k < 32u; ++k) dstBf16[b * 32u + k] = floatToBf16(d * static_cast<float>(qs[k]));
  }
}

void readGgufRaw(const GgufFile &file, const GgufTensor &t, std::span<uint8_t> dst) {
  if (dst.size() != t.bytes) throw WeightStoreError("unexpected GGUF byte count for " + t.name);
  const WeightSource &src = file.source(t.file);
  src.readData(t.offset, dst);
  src.checkUnchanged();
}

void convertRawToBf16(uint32_t type, const uint8_t *raw, uint16_t *dst, uint64_t rows, uint32_t cols) {
  const uint64_t elems = rows * cols;
  if (type == ggml::kBF16) {
    std::memcpy(dst, raw, elems * 2u);
  } else if (type == ggml::kF32) {
    const auto *src = reinterpret_cast<const float *>(raw);
    for (uint64_t i = 0; i < elems; ++i) dst[i] = floatToBf16(src[i]);
  } else if (type == ggml::kF16) {
    const auto *src = reinterpret_cast<const uint16_t *>(raw);
    for (uint64_t i = 0; i < elems; ++i) dst[i] = floatToBf16(fp16ToFloat(src[i]));
  } else if (type == ggml::kQ8_0) {
    const uint64_t rowBytes = uint64_t{cols / 32u} * 34u;
    parallelRows(rows, 1024u, [&](uint64_t rBegin, uint64_t rEnd) {
      for (uint64_t r = rBegin; r < rEnd; ++r) dequantGgmlQ8RowToBf16(raw + r * rowBytes, dst + r * cols, cols);
    });
  } else {
    throw WeightStoreError("unsupported GGUF float/Q8 type " + ggmlTypeName(type));
  }
}

void checkGgufMetadata(const GgufFile &file) {
  const auto &m = file.metadata();
  if (m.architecture() != "nemochonk") throw WeightStoreError("expected nemochonk GGUF architecture");
  const uint64_t blocks = m.unsignedValue("nemochonk.block_count").value_or(0);
  const uint64_t mtp = m.unsignedValue("nemochonk.nextn_predict_layers").value_or(0);
  if (mtp > 1 || blocks != kNemoGgufBlocks.size() + mtp)
    throw WeightStoreError("unsupported nemochonk GGUF block_count");
  auto reqU = [&](std::string_view key, uint64_t want) {
    if (m.unsignedValue(key) != want) throw WeightStoreError("unsupported GGUF metadata " + std::string(key));
  };
  auto reqF = [&](std::string_view key, double want, double tol) {
    const auto got = m.floatValue(key);
    if (!got || std::fabs(*got - want) > tol) throw WeightStoreError("unsupported GGUF metadata " + std::string(key));
  };
  reqU("nemochonk.embedding_length", WIDE_WIDTH);
  reqU("nemochonk.context_length", NemoChonk::maximumContext);
  reqU("nemochonk.attention.head_count", SPARSE_QUERY_HEADS);
  reqU("nemochonk.attention.key_length", SPARSE_MQA_WIDTH);
  reqU("nemochonk.attention.value_length", SPARSE_MQA_WIDTH);
  reqU("nemochonk.expert_count", LATENT_EXPERTS);
  reqU("nemochonk.expert_used_count", LATENT_ROUTES);
  reqU("nemochonk.expert_shared_count", 1);
  reqU("nemochonk.moe_latent_size", LATENT_WIDTH);
  reqU("nemochonk.hyper_connection.count", 3);
  reqU("nemochonk.expert_gating_func", 2);
  reqU("nemochonk.expert_weights_norm", 1);
  reqU("nemochonk.ssm.conv_kernel", GDP_TAPS);
  reqU("nemochonk.ssm.group_count", GDP_HEADS);
  reqU("nemochonk.ssm.state_size", GDP_KEY);
  reqU("nemochonk.ssm.time_step_rank", GDP_HEADS);
  reqU("nemochonk.ssm.inner_size", GDP_OUTPUT);
  reqU("nemochonk.attention.indexer.head_count", SPARSE_INDEX_HEADS);
  reqU("nemochonk.attention.indexer.key_length", SPARSE_INDEX_WIDTH);
  reqU("nemochonk.attention.indexer.top_k", SPARSE_KEYS);
  reqF("nemochonk.expert_weights_scale", 3.16, 1e-4);
  reqF("nemochonk.attention.layer_norm_rms_epsilon", 1e-5, 1e-7);

  const auto kv = file.numericArray("nemochonk.attention.head_count_kv");
  const auto ff = file.numericArray("nemochonk.feed_forward_length");
  const auto eff = file.numericArray("nemochonk.expert_feed_forward_length");
  if (!kv || !ff || !eff || kv->size() != kNemoGgufBlocks.size() || ff->size() != kNemoGgufBlocks.size() ||
      eff->size() != kNemoGgufBlocks.size())
    throw WeightStoreError("unsupported nemochonk GGUF per-layer arrays");
  for (size_t i = 0; i < kNemoGgufBlocks.size(); ++i) {
    const auto &spec = kNemoGgufBlocks[i];
    if ((*kv)[i] != (spec.sparse ? 1.0 : 0.0) || (*ff)[i] != (spec.dense ? 12288.0 : 0.0) ||
        (*eff)[i] != (spec.moe ? double(LATENT_HIDDEN) : 0.0))
      throw WeightStoreError("unsupported nemochonk GGUF layer layout at block " + std::to_string(i));
  }
}

void checkPixtralGgufMetadata(const GgufFile &file) {
  const auto &m = file.metadata();
  if (m.architecture() != "clip") throw WeightStoreError("expected clip GGUF vision projector");
  const std::string proj = m.stringValue("clip.projector_type")
                               .value_or(m.stringValue("clip.vision.projector_type").value_or(""));
  if (proj != "pixtral" || m.unsignedValue("clip.use_silu") != 1)
    throw WeightStoreError("unsupported Pixtral GGUF projector type");
  auto reqU = [&](std::string_view key, uint64_t want) {
    if (m.unsignedValue(key) != want) throw WeightStoreError("unsupported Pixtral GGUF metadata " + std::string(key));
  };
  reqU("clip.vision.block_count", 30);
  reqU("clip.vision.embedding_length", ops::Pixtral::hidden);
  reqU("clip.vision.attention.head_count", 16);
  reqU("clip.vision.feed_forward_length", ops::Pixtral::intermediate);
  reqU("clip.vision.projection_dim", WIDE_WIDTH);
  reqU("clip.vision.patch_size", ops::Pixtral::patch);
  reqU("clip.vision.spatial_merge_size", 2);
  reqU("clip.vision.image_size", 1540);
  const auto theta = m.floatValue("clip.rope.freq_base");
  if (!theta || std::fabs(*theta - 10000.0) > 1e-2) throw WeightStoreError("unsupported Pixtral GGUF rope.freq_base");
}

class GgufLoader final {
public:
  GgufLoader(const GgufFile &target, const GgufFile *mtp, WeightImages *storage, MetalBackend *backend,
             bool quantizeTrunk, std::vector<std::vector<LatentExpertSource>> *streamSources)
      : target_(target), mtp_(mtp), storage_(storage), backend_(backend), quantizeTrunk_(quantizeTrunk),
        streamSources_(streamSources) {}

  [[nodiscard]] gguf::WeightModes weightModes() const noexcept {
    return {originalBytes_, autoBytes_, originalBytes_ != autoBytes_};
  }

  static ops::PixtralWeights loadVision(const GgufFile &visionFile, WeightImages *storage) {
    checkPixtralGgufMetadata(visionFile);
    auto loadBf16 = [&](const std::string &name, std::initializer_list<uint64_t> dims, uint64_t elems) -> MetalBuffer {
      const GgufTensor &t = visionFile.require(name);
      if (!ggufShapeMatches(t.dims, dims) ||
          (t.type != ggml::kBF16 && t.type != ggml::kF32 && t.type != ggml::kF16))
        throw WeightStoreError("unexpected Pixtral GGUF type or shape for " + name);
      if (!storage) return {};
      return storage->loadBuffer(name, elems * 2u, [&visionFile, t, elems](std::span<uint8_t> dst, const MetalBuffer &) {
        if (t.type == ggml::kBF16) {
          readGgufRaw(visionFile, t, dst);
          return;
        }
        std::vector<uint8_t> raw(t.bytes);
        readGgufRaw(visionFile, t, raw);
        convertRawToBf16(t.type, raw.data(), reinterpret_cast<uint16_t *>(dst.data()), 1u,
                         static_cast<uint32_t>(elems));
      });
    };
    ops::PixtralWeights result;
    constexpr uint32_t w = ops::Pixtral::hidden, ff = ops::Pixtral::intermediate;
    result.patches = loadBf16("v.patch_embd.weight", {14, 14, 3, w}, uint64_t{w} * 3u * 14u * 14u);
    result.inputNorm = loadBf16("v.pre_ln.weight", {w}, w);
    for (size_t i = 0; i < result.blocks.size(); ++i) {
      const std::string p = "v.blk." + std::to_string(i) + ".";
      auto attn = [&](const char *s) { return loadBf16(p + "attn_" + s + ".weight", {w, w}, uint64_t{w} * w); };
      result.blocks[i] = {loadBf16(p + "ln1.weight", {w}, w),
                          attn("q"), attn("k"), attn("v"), attn("out"),
                          loadBf16(p + "ln2.weight", {w}, w),
                          loadBf16(p + "ffn_gate.weight", {w, ff}, uint64_t{ff} * w),
                          loadBf16(p + "ffn_up.weight", {w, ff}, uint64_t{ff} * w),
                          loadBf16(p + "ffn_down.weight", {ff, w}, uint64_t{w} * ff)};
    }
    result.mergerNorm = loadBf16("mm.input_norm.weight", {w}, w);
    result.merge = loadBf16("mm.patch_merger.weight", {w * 4u, w}, uint64_t{w} * w * 4u);
    result.adaptIn = loadBf16("mm.1.weight", {w, WIDE_WIDTH}, uint64_t{WIDE_WIDTH} * w);
    result.adaptOut = loadBf16("mm.2.weight", {WIDE_WIDTH, WIDE_WIDTH}, uint64_t{WIDE_WIDTH} * WIDE_WIDTH);
    return result;
  }

  NemoGgufResult load(bool skipPredictor) {
    checkGgufMetadata(target_);
    const GgufFile *predFile =
        skipPredictor ? nullptr : (target_.find("blk.40.nextn.eh_proj.weight") ? &target_ : mtp_);
    const bool hasPred = predFile != nullptr;

    NemoWeights result;
    result.embedding = embeddingMatrix(target_, "token_embd.weight", NemoChonk::vocabulary, WIDE_WIDTH);
    result.layers.reserve(kNemoGgufBlocks.size());
    for (size_t b = 0; b < kNemoGgufBlocks.size(); ++b) result.layers.push_back(loadBlock(b));
    result.readout = reader(target_, "hc_head_read.weight", "output_norm.weight");
    result.output = trunkMatrix(target_, "output.weight", NemoChonk::vocabulary, WIDE_WIDTH);
    if (hasPred) {
      constexpr uint64_t proxyBytes =
          uint64_t{TEXT_PROXY_TILES} * TEXT_PROXY_GPS * TEXT_PROXY_TILE_ROWS * 20u + uint64_t{TEXT_PROXY_TOTAL_ROWS} * 4u;
      countFixed(proxyBytes);
      const std::string p = "blk.40.";
      auto norm = [&](const std::string &name) { return tensorBf16(*predFile, name, {WIDE_WIDTH}, 1u, WIDE_WIDTH); };
      result.predictor = {norm(p + "nextn.enorm.weight"),
                          norm(p + "nextn.hnorm.weight"),
                          trunkMatrix(*predFile, p + "nextn.eh_proj.weight", WIDE_WIDTH, 2u * WIDE_WIDTH),
                          norm(p + "attn_norm.weight"),
                          norm(p + "ffn_pre_exp_norm.weight"),
                          norm(p + "ffn_norm.weight"),
                          norm(p + "nextn.shared_head_norm.weight"),
                          sparse(*predFile, p),
                          trunkMatrix(*predFile, p + "ffn_up_shexp.weight", LATENT_HIDDEN, WIDE_WIDTH),
                          trunkMatrix(*predFile, p + "ffn_down_shexp.weight", WIDE_WIDTH, LATENT_HIDDEN),
                          latent(*predFile, p)};
    }
    return {std::move(result), hasPred, weightModes()};
  }

private:
  const GgufFile &target_;
  const GgufFile *mtp_;
  WeightImages *storage_;
  MetalBackend *backend_;
  bool quantizeTrunk_;
  std::vector<std::vector<LatentExpertSource>> *streamSources_;
  uint64_t originalBytes_ = 0;
  uint64_t autoBytes_ = 0;

  void countFixed(uint64_t bytes) noexcept {
    originalBytes_ += bytes;
    autoBytes_ += bytes;
  }

  void countTrunk(uint32_t type, uint32_t out, uint32_t in) noexcept {
    const uint64_t q8 = uint64_t{out} * in + uint64_t{out} * (in / 32u) * 2u;
    const uint64_t bf = uint64_t{out} * in * 2u;
    originalBytes_ += (type == ggml::kQ8_0) ? q8 : bf;
    autoBytes_ += q8;
  }

  const GgufTensor &requireTensor(const GgufFile &file, const std::string &name,
                                  std::initializer_list<uint64_t> dims,
                                  std::initializer_list<uint32_t> types) const {
    const GgufTensor &t = file.require(name);
    if (!ggufShapeMatches(t.dims, dims)) throw WeightStoreError("unexpected GGUF shape for " + name);
    bool ok = false;
    for (uint32_t allowed : types)
      if (t.type == allowed) ok = true;
    if (!ok) throw WeightStoreError("unsupported GGUF type " + ggmlTypeName(t.type) + " for " + name);
    return t;
  }

  MetalBuffer tensorBf16(const GgufFile &file, const std::string &name, std::initializer_list<uint64_t> dims,
                         uint32_t rows, uint32_t cols, bool allowQ8 = false) {
    const GgufTensor &t = allowQ8 ? requireTensor(file, name, dims, {ggml::kBF16, ggml::kF32, ggml::kF16, ggml::kQ8_0})
                                  : requireTensor(file, name, dims, {ggml::kBF16, ggml::kF32, ggml::kF16});
    const uint64_t outBytes = uint64_t{rows} * cols * 2u;
    countFixed(outBytes);
    if (!storage_) return {};
    return storage_->loadBuffer(name, outBytes, [&file, t, rows, cols](std::span<uint8_t> dst, const MetalBuffer &) {
      if (t.type == ggml::kBF16) {
        readGgufRaw(file, t, dst);
        return;
      }
      std::vector<uint8_t> raw(t.bytes);
      readGgufRaw(file, t, raw);
      convertRawToBf16(t.type, raw.data(), reinterpret_cast<uint16_t *>(dst.data()), rows, cols);
    });
  }

  MetalBuffer tensorF32(const GgufFile &file, const std::string &name, std::initializer_list<uint64_t> dims,
                        uint64_t elems) {
    const GgufTensor &t = requireTensor(file, name, dims, {ggml::kF32});
    const uint64_t outBytes = elems * 4u;
    countFixed(outBytes);
    if (!storage_) return {};
    return storage_->loadBuffer(name, outBytes, [&file, t](std::span<uint8_t> dst, const MetalBuffer &) {
      readGgufRaw(file, t, dst);
    });
  }

  enum class HcTransform : uint8_t { Read, Write, MixDiag };

  MetalBuffer hcLogits(const GgufFile &file, const std::string &name, HcTransform kind) {
    const GgufTensor &t = (kind == HcTransform::MixDiag)
                              ? requireTensor(file, name, {3, 3}, {ggml::kF32, ggml::kBF16})
                              : requireTensor(file, name, {3}, {ggml::kF32, ggml::kBF16});
    countFixed(6u);
    if (!storage_) return {};
    return storage_->loadBuffer(name + ".logit", 6u, [&file, t, kind](std::span<uint8_t> dst, const MetalBuffer &) {
      std::vector<uint8_t> raw(t.bytes);
      readGgufRaw(file, t, raw);
      const size_t n = (kind == HcTransform::MixDiag) ? 9u : 3u;
      std::array<float, 9> vals{};
      if (t.type == ggml::kF32) {
        std::memcpy(vals.data(), raw.data(), n * sizeof(float));
      } else {
        const auto *bf = reinterpret_cast<const uint16_t *>(raw.data());
        for (size_t i = 0; i < n; ++i) vals[i] = bf16ToFloat(bf[i]);
      }
      auto *out = reinterpret_cast<uint16_t *>(dst.data());
      for (size_t i = 0; i < 3u; ++i) {
        if (kind == HcTransform::Read) out[i] = probToLogitBf16(vals[i]);
        else if (kind == HcTransform::Write) out[i] = probToLogitBf16(vals[i] * 0.5);
        else out[i] = probToLogitBf16((vals[i * 3u + i] - 0.9) / 0.1);
      }
    });
  }

  ops::WideReader reader(const GgufFile &file, const std::string &hcRead, const std::string &normName) {
    return {hcLogits(file, hcRead, HcTransform::Read), tensorBf16(file, normName, {WIDE_WIDTH}, 1u, WIDE_WIDTH)};
  }

  ops::WideWriter writer(const GgufFile &file, const std::string &hcWrite, const std::string &hcMix) {
    return {hcLogits(file, hcWrite, HcTransform::Write), hcLogits(file, hcMix, HcTransform::MixDiag)};
  }

  struct MatrixPart final {
    GgufTensor tensor;
    uint32_t rows = 0;
    uint32_t gdpPermuteDim = 0;
  };

  MetalBuffer packBf16Parts(const GgufFile &file, const std::string &label, std::vector<MatrixPart> parts,
                             uint32_t totalRows, uint32_t in) {
    if (!storage_) return {};
    const uint64_t totalBytes = uint64_t{totalRows} * in * 2u;
    return storage_->loadBuffer(
        label, totalBytes,
        [&file, parts = std::move(parts), in](std::span<uint8_t> dst, const MetalBuffer &) {
          uint64_t rowOff = 0;
          auto *dstBf16 = reinterpret_cast<uint16_t *>(dst.data());
          for (const auto &part : parts) {
            const uint64_t partElems = uint64_t{part.rows} * in;
            if (part.tensor.type == ggml::kBF16 && part.gdpPermuteDim == 0) {
              readGgufRaw(file, part.tensor, dst.subspan(rowOff * in * 2u, partElems * 2u));
            } else {
              std::vector<uint8_t> raw(part.tensor.bytes);
              readGgufRaw(file, part.tensor, raw);
              std::vector<uint16_t> tmp(partElems);
              convertRawToBf16(part.tensor.type, raw.data(), tmp.data(), part.rows, in);
              if (part.gdpPermuteDim) {
                permuteGdpRows(reinterpret_cast<const uint8_t *>(tmp.data()),
                               reinterpret_cast<uint8_t *>(dstBf16 + rowOff * in), part.gdpPermuteDim,
                               uint64_t{in} * 2u);
              } else {
                std::memcpy(dstBf16 + rowOff * in, tmp.data(), partElems * 2u);
              }
            }
            rowOff += part.rows;
          }
          if (rowOff * in * 2u < dst.size())
            std::memset(dst.data() + rowOff * in * 2u, 0, dst.size() - rowOff * in * 2u);
        });
  }

  TextMatrix packQ8Parts(const GgufFile &file, const std::string &label, std::vector<MatrixPart> parts,
                         uint32_t totalRows, uint32_t in, bool keepFp16Scales = false) {
    if (!storage_) return {{}, totalRows, in, {}, keepFp16Scales};
    const uint64_t codeBytes = uint64_t{totalRows} * in;
    const uint64_t scaleBytes = uint64_t{totalRows} * (in / 32u) * 2u;
    auto combined = storage_->loadBuffer(
        label, codeBytes + scaleBytes,
        [&file, parts = std::move(parts), in, codeBytes, keepFp16Scales](std::span<uint8_t> dst, const MetalBuffer &) {
          std::memset(dst.data(), 0, dst.size());
          auto *codes = reinterpret_cast<int8_t *>(dst.data());
          auto *scales = reinterpret_cast<uint16_t *>(dst.data() + codeBytes);
          const uint32_t blocks = in / 32u;
          uint64_t rowOff = 0;
          for (const auto &part : parts) {
            std::vector<uint8_t> raw(part.tensor.bytes);
            readGgufRaw(file, part.tensor, raw);
            if (part.tensor.type == ggml::kQ8_0) {
              const uint64_t rowBytes = uint64_t{blocks} * 34u;
              std::vector<uint8_t> perm;
              const uint8_t *srcBase = raw.data();
              if (part.gdpPermuteDim) {
                perm.resize(raw.size());
                permuteGdpRows(raw.data(), perm.data(), part.gdpPermuteDim, rowBytes);
                srcBase = perm.data();
              }
              parallelRows(part.rows, 512u, [&](uint64_t rBegin, uint64_t rEnd) {
                for (uint64_t r = rBegin; r < rEnd; ++r)
                  unpackGgmlQ8Row(srcBase + r * rowBytes, codes + (rowOff + r) * in,
                                  scales + (rowOff + r) * blocks, in, keepFp16Scales);
              });
            } else {
              std::vector<uint16_t> bf(uint64_t{part.rows} * in);
              convertRawToBf16(part.tensor.type, raw.data(), bf.data(), part.rows, in);
              std::vector<uint16_t> perm;
              const uint16_t *srcBase = bf.data();
              if (part.gdpPermuteDim) {
                perm.resize(bf.size());
                permuteGdpRows(reinterpret_cast<const uint8_t *>(bf.data()), reinterpret_cast<uint8_t *>(perm.data()),
                               part.gdpPermuteDim, uint64_t{in} * 2u);
                srcBase = perm.data();
              }
              parallelRows(part.rows, 512u, [&](uint64_t rBegin, uint64_t rEnd) {
                for (uint64_t r = rBegin; r < rEnd; ++r)
                  quantizeBf16RowToSplitQ8(srcBase + r * in, codes + (rowOff + r) * in,
                                           scales + (rowOff + r) * blocks, in);
              });
            }
            rowOff += part.rows;
          }
        });
    return {backend_->view(combined, 0, codeBytes), totalRows, in, backend_->view(combined, codeBytes, scaleBytes),
            keepFp16Scales};
  }

  TextMatrix embeddingMatrix(const GgufFile &file, const std::string &name, uint32_t out, uint32_t in) {
    const GgufTensor &t = requireTensor(file, name, {in, out}, {ggml::kBF16, ggml::kQ8_0});
    countTrunk(t.type, out, in);
    if (t.type == ggml::kQ8_0) return packQ8Parts(file, name + ".q8", {{t, out, 0u}}, out, in, true);
    if (quantizeTrunk_) return packQ8Parts(file, name + ".q8", {{t, out, 0u}}, out, in, false);
    return {packBf16Parts(file, name, {{t, out, 0u}}, out, in), out, in};
  }

  TextMatrix trunkMatrix(const GgufFile &file, const std::string &name, uint32_t out, uint32_t in) {
    const GgufTensor &t = requireTensor(file, name, {in, out}, {ggml::kBF16, ggml::kQ8_0});
    countTrunk(t.type, out, in);
    if (quantizeTrunk_ || t.type == ggml::kQ8_0) return packQ8Parts(file, name + ".q8", {{t, out, 0u}}, out, in);
    return {packBf16Parts(file, name, {{t, out, 0u}}, out, in), out, in};
  }

  NemoDelta delta(const GgufFile &file, const std::string &p) {
    NemoDelta result;
    const auto &tq = requireTensor(file, p + "attn_q.weight", {WIDE_WIDTH, ops::DeltaProduct::widths[0]},
                                   {ggml::kBF16, ggml::kQ8_0});
    const auto &tk = requireTensor(file, p + "attn_k.weight", {WIDE_WIDTH, ops::DeltaProduct::widths[1]},
                                   {ggml::kBF16, ggml::kQ8_0});
    const auto &tv = requireTensor(file, p + "attn_v.weight", {WIDE_WIDTH, ops::DeltaProduct::widths[2]},
                                   {ggml::kBF16, ggml::kQ8_0});
    const auto &tg = requireTensor(file, p + "attn_gate.weight", {WIDE_WIDTH, GDP_OUTPUT}, {ggml::kBF16, ggml::kQ8_0});
    const auto &tb =
        requireTensor(file, p + "ssm_beta.weight", {WIDE_WIDTH, GDP_HEADS * GDP_STEPS}, {ggml::kBF16, ggml::kQ8_0});
    const auto &ta = requireTensor(file, p + "ssm_alpha.weight", {WIDE_WIDTH, GDP_HEADS}, {ggml::kBF16, ggml::kQ8_0});
    const bool anyQ8 = tq.type == ggml::kQ8_0 || tk.type == ggml::kQ8_0 || tv.type == ggml::kQ8_0 ||
                       tg.type == ggml::kQ8_0 || tb.type == ggml::kQ8_0 || ta.type == ggml::kQ8_0;
    countTrunk(anyQ8 ? ggml::kQ8_0 : ggml::kBF16, GDP_PACKED_WIDTH, WIDE_WIDTH);
    std::vector<MatrixPart> parts{
        {tq, ops::DeltaProduct::widths[0], 0u},
        {tk, ops::DeltaProduct::widths[1], GDP_KEY},
        {tv, ops::DeltaProduct::widths[2], GDP_VALUE},
        {tg, GDP_OUTPUT, 0u},
        {tb, GDP_HEADS * GDP_STEPS, 1u},
        {ta, GDP_HEADS, 0u},
    };
    if (quantizeTrunk_ || anyQ8) {
      result.input = packQ8Parts(file, p + "in_proj.q8", std::move(parts), GDP_PACKED_WIDTH, WIDE_WIDTH);
    } else {
      result.input = {packBf16Parts(file, p + "in_proj.weight", std::move(parts), GDP_PACKED_WIDTH, WIDE_WIDTH),
                      GDP_PACKED_WIDTH, WIDE_WIDTH};
    }

    constexpr uint32_t convTotal = ops::DeltaProduct::widths[0] + ops::DeltaProduct::widths[1] + ops::DeltaProduct::widths[2];
    const auto &tc = requireTensor(file, p + "ssm_conv1d.weight", {GDP_TAPS, convTotal}, {ggml::kF32, ggml::kBF16});
    const uint64_t convBytes = uint64_t{convTotal} * GDP_TAPS * 2u;
    countFixed(convBytes);
    if (storage_) {
      auto convBuf = storage_->loadBuffer(
          p + "ssm_conv1d.bf16", convBytes, [&file, tc](std::span<uint8_t> dst, const MetalBuffer &) {
            std::vector<uint8_t> raw(tc.bytes);
            readGgufRaw(file, tc, raw);
            std::vector<uint16_t> bf(uint64_t{convTotal} * GDP_TAPS);
            convertRawToBf16(tc.type, raw.data(), bf.data(), convTotal, GDP_TAPS);
            constexpr uint64_t rowB = GDP_TAPS * 2u;
            const uint32_t w0 = ops::DeltaProduct::widths[0];
            const uint32_t w1 = ops::DeltaProduct::widths[1];
            std::memcpy(dst.data(), bf.data(), uint64_t{w0} * rowB);
            permuteGdpRows(reinterpret_cast<const uint8_t *>(bf.data() + uint64_t{w0} * GDP_TAPS),
                           dst.data() + uint64_t{w0} * rowB, GDP_KEY, rowB);
            permuteGdpRows(reinterpret_cast<const uint8_t *>(bf.data() + uint64_t{w0 + w1} * GDP_TAPS),
                           dst.data() + uint64_t{w0 + w1} * rowB, GDP_VALUE, rowB);
          });
      uint64_t off = 0;
      for (uint32_t j = 0; j < 3u; ++j) {
        const uint64_t len = uint64_t{ops::DeltaProduct::widths[j]} * GDP_TAPS * 2u;
        result.weights.convolution[j] = backend_->view(convBuf, off, len);
        off += len;
      }
    }

    const auto &tLogA = requireTensor(file, p + "ssm_a.weight", {GDP_HEADS}, {ggml::kF32, ggml::kBF16});
    countFixed(GDP_HEADS * 2u);
    if (storage_) {
      result.weights.logA = storage_->loadBuffer(
          p + "ssm_a.log", GDP_HEADS * 2u, [&file, tLogA](std::span<uint8_t> dst, const MetalBuffer &) {
            std::vector<uint8_t> raw(tLogA.bytes);
            readGgufRaw(file, tLogA, raw);
            auto *out = reinterpret_cast<uint16_t *>(dst.data());
            for (uint32_t h = 0; h < GDP_HEADS; ++h) {
              float a = 0.0f;
              if (tLogA.type == ggml::kF32) std::memcpy(&a, raw.data() + h * 4u, 4);
              else {
                uint16_t b = 0;
                std::memcpy(&b, raw.data() + h * 2u, 2);
                a = bf16ToFloat(b);
              }
              if (!(a < 0.0f)) throw WeightStoreError("invalid non-negative ssm_a in " + tLogA.name);
              out[h] = floatToBf16(static_cast<float>(std::log(-double(a))));
            }
          });
    }
    result.weights.bias = tensorBf16(file, p + "ssm_dt.bias", {GDP_HEADS}, 1u, GDP_HEADS);
    result.weights.norm = tensorBf16(file, p + "ssm_norm.weight", {GDP_OUTPUT}, 1u, GDP_OUTPUT);
    result.output = trunkMatrix(file, p + "attn_output.weight", WIDE_WIDTH, GDP_OUTPUT);
    return result;
  }

  ops::SparseWeights sparse(const GgufFile &file, const std::string &p) {
    constexpr uint32_t query = SPARSE_QUERY_HEADS * SPARSE_MQA_WIDTH;
    constexpr uint32_t kvikOut = SPARSE_MQA_WIDTH * 2u + SPARSE_INDEX_WIDTH;
    const auto &tq = requireTensor(file, p + "attn_q.weight", {WIDE_WIDTH, query}, {ggml::kBF16, ggml::kQ8_0});
    const auto &tk = requireTensor(file, p + "attn_k.weight", {WIDE_WIDTH, SPARSE_MQA_WIDTH}, {ggml::kBF16, ggml::kQ8_0});
    const auto &tv = requireTensor(file, p + "attn_v.weight", {WIDE_WIDTH, SPARSE_MQA_WIDTH}, {ggml::kBF16, ggml::kQ8_0});
    const auto &tik =
        requireTensor(file, p + "indexer.attn_k.weight", {WIDE_WIDTH, SPARSE_INDEX_WIDTH}, {ggml::kBF16, ggml::kQ8_0});
    const auto &th =
        requireTensor(file, p + "indexer.proj.weight", {WIDE_WIDTH, SPARSE_INDEX_HEADS}, {ggml::kF32, ggml::kBF16});
    const bool kvikQ8 = quantizeTrunk_ || tk.type == ggml::kQ8_0 || tv.type == ggml::kQ8_0 || tik.type == ggml::kQ8_0;
    const bool qQ8 = quantizeTrunk_ || tq.type == ggml::kQ8_0;
    countTrunk((tk.type == ggml::kQ8_0 || tv.type == ggml::kQ8_0 || tik.type == ggml::kQ8_0) ? ggml::kQ8_0 : ggml::kBF16,
               kvikOut, WIDE_WIDTH);
    countTrunk(tq.type, query, WIDE_WIDTH);
    countFixed(uint64_t{SPARSE_INDEX_HEADS} * WIDE_WIDTH * 2u);

    TextMatrix kvik, kMat, vMat, ikMat;
    std::vector<MatrixPart> kvikParts{{tk, SPARSE_MQA_WIDTH, 0u}, {tv, SPARSE_MQA_WIDTH, 0u}, {tik, SPARSE_INDEX_WIDTH, 0u}};
    if (kvikQ8) {
      kvik = packQ8Parts(file, p + "kv_ik.q8", std::move(kvikParts), kvikOut, WIDE_WIDTH);
      kMat = sliceQ8Matrix(backend_, kvik, 0u, SPARSE_MQA_WIDTH);
      vMat = sliceQ8Matrix(backend_, kvik, SPARSE_MQA_WIDTH, SPARSE_MQA_WIDTH);
      ikMat = sliceQ8Matrix(backend_, kvik, SPARSE_MQA_WIDTH * 2u, SPARSE_INDEX_WIDTH);
    } else {
      auto kvikBuf = packBf16Parts(file, p + "kv_ik.weight", std::move(kvikParts), kvikOut, WIDE_WIDTH);
      kMat = sliceBf16Matrix(backend_, kvikBuf, 0u, SPARSE_MQA_WIDTH, WIDE_WIDTH);
      vMat = sliceBf16Matrix(backend_, kvikBuf, SPARSE_MQA_WIDTH, SPARSE_MQA_WIDTH, WIDE_WIDTH);
      ikMat = sliceBf16Matrix(backend_, kvikBuf, SPARSE_MQA_WIDTH * 2u, SPARSE_INDEX_WIDTH, WIDE_WIDTH);
      kvik = {kvikBuf, kvikOut, WIDE_WIDTH};
    }

    TextMatrix qMat, headsMat, qHeadsMat{};
    if (qQ8) {
      qMat = packQ8Parts(file, p + "attn_q.q8", {{tq, query, 0u}}, query, WIDE_WIDTH);
      headsMat = {packBf16Parts(file, p + "indexer.proj.bf16", {{th, SPARSE_INDEX_HEADS, 0u}}, SPARSE_INDEX_HEADS,
                                WIDE_WIDTH),
                  SPARSE_INDEX_HEADS, WIDE_WIDTH};
    } else {
      auto qhBuf = packBf16Parts(file, p + "q_heads.weight",
                                 {{tq, query, 0u}, {th, SPARSE_INDEX_HEADS, 0u}}, query + SPARSE_INDEX_HEADS, WIDE_WIDTH);
      qMat = sliceBf16Matrix(backend_, qhBuf, 0u, query, WIDE_WIDTH);
      headsMat = sliceBf16Matrix(backend_, qhBuf, query, SPARSE_INDEX_HEADS, WIDE_WIDTH);
      qHeadsMat = {qhBuf, query + SPARSE_INDEX_HEADS, WIDE_WIDTH};
    }

    return {std::move(qMat),
            std::move(kMat),
            std::move(vMat),
            trunkMatrix(file, p + "attn_output.weight", WIDE_WIDTH, query),
            trunkMatrix(file, p + "indexer.attn_q_b.weight", SPARSE_INDEX_HEADS * SPARSE_INDEX_WIDTH, WIDE_WIDTH),
            std::move(ikMat),
            std::move(headsMat),
            tensorBf16(file, p + "indexer.q_norm.weight", {WIDE_WIDTH}, 1u, WIDE_WIDTH),
            tensorBf16(file, p + "indexer.q_norm.bias", {WIDE_WIDTH}, 1u, WIDE_WIDTH),
            tensorBf16(file, p + "indexer.k_norm.weight", {SPARSE_INDEX_WIDTH}, 1u, SPARSE_INDEX_WIDTH),
            tensorBf16(file, p + "indexer.k_norm.bias", {SPARSE_INDEX_WIDTH}, 1u, SPARSE_INDEX_WIDTH),
            std::move(kvik),
            std::move(qHeadsMat)};
  }

  ops::ExpertMatrix expertsResident(const GgufFile &file, const std::string &name, uint32_t out, uint32_t in) {
    const GgufTensor &t = requireTensor(file, name, {in, out, LATENT_EXPERTS}, {ggml::kMXFP4});
    const uint64_t codesPerExp = uint64_t{out} * (in / 2u);
    const uint64_t scalesPerExp = uint64_t{out} * (in / 32u);
    const uint64_t totalCodes = codesPerExp * LATENT_EXPERTS;
    const uint64_t totalScales = scalesPerExp * LATENT_EXPERTS;
    countFixed(totalCodes + totalScales);
    if (!storage_) return {};
    auto combined = storage_->loadBuffer(
        name + ".mxfp4", totalCodes + totalScales,
        [&file, t, codesPerExp, scalesPerExp, totalCodes](std::span<uint8_t> dst, const MetalBuffer &) {
          const uint64_t blocksPerExp = scalesPerExp;
          const uint64_t ggufBytesPerExp = blocksPerExp * 17u;
          const WeightSource &src = file.source(t.file);
          constexpr uint32_t kBatch = 16u;
          std::vector<uint8_t> chunkBuf(ggufBytesPerExp * kBatch);
          uint8_t *codesBase = dst.data();
          uint8_t *scalesBase = dst.data() + totalCodes;
          for (uint32_t baseExp = 0; baseExp < LATENT_EXPERTS; baseExp += kBatch) {
            const uint32_t count = std::min<uint32_t>(kBatch, LATENT_EXPERTS - baseExp);
            src.readData(t.offset + uint64_t{baseExp} * ggufBytesPerExp, {chunkBuf.data(), ggufBytesPerExp * count});
            parallelRows(count, 2u, [&](uint64_t begin, uint64_t end) {
              for (uint64_t i = begin; i < end; ++i) {
                const uint64_t e = baseExp + i;
                unpackGgmlMxfp4Matrix(chunkBuf.data() + i * ggufBytesPerExp, codesBase + e * codesPerExp,
                                      scalesBase + e * scalesPerExp, blocksPerExp);
              }
            });
          }
          src.checkUnchanged();
        });
    return {backend_->view(combined, 0, totalCodes), backend_->view(combined, totalCodes, totalScales)};
  }

  uint32_t collectStreamedExperts(const GgufFile &file, const std::string &p) {
    const GgufTensor &tw1 =
        requireTensor(file, p + "ffn_up_exps.weight", {LATENT_WIDTH, LATENT_HIDDEN, LATENT_EXPERTS}, {ggml::kMXFP4});
    const GgufTensor &tw2 =
        requireTensor(file, p + "ffn_down_exps.weight", {LATENT_HIDDEN, LATENT_WIDTH, LATENT_EXPERTS}, {ggml::kMXFP4});
    constexpr uint64_t kPerExpBytes = uint64_t{LATENT_W1_SCALES_BYTES} * 17u;
    countFixed(uint64_t{LATENT_EXPERTS} * LATENT_EXPERT_SLOT_BYTES);
    const WeightSource &src1 = file.source(tw1.file);
    const WeightSource &src2 = file.source(tw2.file);
    std::vector<LatentExpertSource> layerSources;
    layerSources.reserve(LATENT_EXPERTS);
    for (uint32_t e = 0; e < LATENT_EXPERTS; ++e) {
      LatentExpertSource entry{};
      entry.ggufW1 = {&src1, tw1.offset + uint64_t{e} * kPerExpBytes, kPerExpBytes};
      entry.ggufW2 = {&src2, tw2.offset + uint64_t{e} * kPerExpBytes, kPerExpBytes};
      layerSources.push_back(entry);
    }
    const uint32_t index = static_cast<uint32_t>(streamSources_->size());
    streamSources_->push_back(std::move(layerSources));
    return index;
  }

  ops::LatentWeights latent(const GgufFile &file, const std::string &p) {
    ops::ExpertMatrix w1{}, w2{};
    uint32_t streamLayer = 0;
    if (streamSources_) {
      streamLayer = collectStreamedExperts(file, p);
    } else {
      w1 = expertsResident(file, p + "ffn_up_exps.weight", LATENT_HIDDEN, LATENT_WIDTH);
      w2 = expertsResident(file, p + "ffn_down_exps.weight", LATENT_WIDTH, LATENT_HIDDEN);
    }
    const auto &tg =
        requireTensor(file, p + "ffn_gate_inp.weight", {WIDE_WIDTH, LATENT_EXPERTS}, {ggml::kF32, ggml::kBF16});
    const auto &td =
        requireTensor(file, p + "ffn_latent_down.weight", {WIDE_WIDTH, LATENT_WIDTH}, {ggml::kBF16, ggml::kQ8_0});
    countFixed(uint64_t{LATENT_EXPERTS} * WIDE_WIDTH * 2u);
    countTrunk(td.type, LATENT_WIDTH, WIDE_WIDTH);

    const bool downQ8 = quantizeTrunk_ || td.type == ggml::kQ8_0;
    TextMatrix gateMat, downMat, gateDownMat{};
    if (downQ8) {
      gateMat = {packBf16Parts(file, p + "ffn_gate_inp.bf16", {{tg, LATENT_EXPERTS, 0u}}, LATENT_EXPERTS, WIDE_WIDTH),
                 LATENT_EXPERTS, WIDE_WIDTH};
      downMat = packQ8Parts(file, p + "ffn_latent_down.q8", {{td, LATENT_WIDTH, 0u}}, LATENT_WIDTH, WIDE_WIDTH);
    } else {
      auto gdBuf = packBf16Parts(file, p + "gate_down.weight", {{tg, LATENT_EXPERTS, 0u}, {td, LATENT_WIDTH, 0u}},
                                 LATENT_EXPERTS + LATENT_WIDTH, WIDE_WIDTH);
      gateMat = sliceBf16Matrix(backend_, gdBuf, 0u, LATENT_EXPERTS, WIDE_WIDTH);
      downMat = sliceBf16Matrix(backend_, gdBuf, LATENT_EXPERTS, LATENT_WIDTH, WIDE_WIDTH);
      gateDownMat = {gdBuf, LATENT_EXPERTS + LATENT_WIDTH, WIDE_WIDTH};
    }
    return {std::move(gateMat),
            std::move(downMat),
            trunkMatrix(file, p + "ffn_latent_up.weight", WIDE_WIDTH, LATENT_WIDTH),
            tensorF32(file, p + "exp_probs_b.bias", {LATENT_EXPERTS}, LATENT_EXPERTS),
            tensorBf16(file, p + "ffn_routed_norm.weight", {LATENT_WIDTH}, 1u, LATENT_WIDTH),
            std::move(w1),
            std::move(w2),
            std::move(gateDownMat),
            nullptr,
            streamLayer};
  }

  NemoLayer loadBlock(size_t b) {
    const auto &spec = kNemoGgufBlocks[b];
    const std::string p = "blk." + std::to_string(b) + ".";
    NemoLayer layer;
    auto &m = layer.mixer.emplace();
    m.reader = reader(target_, p + "hc_attn_read.weight", p + "attn_norm.weight");
    m.writer = writer(target_, p + "hc_attn_write.weight", p + "hc_attn_mix.weight");
    if (spec.sparse) m.attention = sparse(target_, p);
    else m.attention = delta(target_, p);
    if (spec.dense || spec.moe) {
      auto &ffn = layer.ffn.emplace();
      ffn.reader = reader(target_, p + "hc_ffn_read.weight", p + "ffn_norm.weight");
      ffn.writer = writer(target_, p + "hc_ffn_write.weight", p + "hc_ffn_mix.weight");
      if (spec.dense) {
        ffn.up = trunkMatrix(target_, p + "ffn_up.weight", 12288u, WIDE_WIDTH);
        ffn.down = trunkMatrix(target_, p + "ffn_down.weight", WIDE_WIDTH, 12288u);
      } else {
        ffn.up = trunkMatrix(target_, p + "ffn_up_shexp.weight", LATENT_HIDDEN, WIDE_WIDTH);
        ffn.down = trunkMatrix(target_, p + "ffn_down_shexp.weight", WIDE_WIDTH, LATENT_HIDDEN);
        ffn.shortcut = NemoShortcut{reader(target_, p + "hc_moe_read.weight", p + "ffn_pre_exp_norm.weight"),
                                    latent(target_, p)};
      }
    }
    return layer;
  }
};

} // namespace

NemoGgufResult loadNemoGguf(const GgufFile &target, const GgufFile *mtp, WeightImages *storage, MetalBackend *backend,
                            bool quantizeTrunk, std::vector<std::vector<LatentExpertSource>> *streamSources,
                            bool skipPredictor) {
  return GgufLoader(target, mtp, storage, backend, quantizeTrunk, streamSources).load(skipPredictor);
}

ops::PixtralWeights loadNemoGgufVision(const GgufFile &visionFile, WeightImages *storage) {
  return GgufLoader::loadVision(visionFile, storage);
}

} // namespace splash::model
