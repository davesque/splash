#include "model/NemoChonkInternal.hpp"

#include "model/NemoChonk.hpp"
#include "model/WeightStore.hpp"

#include <array>
#include <cstring>
#include <span>
#include <string>
#include <vector>

namespace splash::model {
namespace {

using metal::MetalBackend;
using metal::MetalBuffer;
using ops::TextMatrix;

// Inspection and loading walk the same tensor manifest. Only the latter
// allocates Metal buffers and reads payloads.
class SafetensorsLoader final {
public:
  SafetensorsLoader(const SafetensorsCheckpoint &source, WeightImages *storage, MetalBackend *backend,
                    bool quantizeTrunk, std::vector<std::vector<LatentExpertSource>> *streamSources)
      : source_(source), storage_(storage), backend_(backend), quantizeTrunk_(quantizeTrunk),
        streamSources_(streamSources) {}

  ops::PixtralWeights vision() const {
    ops::PixtralWeights result;
    constexpr uint32_t width = ops::Pixtral::hidden, ff = ops::Pixtral::intermediate;
    result.patches = tensor("vision_encoder.patch_conv.weight", {width, 3, 14, 14});
    result.inputNorm = tensor("vision_encoder.ln_pre.weight", {width});
    for (size_t i = 0; i < result.blocks.size(); ++i) {
      const auto p = "vision_encoder.transformer.layers." + std::to_string(i) + ".";
      auto attention = [&](const char *name) { return tensor(p + "attention." + name + ".weight", {width, width}); };
      result.blocks[i] = {tensor(p + "attention_norm.weight", {width}),
                          attention("wq"), attention("wk"), attention("wv"), attention("wo"),
                          tensor(p + "ffn_norm.weight", {width}),
                          tensor(p + "feed_forward.w1.weight", {ff, width}),
                          tensor(p + "feed_forward.w3.weight", {ff, width}),
                          tensor(p + "feed_forward.w2.weight", {width, ff})};
    }
    result.mergerNorm = tensor("pre_mm_projector_norm.weight", {width});
    result.merge = tensor("patch_merger.merging_layer.weight", {width, width * 4});
    result.adaptIn = tensor("vision_language_adapter.w_in.weight", {WIDE_WIDTH, width});
    result.adaptOut = tensor("vision_language_adapter.w_out.weight", {WIDE_WIDTH, WIDE_WIDTH});
    source_.checkUnchanged();
    return result;
  }

  NemoWeights load(bool skipPredictor) const {
    NemoWeights result;
    result.embedding = trunkMatrix("tok_embeddings", NemoChonk::vocabulary, WIDE_WIDTH);
    for (size_t i = 0; i < kNemoLayers.size(); ++i) {
      if (kNemoLayers[i] == 'E') continue;
      result.layers.push_back(loadLayer(i));
    }
    result.readout = reader("wide_residual_readout.", "norm.");
    result.output = trunkMatrix("output", NemoChonk::vocabulary, WIDE_WIDTH);
    if (!skipPredictor) {
      const std::string p = "mtp_layers.0.";
      auto norm = [&](const std::string &name) { return tensor(name + ".weight", {WIDE_WIDTH}); };
      result.predictor = {norm("mtp_norm_e"), norm("mtp_norm_h"), trunkMatrix("mtp_linear", WIDE_WIDTH, 2 * WIDE_WIDTH),
                          norm(p + "attention_norm"), norm(p + "shortcut_moe_pre_norm"), norm(p + "ffn_norm"),
                          norm("mtp_norm"), sparse(p + "attention."),
                          trunkMatrix(p + "shared_experts.w1", LATENT_HIDDEN, WIDE_WIDTH),
                          trunkMatrix(p + "shared_experts.w2", WIDE_WIDTH, LATENT_HIDDEN), latent(p)};
    }
    source_.checkUnchanged();
    return result;
  }

private:
  const SafetensorsCheckpoint &source_;
  WeightImages *storage_;
  MetalBackend *backend_;
  bool quantizeTrunk_;
  std::vector<std::vector<LatentExpertSource>> *streamSources_;

  const SourceTensor &require(const std::string &name, const std::vector<uint64_t> &shape, const char *type) const {
    const auto &t = source_.require(name);
    if (t.dtype != type || t.shape != shape) throw WeightStoreError("unexpected type or shape for " + name);
    return t;
  }

  MetalBuffer tensor(const std::string &name, const std::vector<uint64_t> &shape, const char *type = "BF16") const {
    const auto &t = require(name, shape, type);
    if (!storage_) return {};
    return storage_->loadBuffer(name, t.bytes, [&t](std::span<uint8_t> bytes, const MetalBuffer &) {
      t.read(0, bytes);
      t.file->checkUnchanged();
    });
  }

  TextMatrix matrix(const std::string &name, uint32_t out, uint32_t in) const {
    return {tensor(name + ".weight", {out, in}), out, in};
  }

  TextMatrix quantizeQ8Parts(const std::string &label, std::span<const SourceTensor *const> parts, uint32_t totalRows,
                             uint32_t in) const {
    if (!storage_) return {{}, totalRows, in};
    const uint64_t codeBytes = uint64_t{totalRows} * in;
    const uint64_t scaleBytes = uint64_t{totalRows} * (in / 32u) * 2u;
    std::vector<const SourceTensor *> list(parts.begin(), parts.end());
    auto combined = storage_->loadBuffer(
        label, codeBytes + scaleBytes,
        [list = std::move(list), totalRows, in, codeBytes, &source = source_](std::span<uint8_t> data,
                                                                               const MetalBuffer &) {
          std::vector<uint16_t> raw(uint64_t{totalRows} * in, 0u);
          uint64_t offBytes = 0;
          for (const auto *part : list) {
            part->read(0, {reinterpret_cast<uint8_t *>(raw.data()) + offBytes, part->bytes});
            offBytes += part->bytes;
          }
          source.checkUnchanged();
          auto *codes = reinterpret_cast<int8_t *>(data.data());
          auto *scales = reinterpret_cast<uint16_t *>(data.data() + codeBytes);
          const uint32_t blocks = in / 32u;
          parallelRows(totalRows, 1u, [&](uint64_t rBegin, uint64_t rEnd) {
            for (uint64_t r = rBegin; r < rEnd; ++r)
              quantizeBf16RowToSplitQ8(raw.data() + r * in, codes + r * in, scales + r * blocks, in);
          });
        });
    return {backend_->view(combined, 0, codeBytes), totalRows, in, backend_->view(combined, codeBytes, scaleBytes)};
  }

  TextMatrix trunkMatrix(const std::string &name, uint32_t out, uint32_t in) const {
    if (!quantizeTrunk_) return matrix(name, out, in);
    const auto *t = &require(name + ".weight", {out, in}, "BF16");
    const std::array<const SourceTensor *, 1> parts{t};
    return quantizeQ8Parts(name + ".q8", parts, out, in);
  }

  ops::WideReader reader(const std::string &p, const std::string &norm) const {
    return {tensor(p + "read_logit", {3}), tensor(norm + "weight", {WIDE_WIDTH})};
  }

  ops::WideWriter writer(const std::string &p) const {
    return {tensor(p + "write_logit", {3}), tensor(p + "discount.retention_logit", {3})};
  }

  MetalBuffer concatBf16(const std::string &label, std::span<const SourceTensor *const> parts,
                         uint64_t paddedBytes = 0) const {
    if (!storage_) return {};
    uint64_t total = 0;
    for (const auto *part : parts) total += part->bytes;
    const uint64_t allocBytes = paddedBytes ? paddedBytes : total;
    std::vector<const SourceTensor *> list(parts.begin(), parts.end());
    return storage_->loadBuffer(label, allocBytes, [list = std::move(list), &source = source_](std::span<uint8_t> data,
                                                                                               const MetalBuffer &) {
      uint64_t off = 0;
      for (const auto *part : list) {
        part->read(0, data.subspan(off, part->bytes));
        off += part->bytes;
      }
      if (off < data.size()) std::memset(data.data() + off, 0, data.size() - off);
      source.checkUnchanged();
    });
  }

  NemoDelta delta(const std::string &p) const {
    NemoDelta result;
    std::array<const SourceTensor *, 6> parts{};
    for (uint32_t j = 0; j < 3; ++j) {
      const auto width = ops::DeltaProduct::widths[j];
      const char key = "qkv"[j];
      parts[j] = &require(p + "w" + key + ".weight", {width, WIDE_WIDTH}, "BF16");
      result.weights.convolution[j] = tensor(p + key + "_conv1d.weight", {width, GDP_TAPS});
    }
    parts[3] = &require(p + "wo_gate.weight", {GDP_OUTPUT, WIDE_WIDTH}, "BF16");
    parts[4] = &require(p + "w_beta.weight", {GDP_HEADS * GDP_STEPS, WIDE_WIDTH}, "BF16");
    parts[5] = &require(p + "w_decay.weight", {GDP_HEADS, WIDE_WIDTH}, "BF16");
    if (quantizeTrunk_) {
      result.input = quantizeQ8Parts(p + "in_proj.q8", parts, GDP_PACKED_WIDTH, WIDE_WIDTH);
    } else {
      result.input = {concatBf16(p + "in_proj.weight", parts, uint64_t{GDP_PACKED_WIDTH} * WIDE_WIDTH * 2u),
                      GDP_PACKED_WIDTH, WIDE_WIDTH};
    }
    result.weights.logA = tensor(p + "decay.A_log", {GDP_HEADS});
    result.weights.bias = tensor(p + "decay.dt_bias", {GDP_HEADS});
    result.weights.norm = tensor(p + "o_norm.weight", {GDP_OUTPUT});
    result.output = trunkMatrix(p + "wo", WIDE_WIDTH, GDP_OUTPUT);
    return result;
  }

  ops::SparseWeights sparse(const std::string &p) const {
    const auto ix = p + "indexer.";
    constexpr uint32_t query = SPARSE_QUERY_HEADS * SPARSE_MQA_WIDTH;
    constexpr uint32_t kvikOut = SPARSE_MQA_WIDTH * 2u + SPARSE_INDEX_WIDTH;
    const auto *tq = &require(p + "wq.weight", {query, WIDE_WIDTH}, "BF16");
    const auto *tk = &require(p + "wk.weight", {SPARSE_MQA_WIDTH, WIDE_WIDTH}, "BF16");
    const auto *tv = &require(p + "wv.weight", {SPARSE_MQA_WIDTH, WIDE_WIDTH}, "BF16");
    const auto *tik = &require(ix + "wk.weight", {SPARSE_INDEX_WIDTH, WIDE_WIDTH}, "BF16");
    const auto *th = &require(ix + "weights_proj.weight", {SPARSE_INDEX_HEADS, WIDE_WIDTH}, "BF16");
    const std::array<const SourceTensor *, 3> kvikParts{tk, tv, tik};
    TextMatrix qMat, kMat, vMat, ikMat, headsMat, kvik, qHeadsMat{};
    if (quantizeTrunk_) {
      kvik = quantizeQ8Parts(p + "kv_ik.q8", kvikParts, kvikOut, WIDE_WIDTH);
      kMat = sliceQ8Matrix(backend_, kvik, 0u, SPARSE_MQA_WIDTH);
      vMat = sliceQ8Matrix(backend_, kvik, SPARSE_MQA_WIDTH, SPARSE_MQA_WIDTH);
      ikMat = sliceQ8Matrix(backend_, kvik, SPARSE_MQA_WIDTH * 2u, SPARSE_INDEX_WIDTH);
      qMat = trunkMatrix(p + "wq", query, WIDE_WIDTH);
      headsMat = matrix(ix + "weights_proj", SPARSE_INDEX_HEADS, WIDE_WIDTH);
    } else {
      auto kvikBuf = concatBf16(p + "kv_ik.weight", kvikParts);
      const std::array<const SourceTensor *, 2> qhParts{tq, th};
      auto qhBuf = concatBf16(p + "q_heads.weight", qhParts);
      qMat = sliceBf16Matrix(backend_, qhBuf, 0u, query, WIDE_WIDTH);
      headsMat = sliceBf16Matrix(backend_, qhBuf, query, SPARSE_INDEX_HEADS, WIDE_WIDTH);
      qHeadsMat = {qhBuf, query + SPARSE_INDEX_HEADS, WIDE_WIDTH};
      kMat = sliceBf16Matrix(backend_, kvikBuf, 0u, SPARSE_MQA_WIDTH, WIDE_WIDTH);
      vMat = sliceBf16Matrix(backend_, kvikBuf, SPARSE_MQA_WIDTH, SPARSE_MQA_WIDTH, WIDE_WIDTH);
      ikMat = sliceBf16Matrix(backend_, kvikBuf, SPARSE_MQA_WIDTH * 2u, SPARSE_INDEX_WIDTH, WIDE_WIDTH);
      kvik = {kvikBuf, kvikOut, WIDE_WIDTH};
    }
    return {std::move(qMat),
            std::move(kMat),
            std::move(vMat),
            trunkMatrix(p + "wo", WIDE_WIDTH, query),
            trunkMatrix(ix + "wq_b", SPARSE_INDEX_HEADS * SPARSE_INDEX_WIDTH, WIDE_WIDTH),
            std::move(ikMat),
            std::move(headsMat),
            tensor(ix + "q_input_norm.weight", {WIDE_WIDTH}),
            tensor(ix + "q_input_norm.bias", {WIDE_WIDTH}),
            tensor(ix + "k_norm.weight", {SPARSE_INDEX_WIDTH}),
            tensor(ix + "k_norm.bias", {SPARSE_INDEX_WIDTH}),
            std::move(kvik),
            std::move(qHeadsMat)};
  }

  ops::ExpertMatrix experts(const std::string &p, const std::string &name, uint32_t out, uint32_t in) const {
    auto bank = [&](const char *suffix, uint32_t columns) {
      std::vector<const SourceTensor *> tensors;
      for (uint32_t i = 0; i < LATENT_EXPERTS; ++i) {
        const auto key = p + "experts." + std::to_string(i) + "." + name + suffix;
        tensors.push_back(&require(key, {out, columns}, "U8"));
      }
      if (!storage_) return MetalBuffer{};
      const uint64_t bytes = uint64_t{out} * columns;
      return storage_->loadBuffer(p + name + suffix, bytes * LATENT_EXPERTS,
          [tensors = std::move(tensors), bytes, &source = source_](std::span<uint8_t> data, const MetalBuffer &) {
            for (const auto *tensor : tensors) {
              tensor->read(0, data.first(bytes));
              data = data.subspan(bytes);
            }
            source.checkUnchanged();
          });
    };
    return {bank(".weight", in / 2), bank(".weight_scale", in / 32)};
  }

  uint32_t collectStreamedExperts(const std::string &p) const {
    std::vector<LatentExpertSource> layerSources;
    layerSources.reserve(LATENT_EXPERTS);
    for (uint32_t i = 0; i < LATENT_EXPERTS; ++i) {
      const auto ep = p + "experts." + std::to_string(i) + ".";
      layerSources.push_back({&require(ep + "w1.weight", {LATENT_HIDDEN, LATENT_WIDTH / 2}, "U8"),
                              &require(ep + "w1.weight_scale", {LATENT_HIDDEN, LATENT_WIDTH / 32}, "U8"),
                              &require(ep + "w2.weight", {LATENT_WIDTH, LATENT_HIDDEN / 2}, "U8"),
                              &require(ep + "w2.weight_scale", {LATENT_WIDTH, LATENT_HIDDEN / 32}, "U8")});
    }
    const uint32_t index = static_cast<uint32_t>(streamSources_->size());
    streamSources_->push_back(std::move(layerSources));
    return index;
  }

  ops::LatentWeights latent(const std::string &p) const {
    ops::ExpertMatrix w1{}, w2{};
    uint32_t streamLayer = 0;
    if (streamSources_) {
      streamLayer = collectStreamedExperts(p);
    } else {
      w1 = experts(p, "w1", LATENT_HIDDEN, LATENT_WIDTH);
      w2 = experts(p, "w2", LATENT_WIDTH, LATENT_HIDDEN);
    }
    TextMatrix gateMat, downMat, gateDownMat{};
    if (quantizeTrunk_) {
      // Keep router gate in exact BF16 while quantizing routed down/up to Q8_0.
      gateMat = matrix(p + "gate", LATENT_EXPERTS, WIDE_WIDTH);
      downMat = trunkMatrix(p + "routed_expert_down_proj", LATENT_WIDTH, WIDE_WIDTH);
    } else {
      const auto *tg = &require(p + "gate.weight", {LATENT_EXPERTS, WIDE_WIDTH}, "BF16");
      const auto *td = &require(p + "routed_expert_down_proj.weight", {LATENT_WIDTH, WIDE_WIDTH}, "BF16");
      const std::array<const SourceTensor *, 2> gdParts{tg, td};
      auto gdBuf = concatBf16(p + "gate_down.weight", gdParts);
      gateMat = sliceBf16Matrix(backend_, gdBuf, 0u, LATENT_EXPERTS, WIDE_WIDTH);
      downMat = sliceBf16Matrix(backend_, gdBuf, LATENT_EXPERTS, LATENT_WIDTH, WIDE_WIDTH);
      gateDownMat = {gdBuf, LATENT_EXPERTS + LATENT_WIDTH, WIDE_WIDTH};
    }
    return {std::move(gateMat),
            std::move(downMat),
            trunkMatrix(p + "routed_expert_up_proj", WIDE_WIDTH, LATENT_WIDTH),
            tensor(p + "router_biases", {LATENT_EXPERTS}, "F32"),
            tensor(p + "routed_expert_norm.weight", {LATENT_WIDTH}),
            std::move(w1),
            std::move(w2),
            std::move(gateDownMat),
            nullptr,
            streamLayer};
  }

  NemoLayer loadLayer(size_t i) const {
    const std::string p = "layers." + std::to_string(i) + ".";
    NemoLayer layer;
    if (kNemoLayers[i] != '-') {
      auto &m = layer.mixer.emplace();
      m.reader = reader(p + "attention_connection.reader.", p + "attention_norm.");
      m.writer = writer(p + "attention_connection.writer.");
      if (kNemoLayers[i] == 'M') m.attention = delta(p + "attention.");
      else m.attention = sparse(p + "attention.");
    }
    const bool routed = i + 1 < kNemoLayers.size() && kNemoLayers[i + 1] == 'E';
    if (kNemoLayers[i] == '-' || routed) {
      auto &ffn = layer.ffn.emplace();
      ffn.reader = reader(p + "ffn_connection.reader.", p + "ffn_norm.");
      ffn.writer = writer(p + "ffn_connection.writer.");
      const auto f = p + (routed ? "shared_experts." : "ffn.ffn.");
      const uint32_t hidden = routed ? LATENT_HIDDEN : 12288;
      ffn.up = trunkMatrix(f + "w1", hidden, WIDE_WIDTH);
      ffn.down = trunkMatrix(f + "w2", WIDE_WIDTH, hidden);
      if (routed)
        ffn.shortcut = NemoShortcut{reader(p + "shortcut_moe_reader.", p + "shortcut_moe_pre_norm."), latent(p)};
    }
    return layer;
  }
};

} // namespace

NemoWeights loadNemoSafetensors(const SafetensorsCheckpoint &source, WeightImages *storage, MetalBackend *backend,
                                bool quantizeTrunk, std::vector<std::vector<LatentExpertSource>> *streamSources,
                                bool skipPredictor) {
  return SafetensorsLoader(source, storage, backend, quantizeTrunk, streamSources).load(skipPredictor);
}

ops::PixtralWeights loadNemoSafetensorsVision(const SafetensorsCheckpoint &source, WeightImages *storage) {
  return SafetensorsLoader(source, storage, nullptr, false, nullptr).vision();
}

} // namespace splash::model
