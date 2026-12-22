#include "model/NemoChonk.hpp"
#include "model/NemoChonkInternal.hpp"

#include "metal/abi/DraftAttention.h"
#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/Sampling.h"
#include "model/DFlashDraft.hpp"
#include "model/DraftCheckpoint.hpp"
#include "model/GgufFile.hpp"
#include "model/GgufPreparation.hpp"
#include "model/GgufTarget.hpp"
#include "model/LatentExpertStore.hpp"
#include "model/Model.hpp"
#include "model/ModelPools.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/WeightImages.hpp"
#include "ops/DraftAttention.hpp"
#include "ops/DraftSelector.hpp"
#include "ops/Embedding.hpp"
#include "ops/ExecutionPlans.hpp"
#include "ops/HybridText.hpp"
#include "ops/Pixtral.hpp"
#include "ops/RoPE.hpp"
#include "ops/RowCopy.hpp"
#include "ops/SparseSelect.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <optional>
#include <string>
#include <thread>
#include <variant>
#include <vector>

namespace splash::model {
namespace {

using metal::CommandGraph;
using metal::MetalBackend;
using metal::MetalBuffer;
using ops::TextMatrix;

using Delta = NemoDelta;
using Mixer = NemoMixer;
using Shortcut = NemoShortcut;
using FeedForward = NemoFeedForward;
using Layer = NemoLayer;
using Weights = NemoWeights;
constexpr auto kLayers = kNemoLayers;
constexpr auto &kGgufBlocks = kNemoGgufBlocks;

void checkParameters(const std::filesystem::path &directory, bool vision) {
  @autoreleasepool {
    NSData *data = [NSData dataWithContentsOfFile:@((directory / "params.json").c_str())];
    id root = data ? [NSJSONSerialization JSONObjectWithData:data options:0 error:nil] : nil;
    if (![root isKindOfClass:NSDictionary.class]) throw WeightStoreError("invalid Nano params.json");
    auto section = [&](NSString *key) -> NSDictionary * {
      if (![root[key] isKindOfClass:NSDictionary.class]) throw WeightStoreError("missing Nano configuration");
      return root[key];
    };
    if (vision) {
      NSDictionary *v = section(@"vision_encoder");
      if (![v[@"image_token_id"] isEqual:@10] || ![v[@"image_break_token_id"] isEqual:@12] ||
          ![v[@"image_end_token_id"] isEqual:@13] || ![v[@"patch_size"] isEqual:@(ops::Pixtral::patch)] ||
          ![v[@"hidden_size"] isEqual:@(ops::Pixtral::hidden)] || ![v[@"num_hidden_layers"] isEqual:@30] ||
          ![v[@"num_attention_heads"] isEqual:@16] || ![v[@"intermediate_size"] isEqual:@(ops::Pixtral::intermediate)] ||
          ![v[@"max_image_size"] isEqual:@1540] || ![v[@"mm_projector_id"] isEqual:@"patch_merge"] ||
          ![v[@"spatial_merge_size"] isEqual:@2] || ![v[@"rope_theta"] isEqual:@10000] ||
          ![v[@"add_pre_mm_projector_layer_norm"] isEqual:@YES] || ![v[@"adapter_bias"] isEqual:@NO] ||
          ![v[@"projector_gelu_tanh_approximate"] isEqual:@YES])
        throw WeightStoreError("unsupported Pixtral configuration");
    }
    NSDictionary *index = section(@"dsa"), *delta = section(@"gdp"), *moe = section(@"moe");
    NSDictionary *mtp = section(@"mtp");
    id mtpIndex = mtp[@"dsa"];
    if (![mtpIndex isKindOfClass:NSDictionary.class] || ![mtp[@"n_layers"] isEqual:@1] ||
        ![mtp[@"depth"] isEqual:@(NemoChonk::predictionDepth)] || ![mtp[@"is_moe"] isEqual:@YES] ||
        ![mtp[@"norm_strategy"] isEqual:@"megatron"] || ![mtp[@"target_activation_layers"] isEqual:@"-1"] ||
        ![mtp[@"shortcut_moe"] isEqual:@YES] || ![mtp[@"nope"] isEqual:@"nope"] ||
        ![mtpIndex[@"fp8_kv_cache"] isEqual:@NO] || ![mtpIndex[@"fp8_indexer"] isEqual:@YES] ||
        ![mtpIndex[@"topk"] isEqual:@(SPARSE_KEYS)] || ![mtpIndex[@"head_dim"] isEqual:@(SPARSE_INDEX_WIDTH)] ||
        ![mtpIndex[@"n_heads"] isEqual:@(SPARSE_INDEX_HEADS)] || ![mtpIndex[@"norm_eps"] isEqual:@1e-6])
      throw WeightStoreError("unsupported Nano predictor configuration");
    if (![root[@"dim"] isEqual:@(WIDE_WIDTH)] || ![root[@"vocab_size"] isEqual:@(NemoChonk::vocabulary)] ||
        ![root[@"n_layers"] isEqual:@(kLayers.size())] || ![root[@"hybrid_layer_pattern"] isEqual:@(kLayers.data())] ||
        ![root[@"max_position_embeddings"] isEqual:@(NemoChonk::maximumContext)] ||
        ![root[@"head_dim"] isEqual:@(SPARSE_MQA_WIDTH)] || ![root[@"n_heads"] isEqual:@(SPARSE_QUERY_HEADS)] ||
        ![root[@"n_kv_heads"] isEqual:@1] || ![root[@"nope"] isEqual:@"nope"] ||
        ![root[@"norm_eps"] isEqual:@1e-5] || ![root[@"squared_relu_tanh_clamp_scale"] isEqual:@16] ||
        ![index[@"topk"] isEqual:@(SPARSE_KEYS)] || ![index[@"n_heads"] isEqual:@(SPARSE_INDEX_HEADS)] ||
        ![index[@"head_dim"] isEqual:@(SPARSE_INDEX_WIDTH)] || ![index[@"norm_eps"] isEqual:@1e-6] ||
        ![index[@"fp8_indexer"] isEqual:@YES] || ![index[@"fp8_kv_cache"] isEqual:@YES] ||
        ![delta[@"num_householder"] isEqual:@(GDP_STEPS)] || ![delta[@"conv_kernel_size"] isEqual:@(GDP_TAPS)] ||
        ![delta[@"n_qk_heads"] isEqual:@(GDP_HEADS)] || ![delta[@"n_v_heads"] isEqual:@(GDP_HEADS)] ||
        ![delta[@"qk_head_dim"] isEqual:@(GDP_KEY)] || ![delta[@"v_head_dim"] isEqual:@(GDP_VALUE)] ||
        ![moe[@"num_experts"] isEqual:@(LATENT_EXPERTS)] || ![moe[@"num_experts_per_tok"] isEqual:@(LATENT_ROUTES)] ||
        ![moe[@"expert_latent_dim"] isEqual:@(LATENT_WIDTH)] || ![moe[@"expert_hidden_dim"] isEqual:@(LATENT_HIDDEN)] ||
        ![moe[@"routed_scale"] isEqual:@3.16] || ![moe[@"shortcut_moe_pos1"] isEqual:@YES])
      throw WeightStoreError("unsupported Nano checkpoint geometry");
  }
}

MetalBuffer shared(MetalBackend &backend, uint64_t bytes, std::string_view label) {
  return backend.allocateBuffer(bytes, metal::BufferStorage::Shared, label);
}

// Coordinates idle release/restore across trunk WeightImages and streamed experts.
class NemoWeightMemory final : public WeightMemory {
public:
  NemoWeightMemory(WeightImages &storage, std::shared_ptr<LatentExpertStore> store) noexcept
      : storage_(storage), store_(std::move(store)) {}

  [[nodiscard]] bool released() const noexcept override {
    return storage_.released() || (store_ && store_->released());
  }
  void release() override {
    if (store_) store_->release();
    storage_.release();
  }
  [[nodiscard]] bool restore(const metal::AllocationAdmission &admit) override {
    if (storage_.released() || storage_.writing()) {
      if (!storage_.restore(admit)) return false;
    }
    if (store_ && store_->released()) return store_->restore(admit);
    return true;
  }
  [[nodiscard]] bool writing() const noexcept override { return storage_.writing(); }
  void setCompletionNotifier(std::function<void()> notifier) override {
    storage_.setCompletionNotifier(std::move(notifier));
  }

private:
  WeightImages &storage_;
  std::shared_ptr<LatentExpertStore> store_;
};

struct NemoDraftConfig final {
  DFlashDraftLayout layout;
  uint32_t maskToken = 0;
  bool blockReadoutTaps = false;
};

NemoDraftConfig readDraftConfig(const std::filesystem::path &configPath) {
  @autoreleasepool {
    NSData *data = [NSData dataWithContentsOfFile:@(configPath.c_str())];
    id parsed = data ? [NSJSONSerialization JSONObjectWithData:data options:0 error:nil] : nil;
    if (![parsed isKindOfClass:NSDictionary.class])
      throw std::invalid_argument("invalid DFlash2 draft config.json");
    NSDictionary *d = parsed;
    auto reqObj = [](NSDictionary *dict, NSString *key, const char *label) -> NSDictionary * {
      id v = dict[key];
      if (![v isKindOfClass:NSDictionary.class])
        throw std::invalid_argument(std::string("missing or invalid ") + label);
      return v;
    };
    auto reqArr = [](NSDictionary *dict, NSString *key, const char *label) -> NSArray * {
      id v = dict[key];
      if (![v isKindOfClass:NSArray.class])
        throw std::invalid_argument(std::string("missing or invalid ") + label);
      return v;
    };
    auto reqWhole = [](id v, const char *label) -> uint32_t {
      if (![v isKindOfClass:NSNumber.class] || CFGetTypeID((__bridge CFTypeRef)v) == CFBooleanGetTypeID())
        throw std::invalid_argument(std::string("invalid integer ") + label);
      const double x = [v doubleValue];
      if (!std::isfinite(x) || x < 0 || x != std::floor(x) || x > UINT32_MAX)
        throw std::invalid_argument(std::string("out-of-range integer ") + label);
      return static_cast<uint32_t>(x);
    };
    auto reqBool = [](NSDictionary *dict, NSString *key, const char *label) -> bool {
      id v = dict[key];
      if (![v isKindOfClass:NSNumber.class] || CFGetTypeID((__bridge CFTypeRef)v) != CFBooleanGetTypeID())
        throw std::invalid_argument(std::string("missing or invalid boolean ") + label);
      return [v boolValue];
    };
    auto checkOptBool = [&](NSDictionary *dict, NSString *key, bool want, const char *label) {
      id v = dict[key];
      if (!v || v == [NSNull null]) return;
      if (reqBool(dict, key, label) != want) throw std::invalid_argument(std::string("unsupported ") + label);
    };

    NSArray *arch = reqArr(d, @"architectures", "draft architectures");
    if (arch.count != 1 || ![arch[0] isEqual:@"DFlash2DraftModel"])
      throw std::invalid_argument("draft is not a DFlash2DraftModel");
    const uint32_t slidingWindow = reqWhole(d[@"sliding_window"], "draft sliding_window");
    if (reqWhole(d[@"hidden_size"], "draft hidden_size") != WIDE_WIDTH ||
        reqWhole(d[@"vocab_size"], "draft vocab_size") != NemoChonk::vocabulary ||
        reqWhole(d[@"head_dim"], "draft head_dim") != SPLASH_DRAFT_HEAD_DIMENSION ||
        (slidingWindow != ExecutionLimits::draftContextTokens && slidingWindow != 4096u))
      throw std::invalid_argument("draft geometry does not match NemoChonk");
    if (![d[@"hidden_act"] isEqual:@"silu"] || reqBool(d, @"attention_bias", "draft attention_bias") ||
        reqBool(d, @"tie_word_embeddings", "draft tie_word_embeddings"))
      throw std::invalid_argument("unsupported draft activation, bias, or embedding tying");
    id epsObj = d[@"rms_norm_eps"];
    if (![epsObj isKindOfClass:NSNumber.class] || std::fabs([epsObj doubleValue] - SPLASH_RMS_EPSILON) > 1e-12)
      throw std::invalid_argument("draft rms_norm_eps must be 1e-6");
    checkOptBool(d, @"attention_sink_bias", false, "draft attention_sink_bias");
    checkOptBool(d, @"use_gemma_norm", false, "draft use_gemma_norm");
    checkOptBool(d, @"has_embed_tokens", false, "draft has_embed_tokens");
    checkOptBool(d, @"rope_is_neox_style", true, "draft rope_is_neox_style");
    checkOptBool(d, @"is_neox_style", true, "draft is_neox_style");
    if (d[@"draft_vocab_size"] && d[@"draft_vocab_size"] != [NSNull null] &&
        reqWhole(d[@"draft_vocab_size"], "draft_vocab_size") != NemoChonk::vocabulary)
      throw std::invalid_argument("draft_vocab_size must match NemoChonk vocabulary");
    std::optional<uint32_t> numTargetLayers;
    if (d[@"num_target_layers"] && d[@"num_target_layers"] != [NSNull null]) {
      numTargetLayers = reqWhole(d[@"num_target_layers"], "num_target_layers");
      if (*numTargetLayers != kLayers.size() && *numTargetLayers != kGgufBlocks.size())
        throw std::invalid_argument("draft num_target_layers must be 72 or 40 for NemoChonk");
    }

    NSDictionary *rope = reqObj(d, @"rope_parameters", "draft rope_parameters");
    if (![rope[@"rope_type"] isEqual:@"default"])
      throw std::invalid_argument("draft rope_parameters.rope_type must be default");
    id thetaObj = rope[@"rope_theta"];
    if (![thetaObj isKindOfClass:NSNumber.class] || !std::isfinite([thetaObj doubleValue]) ||
        [thetaObj doubleValue] <= 0.0)
      throw std::invalid_argument("draft rope_theta must be positive");
    const float theta = [thetaObj floatValue];
    checkOptBool(rope, @"use_fope", false, "draft rope_parameters.use_fope");

    NSDictionary *fc = reqObj(d, @"dflash_config", "draft dflash_config");
    if (fc[@"num_target_layers"] && fc[@"num_target_layers"] != [NSNull null]) {
      const uint32_t fcLayers = reqWhole(fc[@"num_target_layers"], "dflash_config.num_target_layers");
      if ((fcLayers != kLayers.size() && fcLayers != kGgufBlocks.size()) ||
          (numTargetLayers && *numTargetLayers != fcLayers))
        throw std::invalid_argument("dflash_config.num_target_layers must be 72 or 40 for NemoChonk");
      numTargetLayers = fcLayers;
    }
    checkOptBool(fc, @"attention_sink_bias", false, "dflash_config.attention_sink_bias");
    if (fc[@"attention_mode"] && fc[@"attention_mode"] != [NSNull null] && ![fc[@"attention_mode"] isEqual:@"gqa"])
      throw std::invalid_argument("dflash_config.attention_mode must be gqa");
    const uint32_t blockSize = reqWhole(fc[@"block_size"], "dflash_config.block_size");
    const uint32_t convTaps = reqWhole(fc[@"conv_kernel_size"], "dflash_config.conv_kernel_size");
    const uint32_t selectorTopK = reqWhole(fc[@"selector_top_k"], "dflash_config.selector_top_k");
    if ((blockSize != SPLASH_DRAFT_QUERY_ROWS && blockSize != SPLASH_TARGET_VERIFY_ROWS) ||
        reqWhole(fc[@"conv_group_size"], "dflash_config.conv_group_size") != SPLASH_DRAFT_CONVOLUTION_GROUP ||
        (convTaps != 2u && convTaps != 4u) ||
        reqWhole(fc[@"selector_rank"], "dflash_config.selector_rank") != SPLASH_DRAFT_SELECTOR_RANK ||
        (selectorTopK != SPLASH_DRAFT_CANDIDATES && selectorTopK != 32u))
      throw std::invalid_argument("unsupported dflash_config geometry");
    bool tapModeBlockReadout = false;
    if (fc[@"tap_mode"] && fc[@"tap_mode"] != [NSNull null]) {
      if ([fc[@"tap_mode"] isEqual:@"block_readout"]) tapModeBlockReadout = true;
      else throw std::invalid_argument("unsupported dflash_config.tap_mode");
    }
    const uint32_t maskToken = reqWhole(fc[@"mask_token_id"], "dflash_config.mask_token_id");
    if (maskToken >= NemoChonk::vocabulary)
      throw std::invalid_argument("dflash_config.mask_token_id exceeds vocabulary");

    NSArray *ids = reqArr(fc, @"target_layer_ids", "dflash_config.target_layer_ids");
    std::vector<uint32_t> targetLayers;
    targetLayers.reserve(ids.count);
    for (id v in ids) targetLayers.push_back(reqWhole(v, "dflash_config.target_layer_ids"));
    bool blockReadoutTaps = false;
    if (targetLayers.size() == NemoChonk::draftTapLayers.size() &&
        std::ranges::equal(targetLayers, NemoChonk::draftTapLayers) && !tapModeBlockReadout &&
        (!numTargetLayers || *numTargetLayers == kLayers.size())) {
      blockReadoutTaps = false;
    } else if (targetLayers.size() == NemoChonk::draftTapLayers.size() &&
               (tapModeBlockReadout || numTargetLayers == kGgufBlocks.size()) &&
               targetLayers.back() == kGgufBlocks.size() - 1 &&
               std::ranges::adjacent_find(targetLayers, std::ranges::greater_equal{}) == targetLayers.end()) {
      blockReadoutTaps = true;
    } else {
      throw std::invalid_argument(
          "NemoChonk DFlash2 draft target_layer_ids must be [5, 21, 39, 57, 72] or 5 ascending block_readout ids ending at 39");
    }

    const uint32_t numLayers = reqWhole(d[@"num_hidden_layers"], "draft num_hidden_layers");
    const uint32_t inter = reqWhole(d[@"intermediate_size"], "draft intermediate_size");
    NSArray *layerTypes = reqArr(d, @"layer_types", "draft layer_types");
    if (layerTypes.count != numLayers)
      throw std::invalid_argument("draft layer_types length must match num_hidden_layers");
    for (id lt in layerTypes)
      if (![lt isEqual:@"sliding_attention"] && ![lt isEqual:@"full_attention"])
        throw std::invalid_argument("draft layer_types must be sliding_attention or full_attention");

    uint32_t noRopeMask = 0;
    if (d[@"no_rope_layers"] && d[@"no_rope_layers"] != [NSNull null]) {
      NSArray *noRope = reqArr(d, @"no_rope_layers", "draft no_rope_layers");
      for (id v in noRope) {
        const uint32_t idx = reqWhole(v, "draft no_rope_layers");
        if (idx >= numLayers || idx >= 32u)
          throw std::invalid_argument("draft no_rope_layers index out of range");
        noRopeMask |= (1u << idx);
      }
    }

    const uint32_t qHeads = reqWhole(d[@"num_attention_heads"], "draft num_attention_heads");
    const uint32_t kvHeads = reqWhole(d[@"num_key_value_heads"], "draft num_key_value_heads");
    const uint32_t queryRows =
        draft_heads_compiled(qHeads, kvHeads, blockSize) ? blockSize : SPLASH_DRAFT_QUERY_ROWS;
    const DraftAttentionHeads heads{.query = qHeads,
                                    .kv = kvHeads,
                                    .causal = reqBool(d, @"is_causal", "draft is_causal"),
                                    .convTaps = convTaps,
                                    .queryRows = queryRows,
                                    .noRopeLayerMask = noRopeMask};
    return {draftLayout(WIDE_WIDTH, NemoChonk::vocabulary, numLayers, inter, theta, targetLayers, heads,
                        SPLASH_RMS_EPSILON),
            maskToken, blockReadoutTaps};
  }
}

ops::LinearScratch allocateLinearScratch(MetalBackend &backend, const ops::LinearScratchSize &size,
                                         const char *label) {
  ops::LinearScratch s{};
  auto alloc = [&](uint64_t bytes, const char *suffix) -> MetalBuffer {
    if (!bytes) return {};
    MetalBuffer buf = shared(backend, bytes, std::string(label) + " " + suffix);
    std::memset(buf.contents(), 0, bytes);
    return buf;
  };
  s.input = alloc(size.input, "input");
  s.sums = alloc(size.sums, "sums");
  s.partials = alloc(size.partials, "partials");
  s.counters = alloc(size.counters, "counters");
  s.rotated = alloc(size.rotated, "rotated");
  s.loraDown = alloc(size.loraDown, "lora-down");
  s.loraRows = alloc(size.loraRows, "lora-rows");
  return s;
}

ops::ProjectionShape af4g64Shape(uint32_t out, uint32_t in) {
  return ops::Projection(out, in,
                         ops::BlockWeights{{ops::QuantizedSegment::planes(GGUF_FMT_AF4G64, out, in, {}, {}, {})}})
      .shape();
}

} // namespace

bool NemoChonk::isResidentRoot(const std::filesystem::path &root) {
  std::error_code error;
  if (std::filesystem::is_regular_file(root / "target/params.json", error)) return true;
  const auto configPath = root / "config.json";
  if (!std::filesystem::is_regular_file(configPath, error)) return false;
  @autoreleasepool {
    NSData *data = [NSData dataWithContentsOfFile:@(configPath.c_str())];
    id parsed = data ? [NSJSONSerialization JSONObjectWithData:data options:0 error:nil] : nil;
    if (![parsed isKindOfClass:NSDictionary.class]) return false;
    if ([parsed[@"model_type"] isEqual:@"nemochonk"]) return true;
    id text = parsed[@"text_config"];
    return [text isKindOfClass:NSDictionary.class] && [text[@"model_type"] isEqual:@"nemochonk"];
  }
}

bool NemoChonk::trunkIsQ8(const std::filesystem::path &directory) {
  std::error_code error;
  if (std::filesystem::is_regular_file(directory / "params.json", error)) return false;
  try {
    const OpenGguf headers(findTargetGgufs(directory), SourceContents::Headers);
    const GgufTensor *t = headers.file().find("blk.0.ffn_up.weight");
    return t != nullptr && t->type == ggml::kQ8_0;
  } catch (...) {
    return false;
  }
}

void NemoChonk::inspect(const std::filesystem::path &directory, bool vision) {
  checkParameters(directory, vision);
  const SafetensorsCheckpoint source(directory, SourceContents::Headers);
  loadNemoSafetensors(source, nullptr);
  if (vision) loadNemoSafetensorsVision(source, nullptr);
}

void NemoChonk::inspectGguf(const std::filesystem::path &targetHeaders, bool vision,
                            std::optional<gguf::WeightModes> *weights) {
  (void)vision;
  const OpenGguf target(findTargetGgufs(targetHeaders), SourceContents::Headers);
  std::unique_ptr<OpenGguf> mtp;
  std::error_code error;
  const auto mtpPath = targetHeaders.parent_path() / "predictor/mtp.gguf";
  if (std::filesystem::is_regular_file(mtpPath, error))
    mtp = std::make_unique<OpenGguf>(std::vector<std::filesystem::path>{mtpPath}, SourceContents::Headers);
  const auto loaded = loadNemoGguf(target.file(), mtp ? &mtp->file() : nullptr, nullptr);
  if (weights) *weights = loaded.weightModes;
}

void NemoChonk::inspectVisionGguf(const std::filesystem::path &visionDirectory, SourceContents contents) {
  const auto path = visionDirectory / "mmproj.gguf";
  const OpenGguf vision(std::vector<std::filesystem::path>{path}, contents);
  loadNemoGgufVision(vision.file(), nullptr);
  if (contents == SourceContents::Files) vision.checkUnchanged();
}

void NemoChonk::inspectDraft(const std::filesystem::path &configPath) {
  static_cast<void>(readDraftConfig(configPath));
}

uint64_t NemoChonk::minimumExpertMemoryBytes() noexcept { return LatentExpertStore::minimumBytes(expertLayers); }

uint64_t NemoChonk::totalExpertMemoryBytes() noexcept { return LatentExpertStore::totalBytes(expertLayers); }

uint64_t NemoChonk::nonExpertBytes(uint32_t context, uint32_t lanes, bool quantizeTrunk, bool externalDraft,
                                   bool vision) {
  if (!lanes || lanes > maximumLanes)
    throw std::invalid_argument("invalid NemoChonk lane count");
  const uint64_t base = (quantizeTrunk ? (6272ULL << 20) : (11520ULL << 20)) + (vision ? (1408ULL << 20) : 0ULL);
  const uint64_t scoresBytes = uint64_t{64} * context * 4;
  // HybridText falls back to a standalone scores_ allocation when scores_ cannot
  // fit past the sparse attention views inside expertHidden_ (~150 MiB at 4096 rows).
  const uint64_t longContextScratch = scoresBytes > (150ULL << 20) ? scoresBytes : 0ULL;
  const uint64_t extraLanes = uint64_t{lanes - 1} * (224ULL << 20);
  const uint64_t draftExtra = externalDraft ? ((1280ULL << 20) + uint64_t{lanes} * (64ULL << 20)) : 0;
  return base + longContextScratch + extraLanes + draftExtra + uint64_t{poolPageCount(context, lanes)} * pageBytes();
}

uint64_t NemoChonk::requiredBytes(uint32_t context, uint32_t lanes, bool quantizeTrunk, uint64_t expertMemoryBytes,
                                  bool externalDraft, bool vision) {
  if (!lanes || lanes > maximumLanes)
    throw std::invalid_argument("invalid NemoChonk lane count");
  if (expertMemoryBytes > 0)
    return nonExpertBytes(context, lanes, quantizeTrunk, externalDraft, vision) +
           std::min(expertMemoryBytes, totalExpertMemoryBytes());
  const uint64_t base = (quantizeTrunk ? (58ULL << 30) : (62ULL << 30)) + (vision ? (1408ULL << 20) : 0ULL);
  const uint64_t extraLanes = uint64_t{lanes - 1} * (224ULL << 20);
  const uint64_t draftExtra = externalDraft ? ((1280ULL << 20) + uint64_t{lanes} * (64ULL << 20)) : 0;
  return base + extraLanes + draftExtra + uint64_t{poolPageCount(context, lanes)} * pageBytes();
}

struct NemoChonk::Impl final {
  MetalBackend &backend;
  std::shared_ptr<SafetensorsCheckpoint> source;
  std::shared_ptr<OpenGguf> ggufTarget;
  std::shared_ptr<OpenGguf> ggufMtp;
  std::shared_ptr<OpenGguf> ggufVision;
  WeightImages storage;
  std::shared_ptr<LatentExpertStore> expertStore;
  std::unique_ptr<ExpertStorePoolOf<LatentExpertStore>> expertPool;
  std::vector<ElasticPool *> elasticPools;
  std::unique_ptr<NemoWeightMemory> weightMem;
  uint32_t context, capacity, numLanes, poolPages;
  bool hasPredictor = true;
  bool hasExternalDraft = false;
  static constexpr uint32_t rowBytes = WIDE_WIDTH * 2;
  static constexpr uint32_t tapCols = static_cast<uint32_t>(draftTapLayers.size()) * WIDE_WIDTH;
  static constexpr uint32_t tapRowBytes = tapCols * 2;
  Weights weights;
  ops::HybridText text;
  static constexpr uint32_t verifyRows = 1 + maxExternalProposals;

  struct ImageRow {
    uint32_t offset, count;
    MetalBuffer embeddings;
  };
  struct Lane {
    uint32_t used = 0, pending = 0;
    bool predict = false;
    uint32_t batchRowOffset = 0, batchRows = 0;
    uint32_t verifyOffset = 0, verifyCount = 0;
    uint32_t predSlot = 0;
    uint32_t lastStartPos = 0;
    bool usedGpuArgmax = false, hasLogits = false, hasFiltered = false;
    bool pendingDraftCommit = false, needsDraftRebuild = false;
    uint32_t pendingContextStart = 0, pendingContextRows = 0;
    std::vector<ops::DeltaProductState> states;
    std::vector<ImageRow> images;
    MetalBuffer pages;
    MetalBuffer logits;
    std::unique_ptr<DFlashDraftRing> draftRing;
    std::unique_ptr<DFlashContextWindow> draftWindow;
    MetalBuffer pendingContextHidden;
  };

  std::unique_ptr<ops::Pixtral> encoder;
  std::vector<Lane> lanes;
  std::vector<ops::SparseHistory> history;
  MetalBuffer prevReadouts, batchReadout, targetIds, anchorIds, draftIds, draftHidden;
  MetalBuffer draftRowParams, packVerifyMeta, packCacheMeta, gatherIndices;
  MetalBuffer mtpCacheTokens, mtpCacheHidden;
  MetalBuffer batchGreedyIds, verifyRowMasks, batchLogits;
  MetalBuffer filterRowParams, filterSummaries, filterTgSums, filterCandidates;

  // Built-in 2-bit proxy draft head + 512-token dynamic context ring.
  ops::ProxyDraftHead proxyHead;
  MetalBuffer proxyPackPairs, proxySampleDist;
  std::vector<uint8_t> proxyInSub;
  std::array<uint32_t, TEXT_PROXY_CTX_ROWS> proxyCtxToks{};
  std::array<uint8_t, TEXT_PROXY_CTX_ROWS> proxyDirty{};
  std::vector<uint32_t> proxyDirtySlots;
  uint32_t proxyCtxCursor = 0;

  // External DFlash2 draft state (populated only when draftDirectory is given).
  uint32_t dflashMaskToken = 0;
  bool dflashBlockReadoutTaps = false;
  DFlashDraftLayout dflashLayout{};
  DFlashDraftWeights dflashWeights;
  ops::Projection dflashHead;
  std::unique_ptr<ops::ExecutionPlans> dflashPlans;
  std::unique_ptr<DFlashDraft> dflash;
  std::shared_ptr<StateAllocationTracker> dflashStateTracker;
  DFlashDecodeBuffers dflashDecode{};
  DFlashPrefillBuffers dflashPrefill{};
  ops::DraftSelectorBuffers dflashSelector{};
  MetalBuffer dflashInvFreq, dflashInputTokens, dflashDraftPositions, dflashContextPositions;
  MetalBuffer dflashLengths, dflashPendingBuf, capturedHiddenBuf;
  std::array<uint32_t, 4> interiorTapPackedIndices{};

  Impl(MetalBackend &device, const std::filesystem::path &directory, uint32_t window, uint32_t rows,
       uint32_t imagePatches, uint32_t laneCount, bool quantizeTrunk, NemoExpertStreaming expertStreaming,
       std::optional<std::filesystem::path> draftDirectory)
      : backend(device), storage(device, {}), context(window), capacity(rows), numLanes(laneCount),
        poolPages(poolPageCount(window, laneCount)), hasExternalDraft(draftDirectory.has_value()),
        text(backend, rows, window) {
    if (!numLanes || numLanes > maximumLanes)
      throw std::invalid_argument("invalid NemoChonk lane count");
    if (hasExternalDraft) {
      const NemoDraftConfig cfg = readDraftConfig(*draftDirectory / "config.json");
      dflashLayout = cfg.layout;
      dflashMaskToken = cfg.maskToken;
      dflashBlockReadoutTaps = cfg.blockReadoutTaps;
    }
    std::error_code fsErr;
    const bool isSafetensors = std::filesystem::is_regular_file(directory / "params.json", fsErr);
    auto attachStreamedExperts = [&](std::vector<std::vector<LatentExpertSource>> streamSources,
                                     std::shared_ptr<void> owner, std::function<void()> checkSources) {
      uint32_t targetMoELayers = 0;
      for (const auto &l : weights.layers)
        if (l.ffn && l.ffn->shortcut) ++targetMoELayers;
      LatentExpertStoreOptions opts;
      opts.memoryBytes = expertStreaming.memoryBytes;
      opts.floorBytes = expertStreaming.floorBytes;
      opts.elasticChunkBytes = 512ULL << 20;
      opts.prefillLayers = targetMoELayers;
      opts.checkSources = std::move(checkSources);
      expertStore = std::make_shared<LatentExpertStore>(backend, std::move(streamSources), std::move(owner),
                                                        std::move(opts));
      for (auto &l : weights.layers)
        if (l.ffn && l.ffn->shortcut) l.ffn->shortcut->weights.stream = expertStore.get();
      if (hasPredictor) weights.predictor.routed.stream = expertStore.get();
      expertPool = std::make_unique<ExpertStorePoolOf<LatentExpertStore>>(*expertStore);
      elasticPools.push_back(expertPool.get());
    };
    if (isSafetensors) {
      source = std::make_shared<SafetensorsCheckpoint>(directory);
      checkParameters(directory, imagePatches != 0);
      loadNemoSafetensors(*source, nullptr, nullptr, false, nullptr, hasExternalDraft);
      if (imagePatches) {
        loadNemoSafetensorsVision(*source, nullptr);
        encoder = std::make_unique<ops::Pixtral>(backend, loadNemoSafetensorsVision(*source, &storage), imagePatches);
      }
      if (hasExternalDraft) hasPredictor = false;
      std::vector<std::vector<LatentExpertSource>> streamSources;
      if (expertStreaming.memoryBytes > 0) streamSources.reserve(expertLayers);
      weights = loadNemoSafetensors(*source, &storage, &backend, quantizeTrunk,
                                    expertStreaming.memoryBytes > 0 ? &streamSources : nullptr, hasExternalDraft);
      if (expertStreaming.memoryBytes > 0)
        attachStreamedExperts(std::move(streamSources), source, [src = source] { src->checkUnchanged(); });
    } else {
      ggufTarget = std::make_shared<OpenGguf>(findTargetGgufs(directory));
      const auto mtpPath = directory.parent_path() / "predictor/mtp.gguf";
      if (!hasExternalDraft && std::filesystem::is_regular_file(mtpPath, fsErr))
        ggufMtp = std::make_shared<OpenGguf>(std::vector<std::filesystem::path>{mtpPath});
      const GgufFile *mtpFile = ggufMtp ? &ggufMtp->file() : nullptr;
      hasPredictor = loadNemoGguf(ggufTarget->file(), mtpFile, nullptr, nullptr, false, nullptr, hasExternalDraft).hasPredictor;
      if (imagePatches) {
        const auto mmprojPath = directory.parent_path() / "vision/mmproj.gguf";
        ggufVision = std::make_shared<OpenGguf>(std::vector<std::filesystem::path>{mmprojPath});
        loadNemoGgufVision(ggufVision->file(), nullptr);
        encoder = std::make_unique<ops::Pixtral>(backend, loadNemoGgufVision(ggufVision->file(), &storage),
                                                 imagePatches);
      }
      std::vector<std::vector<LatentExpertSource>> streamSources;
      if (expertStreaming.memoryBytes > 0) streamSources.reserve(expertLayers);
      auto loaded = loadNemoGguf(ggufTarget->file(), mtpFile, &storage, &backend, quantizeTrunk,
                                 expertStreaming.memoryBytes > 0 ? &streamSources : nullptr, hasExternalDraft);
      weights = std::move(loaded.weights);
      hasPredictor = loaded.hasPredictor;
      if (expertStreaming.memoryBytes > 0) {
        struct GgufOwner final {
          std::shared_ptr<OpenGguf> target;
          std::shared_ptr<OpenGguf> mtp;
        };
        auto owner = std::make_shared<GgufOwner>(GgufOwner{ggufTarget, ggufMtp});
        attachStreamedExperts(std::move(streamSources), owner, [owner] {
          owner->target->checkUnchanged();
          if (owner->mtp) owner->mtp->checkUnchanged();
        });
      }
    }

    uint32_t dflashHeadStorageRows = numLanes * verifyRows;
    if (hasExternalDraft) {
      // Map the 4 interior tap layers into weights.layers for both Safetensors
      // (44 packed layers) and GGUF (40 blocks). Legacy 72-layer taps read
      // [5, 21, 39, 57]; block_readout taps (40-block numbering, e.g.
      // [0, 10, 19, 29, 39]) read the normalized mixer input entering the
      // following block (b + 1), with slot 4 always coming from batchReadout.
      uint32_t packed = 0;
      uint32_t blockIdx = 0;
      std::array<uint32_t, 4> found{};
      uint32_t count = 0;
      for (uint32_t orig = 0; orig < kLayers.size(); ++orig) {
        if (kLayers[orig] == 'E' || (!isSafetensors && kLayers[orig] == '-')) continue;
        const bool isMixer = kLayers[orig] == 'M' || kLayers[orig] == '*';
        for (uint32_t slot = 0; slot < 4; ++slot) {
          if (dflashBlockReadoutTaps) {
            if (isMixer && blockIdx == dflashLayout.targetLayers[slot] + 1) {
              found[slot] = packed;
              ++count;
            }
          } else if (orig == draftTapLayers[slot]) {
            found[slot] = packed;
            ++count;
          }
        }
        if (isMixer) ++blockIdx;
        ++packed;
      }
      if (count != 4) throw std::logic_error("failed to resolve NemoChonk draft tap layers");
      interiorTapPackedIndices = found;

      DraftCheckpointLoader draftLoader(backend, storage, *draftDirectory, dflashLayout);
      dflashWeights = loadDFlashDraftWeights(backend, draftLoader, dflashLayout);

      struct HeadPlan final {
        std::shared_ptr<SafetensorsCheckpoint> stOwner;
        std::shared_ptr<OpenGguf> ggufOwner;
        SourceTensor synthTensor;
        gguf::Image image;
      };
      auto headPlan = std::make_shared<HeadPlan>();
      gguf::ImageBuilder headBuilder("output-draft.bin", 0, 1);
      std::function<void()> checkHeadSource;
      if (isSafetensors) {
        headPlan->stOwner = source;
        const SourceTensor &t = source->require("output.weight");
        if (t.dtype != "BF16" || t.shape != std::vector<uint64_t>{vocabulary, WIDE_WIDTH})
          throw WeightStoreError("unexpected output.weight shape or dtype for DFlash2 head");
        const QuantFormat &fmt = kQuantFormats[GGUF_FMT_AF4G64];
        gguf::Repack repack = headBuilder.planes(GGUF_FMT_AF4G64, vocabulary, WIDE_WIDTH, "output");
        repack.sources.push_back(
            {"output", fmt.ggml_type, 0, vocabulary, ggufRowBytes(fmt, WIDE_WIDTH), {}, t.file, {.bfloat16 = &t}});
        headBuilder.repack(std::move(repack));
        checkHeadSource = [src = source] { src->checkUnchanged(); };
      } else {
        headPlan->ggufOwner = ggufTarget;
        const GgufFile &gf = ggufTarget->file();
        const GgufTensor &t = gf.require("output.weight");
        if (!ggufShapeMatches(t.dims, {WIDE_WIDTH, vocabulary}))
          throw WeightStoreError("unexpected GGUF output.weight shape for DFlash2 head");
        const WeightSource &src = gf.source(t.file);
        if (t.type == ggml::kBF16) {
          headPlan->synthTensor = {&src, "BF16", {vocabulary, WIDE_WIDTH}, t.offset, t.bytes};
          const QuantFormat &fmt = kQuantFormats[GGUF_FMT_AF4G64];
          gguf::Repack repack = headBuilder.planes(GGUF_FMT_AF4G64, vocabulary, WIDE_WIDTH, "output");
          repack.sources.push_back({"output", fmt.ggml_type, 0, vocabulary, ggufRowBytes(fmt, WIDE_WIDTH), {}, &src,
                                    {.bfloat16 = &headPlan->synthTensor}});
          headBuilder.repack(std::move(repack));
        } else if (t.type == ggml::kQ8_0) {
          const QuantFormat &fmt = kQuantFormats[GGUF_FMT_Q80];
          gguf::Repack repack = headBuilder.planes(GGUF_FMT_Q80, vocabulary, WIDE_WIDTH, "output");
          repack.sources.push_back(
              {"output", ggml::kQ8_0, t.offset, vocabulary, ggufRowBytes(fmt, WIDE_WIDTH), {}, &src});
          headBuilder.repack(std::move(repack));
        } else if (t.type == ggml::kF16) {
          const QuantFormat &fmt = kQuantFormats[GGUF_FMT_Q80];
          gguf::Repack repack = headBuilder.planes(GGUF_FMT_Q80, vocabulary, WIDE_WIDTH, "output");
          gguf::TensorRows tr{"output", ggml::kQ8_0, t.offset, vocabulary, ggufRowBytes(fmt, WIDE_WIDTH), {}, &src};
          tr.float16Type = ggml::kF16;
          tr.float16RowBytes = uint64_t{WIDE_WIDTH} * 2u;
          repack.sources.push_back(std::move(tr));
          headBuilder.repack(std::move(repack));
        } else {
          throw WeightStoreError("unsupported GGUF output.weight type for DFlash2 draft head: " +
                                 ggmlTypeName(t.type));
        }
        checkHeadSource = [owner = ggufTarget] { owner->checkUnchanged(); };
      }
      headPlan->image = headBuilder.finish();
      WeightFile headFile = loadImage(backend, storage, "draft/", {headPlan, &headPlan->image},
                                      std::move(checkHeadSource));
      dflashHead = readBlockProjection(headFile, vocabulary, WIDE_WIDTH, "output-draft");
      headFile.finish();
      dflashHead.destination = ops::FloatOutput::Float32;

      dflashPlans = std::make_unique<ops::ExecutionPlans>(backend.capabilities(), ops::Int8Activations::Off);
      dflash = std::make_unique<DFlashDraft>(dflashWeights, backend, *dflashPlans, dflashHead, ops::DraftVocabulary{},
                                             ops::LogitFinishValues{0.0f, vocabulary}, ops::StopTokens{});
      dflashStateTracker = std::make_shared<StateAllocationTracker>();

      const auto &dl = dflashLayout;
      const ops::ProjectionShape headShape = dflashHead.shape();
      const std::array<ops::ProjectionShape, 6> decodeShapes = {
          af4g64Shape(dl.dynamicSize, dl.hiddenSize),   af4g64Shape(dl.qkvSize, dl.hiddenSize),
          af4g64Shape(dl.hiddenSize, dl.attentionSize), af4g64Shape(dl.intermediateSize, dl.hiddenSize),
          af4g64Shape(dl.hiddenSize, dl.intermediateSize), af4g64Shape(dl.selectorRank, dl.hiddenSize)};
      const std::array<ops::ProjectionShape, 2> contextShapes = {
          af4g64Shape(dl.hiddenSize, dl.targetHiddenSize()), af4g64Shape(dl.contextKvSize(), dl.hiddenSize)};

      ops::LinearScratchSize decScratch{};
      const uint32_t qRows = dl.queryRows;
      uint32_t dflashDecodeStorageRows = numLanes * qRows;
      dflashHeadStorageRows = numLanes * SPLASH_DRAFT_PROPOSAL_TOKENS;
      for (uint32_t l = 1; l <= numLanes; ++l) {
        const uint32_t layerRows = l * qRows;
        const uint32_t headRows = l * SPLASH_DRAFT_PROPOSAL_TOKENS;
        dflashHeadStorageRows =
            std::max(dflashHeadStorageRows, dflashPlans->decodeLinear().headStorageRows(headRows, headShape));
        dflashDecodeStorageRows = std::max(dflashDecodeStorageRows, dflashHeadStorageRows);
        for (size_t s = 0; s < decodeShapes.size(); ++s) {
          const uint32_t r = (s + 1 == decodeShapes.size()) ? headRows : layerRows;
          dflashDecodeStorageRows =
              std::max(dflashDecodeStorageRows, dflashPlans->draftLinear().storageRows(r, decodeShapes[s]));
        }
      }
      decScratch.include(dflashPlans->decodeLinear().scratchSize(headShape, numLanes * SPLASH_DRAFT_PROPOSAL_TOKENS));
      for (size_t s = 0; s < decodeShapes.size(); ++s) {
        const uint32_t maxR =
            (s + 1 == decodeShapes.size()) ? (numLanes * SPLASH_DRAFT_PROPOSAL_TOKENS) : (numLanes * qRows);
        decScratch.include(dflashPlans->draftLinear().scratchSize(decodeShapes[s], maxR));
      }

      ops::LinearScratchSize preScratch{};
      constexpr uint32_t kPrefillBudget = ExecutionLimits::prefillTokenBudget;
      uint32_t prefillStorageRows = kPrefillBudget;
      for (const auto &sh : contextShapes) {
        preScratch.include(dflashPlans->draftLinear().scratchSize(sh, kPrefillBudget));
        prefillStorageRows = std::max(prefillStorageRows, dflashPlans->draftLinear().storageRows(kPrefillBudget, sh));
      }
      uint32_t pendingStorageRows = std::max<uint32_t>(numLanes * verifyRows, 64u);
      for (uint32_t r = 1; r <= numLanes * verifyRows; ++r)
        for (const auto &sh : contextShapes)
          pendingStorageRows = std::max(pendingStorageRows, dflashPlans->draftLinear().storageRows(r, sh));

      ops::DraftAttentionWorkspace maxAttnWs{};
      for (uint32_t l = 1; l <= numLanes; ++l) {
        const auto ws = dflashPlans->draftAttention(dl.attentionShape(), l).workspace();
        maxAttnWs.convolutionBytes = std::max(maxAttnWs.convolutionBytes, ws.convolutionBytes);
        maxAttnWs.qkvBytes = std::max(maxAttnWs.qkvBytes, ws.qkvBytes);
        maxAttnWs.groupedQueriesBytes = std::max(maxAttnWs.groupedQueriesBytes, ws.groupedQueriesBytes);
        maxAttnWs.queryKeysBytes = std::max(maxAttnWs.queryKeysBytes, ws.queryKeysBytes);
        maxAttnWs.queryValuesBytes = std::max(maxAttnWs.queryValuesBytes, ws.queryValuesBytes);
      }
      const uint64_t ds = dflashDecodeStorageRows;
      dflashDecode.linearScratch = allocateLinearScratch(backend, decScratch, "dflash dec");
      dflashDecode.hidden[0] = shared(backend, ds * dl.hiddenSize * 2u, "dflash h0");
      dflashDecode.hidden[1] = shared(backend, ds * dl.hiddenSize * 2u, "dflash h1");
      dflashDecode.normalized = shared(backend, ds * dl.hiddenSize * 2u, "dflash norm");
      dflashDecode.dynamic = shared(backend, ds * dl.dynamicSize * 2u, "dflash dyn");
      dflashDecode.convolved =
          shared(backend, std::max(maxAttnWs.convolutionBytes, ds * dl.hiddenSize * 2u), "dflash conv");
      dflashDecode.proposalQkv =
          shared(backend, std::max(maxAttnWs.qkvBytes, ds * dl.qkvSize * 2u), "dflash qkv");
      dflashDecode.attention =
          shared(backend, std::max(maxAttnWs.groupedQueriesBytes, ds * dl.attentionSize * 2u), "dflash attn");
      dflashDecode.projected = shared(backend, ds * dl.hiddenSize * 2u, "dflash proj");
      dflashDecode.residual = shared(backend, ds * dl.hiddenSize * 2u, "dflash res");
      dflashDecode.intermediate = shared(backend, ds * dl.intermediateSize * 2u, "dflash inter");
      dflashDecode.finalHidden = shared(backend, ds * dl.hiddenSize * 2u, "dflash finalH");
      dflashDecode.selectorHidden = shared(backend, ds * dl.selectorRank * 2u, "dflash selH");
      dflashDecode.queryKeys = shared(backend, maxAttnWs.queryKeysBytes, "dflash qK");
      dflashDecode.queryValues = shared(backend, maxAttnWs.queryValuesBytes, "dflash qV");
      const uint64_t decRopeBytes = uint64_t{numLanes} * SPLASH_TARGET_VERIFY_ROWS * SPLASH_DRAFT_ROPE_PAIRS * 4u;
      dflashDecode.ropeCos = shared(backend, decRopeBytes, "dflash dec cos");
      dflashDecode.ropeSin = shared(backend, decRopeBytes, "dflash dec sin");
      const uint64_t gateBytes = std::max(
          dflashPlans->draftLinear().gateUpWorkspace(af4g64Shape(dl.intermediateSize, dl.hiddenSize), numLanes * qRows),
          ds * dl.intermediateSize * 2u);
      dflashDecode.gateScratch = shared(backend, gateBytes, "dflash gate");
      dflashDecode.rings.resize(dl.layers);

      const uint64_t ps = prefillStorageRows;
      dflashPrefill.linearScratch = allocateLinearScratch(backend, preScratch, "dflash pre");
      dflashPrefill.projected = shared(backend, ps * dl.hiddenSize * 2u, "dflash pre proj");
      dflashPrefill.hidden = shared(backend, ps * dl.hiddenSize * 2u, "dflash pre hidden");
      dflashPrefill.contextKv = shared(backend, ps * dl.contextKvSize() * 2u, "dflash pre kv");
      const uint64_t preRopeBytes = uint64_t{kPrefillBudget} * SPLASH_DRAFT_ROPE_PAIRS * 4u;
      dflashPrefill.ropeCos = shared(backend, preRopeBytes, "dflash pre cos");
      dflashPrefill.ropeSin = shared(backend, preRopeBytes, "dflash pre sin");

      // Extra 128-row padding guarantees tail views always satisfy Linear::storageRows().
      capturedHiddenBuf = shared(backend, uint64_t{rows + 128u} * tapRowBytes, "dflash captured hidden");
      dflashPendingBuf = shared(backend, uint64_t{pendingStorageRows} * tapRowBytes, "dflash pending hidden");
      dflashInvFreq = shared(backend, uint64_t{SPLASH_DRAFT_ROPE_PAIRS} * 4u, "dflash inv freq");
      auto *invPtr = static_cast<float *>(dflashInvFreq.contents());
      for (uint32_t dim = 0; dim < SPLASH_DRAFT_ROPE_PAIRS; ++dim)
        invPtr[dim] = std::pow(dl.rotaryTheta, -static_cast<float>(dim) / SPLASH_DRAFT_ROPE_PAIRS);
      dflashInputTokens = shared(backend, uint64_t{numLanes} * qRows * 4u, "dflash input tokens");
      dflashDraftPositions =
          shared(backend, uint64_t{numLanes} * SPLASH_TARGET_VERIFY_ROWS * 4u, "dflash draft positions");
      dflashContextPositions = shared(backend, uint64_t{kPrefillBudget} * 4u, "dflash context positions");
      dflashLengths = shared(backend, sizeof(DraftAttentionBatchParams), "dflash attn lengths");

      const ops::DraftSelectorWorkspace sw = ops::DraftSelector::workspace(numLanes * SPLASH_DRAFT_PROPOSAL_TOKENS);
      const uint64_t treeRows = uint64_t{numLanes} * SPLASH_TARGET_VERIFY_ROWS;
      dflashSelector.partialIds = shared(backend, sw.partialIdsBytes, "dflash sel pIds");
      dflashSelector.partialValues = shared(backend, sw.partialValuesBytes, "dflash sel pVals");
      dflashSelector.candidates = shared(backend, sw.candidatesBytes, "dflash sel cands");
      dflashSelector.unary = shared(backend, sw.unaryBytes, "dflash sel unary");
      dflashSelector.selectorHidden = dflashDecode.selectorHidden;
      dflashSelector.chainTokens =
          shared(backend, uint64_t{numLanes} * SPLASH_TREE_CHAIN_TOKENS * 4u, "dflash sel chain tok");
      dflashSelector.chainRates = shared(
          backend, uint64_t{numLanes} * SPLASH_TREE_CHAIN_TOKENS * SPLASH_TREE_AGREEMENTS * 4u, "dflash sel chain rate");
      dflashSelector.treeTokens = shared(backend, treeRows * 4u, "dflash sel tree tok");
      dflashSelector.trees = shared(backend, treeRows * sizeof(SplashTreeRow), "dflash sel trees");
      dflashSelector.treeScores = shared(backend, treeRows * 8u, "dflash sel tree scores");
      dflashSelector.treeSizes = shared(backend, uint64_t{numLanes} * 4u, "dflash sel tree sizes");
      dflashSelector.treeDraws = shared(backend, treeRows * SPLASH_TREE_CHILDREN, "dflash sel tree draws");
      dflashSelector.treeNext = shared(backend, treeRows * SPLASH_DRAFT_CANDIDATES * 4u, "dflash sel tree next");
      dflashSelector.treeCaps = shared(backend, treeRows * 4u, "dflash sel tree caps");
    }

    weightMem = std::make_unique<NemoWeightMemory>(storage, expertStore);
    const uint32_t paddedRows = ops::DenseLinear::paddedRows(rows);
    prevReadouts = shared(backend, uint64_t{numLanes} * rowBytes, "previous target readouts");
    batchReadout = shared(backend, uint64_t{paddedRows} * rowBytes, "batch target readouts");
    targetIds = shared(backend, uint64_t{rows} * 4, "batch token IDs");
    anchorIds = shared(backend, uint64_t{numLanes} * 4, "anchor token IDs");
    draftIds = shared(backend, uint64_t{1 + predictionDepth} * numLanes * 4, "draft token IDs");
    // A mixed batch gathers every verification row, up to eight per lane.
    const uint32_t maxVerifyTotal = numLanes * verifyRows;
    draftHidden = shared(backend, uint64_t{ops::DenseLinear::paddedRows(maxVerifyTotal)} * rowBytes,
                         "draft hidden rows");
    draftRowParams =
        shared(backend, uint64_t{predictionDepth} * numLanes * sizeof(TextDraftRowParams), "draft row params");
    packVerifyMeta = shared(backend, uint64_t{numLanes} * 16, "pack verify meta");
    packCacheMeta = shared(backend, uint64_t{numLanes} * 16, "pack cache meta");
    gatherIndices = shared(backend, uint64_t{maxVerifyTotal} * 4, "gather row indices");
    if (hasPredictor) mtpCacheTokens = shared(backend, uint64_t{rows} * 4, "mtp cache tokens");
    // Predictor cache fill follows the final routed layer.
    mtpCacheHidden = text.shortcut;
    batchGreedyIds = shared(backend, uint64_t{maxVerifyTotal} * 4, "greedy verify IDs");
    verifyRowMasks = shared(backend, uint64_t{maxVerifyTotal} * 4, "verify row masks");
    const uint32_t logitsRows = std::max(maxVerifyTotal, dflashHeadStorageRows);
    batchLogits = shared(backend, uint64_t{logitsRows} * vocabulary * 4, "batch output logits");
    if (hasExternalDraft) {
      dflashDecode.logits = batchLogits;
      dflashSelector.logits = batchLogits;
    }
    if (hasPredictor) {
      constexpr uint64_t proxyCodeBytes = uint64_t{TEXT_PROXY_TILES} * TEXT_PROXY_GPS * TEXT_PROXY_TILE_ROWS * 16u;
      constexpr uint64_t proxyScaleBytes = uint64_t{TEXT_PROXY_TILES} * TEXT_PROXY_GPS * TEXT_PROXY_TILE_ROWS * 4u;
      proxyHead.codes = shared(backend, proxyCodeBytes, "proxy draft codes");
      proxyHead.scales = shared(backend, proxyScaleBytes, "proxy draft scales");
      proxyHead.dv2v = shared(backend, uint64_t{TEXT_PROXY_TOTAL_ROWS} * 4u, "proxy draft vocab");
      proxyHead.capacityRows = TEXT_PROXY_TOTAL_ROWS;
      proxyHead.activeRows = TEXT_PROXY_BASE_ROWS;
      auto *dvPtr = static_cast<uint32_t *>(proxyHead.dv2v.contents());
      std::fill_n(dvPtr, TEXT_PROXY_TOTAL_ROWS, UINT32_MAX);
      proxyPackPairs = shared(backend, uint64_t{TEXT_PROXY_CTX_ROWS} * 8u, "proxy pack pairs");
      proxySampleDist =
          shared(backend, uint64_t{predictionDepth} * numLanes * sizeof(TextProxySampleDist), "proxy sample dist");
      proxyInSub.assign(vocabulary, 0u);
      std::fill_n(proxyInSub.begin(), TEXT_PROXY_BASE_ROWS, uint8_t{1});
      proxyCtxToks.fill(UINT32_MAX);
      proxyDirty.fill(0u);
      proxyDirtySlots.reserve(TEXT_PROXY_CTX_ROWS);
      CommandGraph initGraph(8);
      text.packProxyRows(initGraph, weights.output, proxyHead, proxyPackPairs, TEXT_PROXY_BASE_ROWS, true, 0u);
      static_cast<void>(backend.submitCommandAsync(initGraph.command()).wait());
    }
    filterRowParams = shared(backend, uint64_t{maxVerifyTotal} * sizeof(TextLogitsFilterRow), "verify filter rows");
    filterSummaries = shared(backend, uint64_t{maxVerifyTotal} * sizeof(TextLogitsSummary), "verify filter summaries");
    filterTgSums = shared(backend, uint64_t{maxVerifyTotal} * TEXT_FILTER_GROUPS * 4, "verify filter sums");
    filterCandidates =
        shared(backend, uint64_t{maxVerifyTotal} * TEXT_MAX_CANDIDATES * sizeof(TextCandidate), "verify filter cands");

    const uint32_t perLanePages = pageCount(context);
    lanes.resize(numLanes);
    for (uint32_t l = 0; l < numLanes; ++l) {
      auto &lane = lanes[l];
      lane.pages = shared(backend, uint64_t{perLanePages} * 4, "lane page table");
      for (uint32_t i = 0; i < perLanePages; ++i) static_cast<uint32_t *>(lane.pages.contents())[i] = i;
      lane.logits = shared(backend, uint64_t{vocabulary} * 4, "lane logits");
      if (hasExternalDraft) {
        lane.draftRing = std::make_unique<DFlashDraftRing>(backend, dflashStateTracker, dflashLayout.stateLayout(),
                                                           "dflash ring " + std::to_string(l));
        lane.draftWindow = std::make_unique<DFlashContextWindow>(backend, dflashStateTracker, dflashLayout.stateLayout(),
                                                                 "dflash window " + std::to_string(l));
        lane.pendingContextHidden = shared(backend, uint64_t{verifyRows} * tapRowBytes, "dflash pending lane");
      }
      for (const auto &layer : weights.layers) {
        if (!layer.mixer) continue;
        if (std::holds_alternative<Delta>(layer.mixer->attention)) {
          auto &s = lane.states.emplace_back();
          for (uint32_t j = 0; j < 3; ++j)
            s.history[j] = shared(backend, verifyRows * (GDP_TAPS - 1) * ops::DeltaProduct::widths[j] * 2, "delta carry");
          s.memory = shared(backend, verifyRows * ops::DeltaProduct::stateBytes, "delta memory");
        }
      }
      resetLane(l);
    }

    const uint64_t positions = uint64_t{poolPages} * kv::kPageTokens;
    // Keep KV history outside WeightImages so cached prefix pages survive
    // idle weight release and restore intact alongside KvCache / StateCache.
    auto cache = [&](const char *name, uint64_t size) {
      return shared(backend, size, name);
    };
    const size_t targetSparse = static_cast<size_t>(std::ranges::count(kLayers, '*'));
    for (size_t i = 0; i < targetSparse; ++i)
      history.push_back({cache("sparse keys", positions * SPARSE_MQA_WIDTH),
                         cache("sparse key scales", positions * (SPARSE_MQA_WIDTH / 128u)),
                         cache("sparse values", positions * SPARSE_MQA_WIDTH),
                         cache("sparse value scales", positions * (SPARSE_MQA_WIDTH / 128u)),
                         cache("index keys", positions * SPARSE_INDEX_WIDTH),
                         cache("index scales", positions)});
    if (hasPredictor) {
      history.push_back({cache("predictor keys", positions * SPARSE_MQA_WIDTH),
                         cache("predictor key scales", positions * (SPARSE_MQA_WIDTH / 128u)),
                         cache("predictor values", positions * SPARSE_MQA_WIDTH),
                         cache("predictor value scales", positions * (SPARSE_MQA_WIDTH / 128u)),
                         cache("predictor index", positions * SPARSE_INDEX_WIDTH),
                         cache("predictor index scales", positions)});
    }
  }

  Lane &laneAt(uint32_t index) {
    if (index >= numLanes) throw std::out_of_range("invalid NemoChonk lane");
    return lanes[index];
  }

  const Lane &laneAt(uint32_t index) const {
    if (index >= numLanes) throw std::out_of_range("invalid NemoChonk lane");
    return lanes[index];
  }

  void resetLane(uint32_t index) {
    auto &lane = laneAt(index);
    for (auto &s : lane.states) {
      for (const auto &h : s.history) std::memset(h.contents(), 0, h.sizeBytes());
      std::memset(s.memory.contents(), 0, s.memory.sizeBytes());
      s.slot = 0;
    }
    lane.used = lane.pending = 0;
    lane.batchRowOffset = lane.batchRows = lane.verifyOffset = lane.verifyCount = lane.predSlot = 0;
    lane.lastStartPos = lane.pendingContextStart = lane.pendingContextRows = 0;
    lane.usedGpuArgmax = lane.hasLogits = lane.hasFiltered = false;
    lane.pendingDraftCommit = lane.needsDraftRebuild = false;
  }

  void noteProxyTokens(std::span<const uint32_t> tokens) {
    if (!hasPredictor || tokens.empty()) return;
    if (tokens.size() > TEXT_PROXY_CTX_ROWS) tokens = tokens.last(TEXT_PROXY_CTX_ROWS);
    for (uint32_t tok : tokens) {
      if (tok < TEXT_PROXY_BASE_ROWS || tok >= vocabulary || proxyInSub[tok]) continue;
      const uint32_t slot = proxyCtxCursor;
      proxyCtxCursor = (proxyCtxCursor + 1u) % TEXT_PROXY_CTX_ROWS;
      const uint32_t prev = proxyCtxToks[slot];
      if (prev < vocabulary) proxyInSub[prev] = 0u;
      proxyCtxToks[slot] = tok;
      proxyInSub[tok] = 1u;
      const uint32_t dstRow = TEXT_PROXY_BASE_ROWS + slot;
      if (dstRow + 1u > proxyHead.activeRows) proxyHead.activeRows = dstRow + 1u;
      if (!proxyDirty[slot]) {
        proxyDirty[slot] = 1u;
        proxyDirtySlots.push_back(slot);
      }
    }
  }

  void flushProxyUpdates(CommandGraph &graph) {
    if (!hasPredictor || proxyDirtySlots.empty()) return;
    auto *pairs = static_cast<uint32_t *>(proxyPackPairs.contents());
    const uint32_t count = static_cast<uint32_t>(proxyDirtySlots.size());
    for (uint32_t i = 0; i < count; ++i) {
      const uint32_t slot = proxyDirtySlots[i];
      pairs[i * 2u + 0u] = TEXT_PROXY_BASE_ROWS + slot;
      pairs[i * 2u + 1u] = proxyCtxToks[slot];
      proxyDirty[slot] = 0u;
    }
    proxyDirtySlots.clear();
    text.packProxyRows(graph, weights.output, proxyHead, proxyPackPairs, count, false, 0u);
  }

  void encodePendingDraftContext(CommandGraph &graph, std::span<const uint32_t> laneIds) {
    if (!hasExternalDraft) return;
    for (const uint32_t laneIdx : laneIds) {
      auto &L = lanes[laneIdx];
      if (!L.needsDraftRebuild) continue;
      const uint32_t rows = std::min(L.used, ExecutionLimits::draftContextTokens);
      if (rows > 0) {
        const uint32_t startPos = L.used - rows;
        ops::RoPE::addDraftRangeTables(graph, dflashInvFreq, dflashPrefill.ropeCos, dflashPrefill.ropeSin, rows,
                                       startPos, ExecutionLimits::prefillTokenBudget);
        dflash->addContextRebuild(graph, dflashPrefill, L.draftWindow->buffer(), L.draftRing->layers(), rows, startPos);
      }
      L.needsDraftRebuild = false;
    }
    uint32_t totalPending = 0;
    std::vector<DFlashPrefillSpan> spans;
    spans.reserve(laneIds.size());
    auto *dstHidden = static_cast<uint8_t *>(dflashPendingBuf.contents());
    auto *posPtr = static_cast<uint32_t *>(dflashContextPositions.contents());
    for (const uint32_t laneIdx : laneIds) {
      auto &L = lanes[laneIdx];
      if (!L.pendingContextRows) continue;
      const uint32_t count = L.pendingContextRows;
      std::memcpy(dstHidden + uint64_t{totalPending} * tapRowBytes, L.pendingContextHidden.contents(),
                  uint64_t{count} * tapRowBytes);
      for (uint32_t r = 0; r < count; ++r) posPtr[totalPending + r] = L.pendingContextStart + r;
      spans.push_back({totalPending, count, L.pendingContextStart, L.draftRing->layers(), L.draftWindow->buffer()});
      totalPending += count;
      L.pendingContextRows = 0;
    }
    if (totalPending > 0) {
      ops::RoPE::addTables(graph, {}, dflashContextPositions, {}, dflashInvFreq, {}, {}, dflashPrefill.ropeCos,
                           dflashPrefill.ropeSin, {.target_rows = 0, .draft_rows = totalPending, .target_scale = 1.0f},
                           ExecutionLimits::prefillTokenBudget);
      DFlashPrefillBuffers preBufs = dflashPrefill;
      preBufs.capturedTargetHidden = dflashPendingBuf;
      dflash->addContextPrefill(graph, preBufs, totalPending, spans, {});
    }
  }

  void flushPendingDraftContext(uint32_t laneIdx) {
    if (!hasExternalDraft) return;
    const auto &L = lanes[laneIdx];
    if (!L.pendingContextRows) return;
    CommandGraph graph(64);
    encodePendingDraftContext(graph, {&laneIdx, 1});
    static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
  }

  ops::DeltaProductBuffers sliceDelta(uint32_t rowOffset, uint32_t rows) const {
    ops::DeltaProductBuffers b;
    b.packed = backend.view(text.delta.packed, uint64_t{rowOffset} * GDP_PACKED_WIDTH * 2,
                            uint64_t{rows} * GDP_PACKED_WIDTH * 2);
    for (uint32_t j = 0; j < 3; ++j)
      b.convolved[j] = backend.view(text.delta.convolved[j], uint64_t{rowOffset} * ops::DeltaProduct::widths[j] * 4,
                                    uint64_t{rows} * ops::DeltaProduct::widths[j] * 4);
    b.recurrent = backend.view(text.delta.recurrent, uint64_t{rowOffset} * GDP_OUTPUT * 4, uint64_t{rows} * GDP_OUTPUT * 4);
    b.output = backend.view(text.delta.output, uint64_t{rowOffset} * GDP_OUTPUT * 2, uint64_t{rows} * GDP_OUTPUT * 2);
    return b;
  }

  metal::CommandTicket forwardBatch(std::span<const LaneSubmit> batch, metal::CommandCompletion completion,
                                    Phase phase) {
    if (batch.empty() || batch.size() > numLanes) throw std::invalid_argument("invalid NemoChonk batch size");
    uint32_t totalRows = 0;
    uint32_t seenMask = 0;
    for (const auto &item : batch) {
      if (item.lane >= numLanes || (seenMask & (1u << item.lane)))
        throw std::invalid_argument("invalid or duplicate NemoChonk lane");
      seenMask |= 1u << item.lane;
      const auto &L = lanes[item.lane];
      const uint32_t maxPropLimit = hasExternalDraft ? SPLASH_DRAFT_PROPOSAL_TOKENS : predictionDepth;
      const bool canPropose = hasExternalDraft || (hasPredictor && L.predict);
      if (L.pending || item.proposals > maxPropLimit || item.externalProposals > maxExternalProposals ||
          (item.proposals && item.externalProposals) ||
          (item.proposals && (!canPropose || !L.used || !item.last || item.tokens.size() != 1)) ||
          (item.externalProposals && (!L.used || !item.last || item.tokens.size() != 1 + item.externalProposals)))
        throw std::invalid_argument("invalid prediction command");
      if (item.tokens.size() > capacity - totalRows || item.proposals > capacity - totalRows - item.tokens.size())
        throw std::invalid_argument("NemoChonk batch exceeds workspace capacity");
      const uint32_t rows = static_cast<uint32_t>(item.tokens.size()) + item.proposals;
      const size_t neededPages = (L.used + rows + kv::kPageTokens - 1) / kv::kPageTokens;
      if (item.tokens.empty() || rows > context - L.used || item.pages.size() < neededPages ||
          std::ranges::any_of(item.tokens, [](uint32_t token) { return token >= vocabulary; }))
        throw std::invalid_argument("invalid NemoChonk command");
      auto usedPages = item.pages.first(neededPages);
      if (std::ranges::any_of(usedPages, [&](uint32_t p) { return p >= poolPages; }))
        throw std::invalid_argument("invalid NemoChonk cache page");
      totalRows += rows;
    }

    // Reject the whole batch before writing IDs or leaving any lane pending.
    auto *targetIdPtr = static_cast<uint32_t *>(targetIds.contents());
    totalRows = 0;
    for (const auto &item : batch) {
      auto &L = lanes[item.lane];
      const uint32_t rows = static_cast<uint32_t>(item.tokens.size()) + item.proposals;
      const auto usedPages = item.pages.first((L.used + rows + kv::kPageTokens - 1) / kv::kPageTokens);
      std::memcpy(L.pages.contents(), usedPages.data(), usedPages.size_bytes());
      std::memcpy(targetIdPtr + totalRows, item.tokens.data(), item.tokens.size_bytes());
      L.batchRowOffset = totalRows;
      L.batchRows = rows;
      L.lastStartPos = L.used;
      L.pendingDraftCommit = hasExternalDraft && phase == Phase::Decode;
      const uint32_t pendingProps = item.proposals ? item.proposals : item.externalProposals;
      L.pending = pendingProps;
      L.verifyCount = item.last ? (pendingProps + 1) : 0;
      L.verifyOffset = 0;
      L.usedGpuArgmax = false;
      L.hasLogits = false;
      L.hasFiltered = false;
      L.predSlot = 0;
      noteProxyTokens(item.tokens);
      totalRows += rows;
    }

    CommandGraph graph(1024);

    if (hasExternalDraft) {
      std::array<uint32_t, maximumLanes> batchLanes{};
      for (size_t b = 0; b < batch.size(); ++b) batchLanes[b] = batch[b].lane;
      encodePendingDraftContext(graph, {batchLanes.data(), batch.size()});
    }

    // 1. Batched draft phase across all lanes requesting proposals.
    std::vector<size_t> predOrder;
    predOrder.reserve(batch.size());
    for (size_t b = 0; b < batch.size(); ++b)
      if (batch[b].proposals > 0) predOrder.push_back(b);
    if (!predOrder.empty() && hasExternalDraft) {
      const uint32_t P = static_cast<uint32_t>(predOrder.size());
      const uint32_t qRows = dflashLayout.queryRows;
      auto *inTokPtr = static_cast<uint32_t *>(dflashInputTokens.contents());
      auto *posPtr = static_cast<uint32_t *>(dflashDraftPositions.contents());
      auto *verifyMetaPtr = static_cast<uint32_t *>(packVerifyMeta.contents());
      std::array<uint32_t, maximumLanes> cacheLengths{};
      std::array<ops::DraftTreeLane, maximumLanes> trees{};
      for (uint32_t p = 0; p < P; ++p) {
        const auto &item = batch[predOrder[p]];
        auto &L = lanes[item.lane];
        L.predSlot = p;
        const uint32_t anchor = item.tokens[0];
        inTokPtr[p * qRows] = anchor;
        for (uint32_t r = 1; r < qRows; ++r)
          inTokPtr[p * qRows + r] = dflashMaskToken;
        for (uint32_t r = 0; r < qRows; ++r)
          posPtr[p * SPLASH_TARGET_VERIFY_ROWS + r] = L.used + r;
        for (uint32_t r = qRows; r < SPLASH_TARGET_VERIFY_ROWS; ++r)
          posPtr[p * SPLASH_TARGET_VERIFY_ROWS + r] = L.used;
        cacheLengths[p] = L.used;
        trees[p] = {.anchor = anchor,
                    .depth = item.proposals,
                    .chain = 0,
                    .children = 1,
                    .calibration = {},
                    .temperature = item.options.invTemperature > 0.0f ? (1.0f / item.options.invTemperature) : 0.0f,
                    .noise = item.options.seed};
        verifyMetaPtr[p * 4 + 0] = L.batchRowOffset;
        verifyMetaPtr[p * 4 + 1] = item.proposals;
        verifyMetaPtr[p * 4 + 2] = SPLASH_TARGET_VERIFY_ROWS;
        verifyMetaPtr[p * 4 + 3] = 0u;
      }
      std::vector<MetalBuffer> ringKeys(P), ringValues(P);
      for (uint32_t layer = 0; layer < dflashLayout.layers; ++layer) {
        for (uint32_t p = 0; p < P; ++p) {
          const auto &L = lanes[batch[predOrder[p]].lane];
          ringKeys[p] = L.draftRing->layers()[layer].keys;
          ringValues[p] = L.draftRing->layers()[layer].values;
        }
        dflashDecode.rings[layer] = ops::laneTable({ringKeys, ringValues});
      }
      ops::RoPE::addTables(graph, {}, dflashDraftPositions, {}, dflashInvFreq, {}, {}, dflashDecode.ropeCos,
                           dflashDecode.ropeSin,
                           {.target_rows = 0, .draft_rows = P * SPLASH_TARGET_VERIFY_ROWS, .target_scale = 1.0f},
                           numLanes * SPLASH_TARGET_VERIFY_ROWS);
      if (weights.embedding.isQ8()) {
        text.embedRowsQ8(graph, dflashInputTokens, weights.embedding, dflashDecode.hidden[0], P * qRows);
      } else {
        ops::Embedding::add(graph, dflashInputTokens,
                            ops::EmbeddingWeights(vocabulary, WIDE_WIDTH, {weights.embedding.values, GGUF_FMT_BF16}),
                            dflashDecode.hidden[0], P * qRows);
      }
      dflash->addMaskRows(graph, dflashDecode.hidden[0], P);
      ops::DraftAttention::writeLengths(dflashLengths, {cacheLengths.data(), P},
                                        dflashPlans->draftAttention(dflashLayout.attentionShape(), P));
      dflash->addLayers(graph, dflashDecode, P, dflashLengths);
      std::array<std::span<const uint32_t>, maximumLanes> emptyTokens{};
      const DFlashDraftStep dStep =
          dflash->step({cacheLengths.data(), P}, {emptyTokens.data(), P}, {trees.data(), P});
      dflash->addHead(graph, dflashDecode, dStep);
      dflash->addSelection(graph, dflashSelector, dStep);
      text.packDFlashVerifyIds(graph, dflashSelector.treeTokens, dflashSelector.treeSizes, packVerifyMeta, targetIds, P);
    } else if (!predOrder.empty()) {
      flushProxyUpdates(graph);
      std::ranges::stable_sort(predOrder, [&](size_t a, size_t c) { return batch[a].proposals > batch[c].proposals; });
      const uint32_t P = static_cast<uint32_t>(predOrder.size());
      const uint32_t maxProp = batch[predOrder.front()].proposals;
      auto *draftIdPtr = static_cast<uint32_t *>(draftIds.contents());
      auto *anchorPtr = static_cast<uint32_t *>(anchorIds.contents());
      auto *verifyMetaPtr = static_cast<uint32_t *>(packVerifyMeta.contents());
      auto *prevBase = static_cast<const uint8_t *>(prevReadouts.contents());
      auto *draftHidBase = static_cast<uint8_t *>(draftHidden.contents());
      for (uint32_t p = 0; p < P; ++p) {
        const auto &item = batch[predOrder[p]];
        auto &L = lanes[item.lane];
        L.predSlot = p;
        draftIdPtr[p] = item.tokens[0];
        anchorPtr[p] = item.tokens[0];
        verifyMetaPtr[p * 4 + 0] = L.batchRowOffset;
        verifyMetaPtr[p * 4 + 1] = item.proposals;
        verifyMetaPtr[p * 4 + 2] = p;
        verifyMetaPtr[p * 4 + 3] = P;
        std::memcpy(draftHidBase + uint64_t{p} * rowBytes, prevBase + uint64_t{item.lane} * rowBytes, rowBytes);
      }
      auto *rowParamBase = static_cast<TextDraftRowParams *>(draftRowParams.contents());
      std::vector<ops::AttentionLane> predLanes;
      predLanes.reserve(P);
      for (uint32_t j = 0; j < maxProp; ++j) {
        predLanes.clear();
        for (uint32_t p = 0; p < P; ++p) {
          const auto &item = batch[predOrder[p]];
          if (j >= item.proposals) break;
          const auto &L = lanes[item.lane];
          predLanes.push_back({p, 1u, L.used - 1 + j, L.pages});
          const uint32_t draftMask = item.options.allowMask ? item.options.allowMask : TEXT_ALLOW_ALL;
          const uint64_t seed = item.options.seed + uint64_t{j} * 0x9e3779b97f4a7c15ULL;
          rowParamBase[j * numLanes + p] = TextDraftRowParams{draftMask,
                                                              item.options.invTemperature,
                                                              static_cast<uint32_t>(seed & 0xffffffffULL),
                                                              static_cast<uint32_t>(seed >> 32),
                                                              0u,
                                                              {0u, 0u, 0u}};
        }
        const uint32_t activeP = static_cast<uint32_t>(predLanes.size());
        auto inIds = backend.view(draftIds, uint64_t{j} * P * 4, uint64_t{activeP} * 4);
        auto outIds = backend.view(draftIds, uint64_t{j + 1} * P * 4, uint64_t{activeP} * 4);
        text.predict(graph, weights.predictor, history.back(), inIds, weights.embedding,
                     j ? text.prediction : draftHidden, predLanes, false);
        auto rpView = backend.view(draftRowParams, uint64_t{j} * numLanes * sizeof(TextDraftRowParams),
                                   uint64_t{activeP} * sizeof(TextDraftRowParams));
        auto distView = backend.view(proxySampleDist, uint64_t{j} * numLanes * sizeof(TextProxySampleDist),
                                     uint64_t{activeP} * sizeof(TextProxySampleDist));
        text.proposeProxy(graph, weights.output, proxyHead, text.prediction, rpView, outIds, distView, activeP);
      }
      text.packVerifyIds(graph, anchorIds, draftIds, packVerifyMeta, targetIds, P);
    }
    // 2. Batched target forward pass across all lanes' rows.
    text.embed(graph, targetIds, weights.embedding, totalRows);
    std::vector<ops::AttentionLane> targetLanes;
    targetLanes.reserve(batch.size());
    for (const auto &item : batch) {
      const auto &L = lanes[item.lane];
      for (const auto &image : L.images) {
        const auto begin = std::max(L.used, image.offset);
        const auto end = std::min(L.used + L.batchRows, image.offset + image.count);
        if (begin >= end) continue;
        auto part = backend.view(image.embeddings, uint64_t{begin - image.offset} * rowBytes,
                                 uint64_t{end - begin} * rowBytes);
        ops::Pixtral::inject(graph, part, text.streams, L.batchRowOffset + (begin - L.used), end - begin);
      }
      targetLanes.push_back({L.batchRowOffset, L.batchRows, L.used, L.pages});
    }

    size_t stateIndex = 0, historyIndex = 0;
    const ops::WideWriter *pendingWriter = nullptr;
    auto emitRead = [&](const ops::WideReader &r, const MetalBuffer &out) {
      if (pendingWriter) {
        text.writeRead(graph, *pendingWriter, r, out, totalRows);
        pendingWriter = nullptr;
      } else {
        text.read(graph, r, out, totalRows);
      }
    };
    auto emitReadPair = [&](const ops::WideReader &ra, const MetalBuffer &outA, const ops::WideReader &rb,
                            const MetalBuffer &outB) {
      if (pendingWriter) {
        text.writeReadPair(graph, *pendingWriter, ra, outA, rb, outB, totalRows);
        pendingWriter = nullptr;
      } else {
        text.readPair(graph, ra, outA, rb, outB, totalRows);
      }
    };
    const bool isPrefillStep = phase == Phase::Prefill;
    auto runMixer = [&](const Mixer &m) {
      if (const auto *d = std::get_if<Delta>(&m.attention)) {
        text.project(graph, d->input, text.input, text.delta.packed, totalRows);
        const bool canBatchDelta =
            batch.size() > 1 &&
            std::ranges::all_of(batch, [&](const LaneSubmit &it) { return lanes[it.lane].batchRows <= 8; });
        if (canBatchDelta) {
          std::array<ops::DeltaBatchLane, 8> deltaLanes{};
          for (size_t i = 0; i < batch.size(); ++i) {
            auto &L = lanes[batch[i].lane];
            deltaLanes[i] = {&L.states.at(stateIndex), L.batchRowOffset, L.batchRows, L.pending != 0};
          }
          ops::DeltaProduct::addBatch(graph, d->weights, {deltaLanes.data(), batch.size()},
                                      sliceDelta(0, totalRows), totalRows);
        } else {
          for (const auto &item : batch) {
            auto &L = lanes[item.lane];
            const auto laneDelta = sliceDelta(L.batchRowOffset, L.batchRows);
            ops::DeltaProduct::add(graph, d->weights, L.states.at(stateIndex), laneDelta, L.batchRows, L.pending != 0);
          }
        }
        ++stateIndex;
        text.project(graph, d->output, text.delta.output, text.update, totalRows);
      } else {
        text.attention(graph, std::get<ops::SparseWeights>(m.attention), history.at(historyIndex++), targetLanes,
                       ops::SparsePass::Target);
      }
      pendingWriter = &m.writer;
    };
    for (size_t layerIdx = 0; layerIdx < weights.layers.size(); ++layerIdx) {
      const auto &layer = weights.layers[layerIdx];
      bool inputReady = false;
      if (layer.ffn && layer.ffn->shortcut) {
        if (layer.mixer) {
          emitReadPair(layer.ffn->shortcut->reader, text.shortcut, layer.mixer->reader, text.input);
          inputReady = true;
        } else {
          emitReadPair(layer.ffn->shortcut->reader, text.shortcut, layer.ffn->reader, text.input);
          inputReady = true;
        }
      }
      if (hasExternalDraft) {
        for (uint32_t slot = 0; slot < 4; ++slot) {
          if (layerIdx == interiorTapPackedIndices[slot]) {
            if (!inputReady) {
              emitRead(layer.mixer ? layer.mixer->reader : layer.ffn->reader, text.input);
              inputReady = true;
            }
            ops::RowCopy::add(graph, text.input, {0u, WIDE_WIDTH, 0u}, capturedHiddenBuf,
                              {0u, tapCols, slot * WIDE_WIDTH}, totalRows, WIDE_WIDTH);
            break;
          }
        }
      }
      if (layer.ffn && layer.ffn->shortcut && layer.ffn->shortcut->weights.stream) {
        const auto &ffn = *layer.ffn;
        const auto &rw = ffn.shortcut->weights;
        // Shortcut MoE reads the pre-mixer residual, so routing runs first and
        // SSD expert loads overlap with this layer's mixer and shared FFN.
        text.routedPrepare(graph, rw, totalRows);
        rw.stream->addLoad(graph, rw.streamLayer, totalRows, isPrefillStep, text.routesBuffer(), text.tileDescsBuffer(),
                           [&] {
                             if (layer.mixer) {
                               const auto &m = *layer.mixer;
                               if (!inputReady) emitRead(m.reader, text.input);
                               inputReady = false;
                               runMixer(m);
                             }
                             if (!inputReady) emitRead(ffn.reader, text.input);
                             text.dense(graph, ffn.up, ffn.down, totalRows);
                           });
        text.routedExecute(graph, rw, totalRows);
        pendingWriter = &ffn.writer;
        continue;
      }
      if (layer.mixer) {
        const auto &m = *layer.mixer;
        if (!inputReady) emitRead(m.reader, text.input);
        inputReady = false;
        runMixer(m);
      }
      if (layer.ffn) {
        const auto &ffn = *layer.ffn;
        if (!inputReady) emitRead(ffn.reader, text.input);
        text.dense(graph, ffn.up, ffn.down, totalRows);
        if (ffn.shortcut) text.routed(graph, ffn.shortcut->weights, totalRows, isPrefillStep);
        pendingWriter = &ffn.writer;
      }
    }

    // 3. Target readout + batched LM head projection / argmax / GPU filter.
    bool anyReadout = false;
    uint32_t totalVerifyRows = 0;
    uint32_t lastLanesCount = 0;
    bool allLastGpuArgmax = true;
    bool anyGpuArgmax = false;
    bool anyGpuFilter = false;
    bool sameAllowMask = true;
    uint32_t commonAllowMask = 0;
    bool contiguousFromZero = true;
    for (const auto &item : batch) {
      auto &L = lanes[item.lane];
      if (item.last || L.predict) anyReadout = true;
      if (!item.last) {
        contiguousFromZero = false;
        continue;
      }
      ++lastLanesCount;
      L.verifyOffset = totalVerifyRows;
      totalVerifyRows += L.verifyCount;
      if (L.verifyCount != L.batchRows) contiguousFromZero = false;
      const bool laneGpuArgmax = item.options.allowMask != 0 && item.options.invTemperature == 0.0f;
      if (laneGpuArgmax) {
        anyGpuArgmax = true;
        if (!commonAllowMask) commonAllowMask = item.options.allowMask;
        else if (commonAllowMask != item.options.allowMask) sameAllowMask = false;
      } else {
        allLastGpuArgmax = false;
        if (item.options.gpuFilterLogits && item.options.invTemperature > 0.0f) anyGpuFilter = true;
      }
    }
    if (hasExternalDraft) anyReadout = true;
    if (anyReadout) {
      emitRead(weights.readout, batchReadout);
      if (hasExternalDraft) {
        ops::RowCopy::add(graph, batchReadout, {0u, WIDE_WIDTH, 0u}, capturedHiddenBuf,
                          {0u, tapCols, 4u * WIDE_WIDTH}, totalRows, WIDE_WIDTH);
      }
    } else if (pendingWriter) {
      text.write(graph, *pendingWriter, totalRows);
    }
    if (totalVerifyRows > 0) {
      MetalBuffer headIn;
      if (contiguousFromZero) {
        headIn = batchReadout;
      } else if (lastLanesCount == 1 && totalVerifyRows == 1) {
        for (const auto &item : batch) {
          if (!item.last) continue;
          const auto &L = lanes[item.lane];
          headIn = backend.view(batchReadout, uint64_t{L.batchRowOffset + L.batchRows - 1} * rowBytes, rowBytes);
          break;
        }
      } else {
        auto *idxPtr = static_cast<uint32_t *>(gatherIndices.contents());
        uint32_t outRow = 0;
        for (const auto &item : batch) {
          if (!item.last) continue;
          const auto &L = lanes[item.lane];
          const uint32_t firstRow = (item.proposals || item.externalProposals) ? L.batchRowOffset : (L.batchRowOffset + L.batchRows - 1);
          for (uint32_t r = 0; r < L.verifyCount; ++r) idxPtr[outRow++] = firstRow + r;
        }
        text.gatherRows(graph, batchReadout, gatherIndices, draftHidden, totalVerifyRows);
        headIn = draftHidden;
      }

      if (allLastGpuArgmax && totalVerifyRows <= 8) {
        if (sameAllowMask) {
          text.projectArgmax(graph, weights.output, headIn, batchGreedyIds, totalVerifyRows, commonAllowMask);
        } else {
          std::array<uint32_t, 8> masks{};
          for (const auto &item : batch) {
            if (!item.last) continue;
            const auto &L = lanes[item.lane];
            for (uint32_t r = 0; r < L.verifyCount; ++r) masks[L.verifyOffset + r] = item.options.allowMask;
          }
          text.projectArgmax(graph, weights.output, headIn, batchGreedyIds, totalVerifyRows, 0u, masks);
        }
        for (const auto &item : batch)
          if (item.last) lanes[item.lane].usedGpuArgmax = true;
      } else {
        text.project(graph, weights.output, headIn, batchLogits, totalVerifyRows, true);
        auto *maskPtr = static_cast<uint32_t *>(verifyRowMasks.contents());
        auto *fPtr = static_cast<TextLogitsFilterRow *>(filterRowParams.contents());
        for (const auto &item : batch) {
          if (!item.last) continue;
          auto &L = lanes[item.lane];
          L.hasLogits = true;
          const bool laneGpuArgmax = item.options.allowMask != 0 && item.options.invTemperature == 0.0f;
          const bool laneGpuFilter = !laneGpuArgmax && item.options.gpuFilterLogits && item.options.invTemperature > 0.0f;
          if (laneGpuArgmax) L.usedGpuArgmax = true;
          if (laneGpuFilter) L.hasFiltered = true;
          const uint32_t mask = item.options.allowMask ? item.options.allowMask : TEXT_ALLOW_ALL;
          for (uint32_t r = 0; r < L.verifyCount; ++r) {
            maskPtr[L.verifyOffset + r] = mask;
            fPtr[L.verifyOffset + r] =
                laneGpuFilter ? TextLogitsFilterRow{mask, item.options.invTemperature, item.options.filterCutoffOffset, 1u}
                              : TextLogitsFilterRow{TEXT_ALLOW_ALL, 0.0f, 0.0f, 0u};
          }
        }
        if (anyGpuArgmax)
          text.logitsArgmax(graph, batchLogits, verifyRowMasks, batchGreedyIds, totalVerifyRows, vocabulary);
        if (anyGpuFilter)
          text.filterLogits(graph, batchLogits, filterRowParams, filterSummaries, filterTgSums, filterCandidates,
                            totalVerifyRows, vocabulary);
      }
    }

    // 4. Draft context update: DFlash2 prefill context or built-in MTP KV rebuild.
    if (hasExternalDraft) {
      if (phase == Phase::Prefill) {
        for (const auto &item : batch) {
          const auto &L = lanes[item.lane];
          const uint32_t need = std::min(L.batchRows, ExecutionLimits::draftContextTokens);
          if (!need) continue;
          const uint32_t skip = L.batchRows - need;
          const uint32_t srcRow = L.batchRowOffset + skip;
          const uint32_t startPos = L.used + skip;
          const uint64_t srcOffset = uint64_t{srcRow} * tapRowBytes;
          ops::RoPE::addDraftRangeTables(graph, dflashInvFreq, dflashPrefill.ropeCos, dflashPrefill.ropeSin, need,
                                         startPos, ExecutionLimits::prefillTokenBudget);
          DFlashPrefillBuffers preBufs = dflashPrefill;
          preBufs.capturedTargetHidden =
              backend.view(capturedHiddenBuf, srcOffset, capturedHiddenBuf.sizeBytes() - srcOffset);
          const DFlashPrefillSpan span{0u, need, startPos, L.draftRing->layers(), L.draftWindow->buffer()};
          dflash->addContextPrefill(graph, preBufs, need, {&span, 1}, {});
        }
      }
    } else {
      std::vector<ops::AttentionLane> cacheLanes;
      cacheLanes.reserve(batch.size());
      auto *cacheMetaPtr = static_cast<uint32_t *>(packCacheMeta.contents());
      uint32_t cacheDstOff = 0;
      uint32_t maxCacheCount = 0;
      for (const auto &item : batch) {
        const auto &L = lanes[item.lane];
        const uint32_t skip = L.used ? 0u : 1u;
        if (!L.predict || L.batchRows <= skip) continue;
        const uint32_t count = L.batchRows - skip;
        const uint32_t idx = static_cast<uint32_t>(cacheLanes.size());
        cacheMetaPtr[idx * 4 + 0] = cacheDstOff;
        cacheMetaPtr[idx * 4 + 1] = L.batchRowOffset;
        cacheMetaPtr[idx * 4 + 2] = count;
        cacheMetaPtr[idx * 4 + 3] = (skip << 31) | item.lane;
        cacheLanes.push_back({cacheDstOff, count, L.used + skip - 1, L.pages});
        cacheDstOff += count;
        maxCacheCount = std::max(maxCacheCount, count);
      }
      if (!cacheLanes.empty()) {
        text.packMtpCacheRows(graph, targetIds, batchReadout, prevReadouts, packCacheMeta, mtpCacheTokens,
                              mtpCacheHidden, maxCacheCount, static_cast<uint32_t>(cacheLanes.size()));
        text.predict(graph, weights.predictor, history.back(), mtpCacheTokens, weights.embedding, mtpCacheHidden,
                     cacheLanes, true);
      }
    }

    auto ticket = backend.submitCommandAsync(graph.command(), std::move(completion));
    for (const auto &item : batch) lanes[item.lane].used += lanes[item.lane].batchRows;
    return ticket;
  }
};

NemoChonk::NemoChonk(MetalBackend &backend, const std::filesystem::path &directory, uint32_t context, uint32_t chunk,
                     uint32_t imagePatches, uint32_t lanes, bool quantizeTrunk, NemoExpertStreaming expertStreaming,
                     std::optional<std::filesystem::path> draftDirectory)
    : impl_(std::make_unique<Impl>(backend, directory, context, chunk, imagePatches, lanes, quantizeTrunk,
                                   expertStreaming, std::move(draftDirectory))) {}

NemoChonk::~NemoChonk() = default;
WeightMemory &NemoChonk::weightMemory() noexcept { return *impl_->weightMem; }
std::span<ElasticPool *const> NemoChonk::pools() noexcept { return impl_->elasticPools; }
std::optional<ExpertStoreStats> NemoChonk::expertStoreStats() const {
  if (!impl_->expertStore) return std::nullopt;
  return impl_->expertStore->stats();
}
bool NemoChonk::streamsExperts() const noexcept { return impl_->expertStore != nullptr; }
bool NemoChonk::hasPredictor() const noexcept { return impl_->hasPredictor; }
bool NemoChonk::hasExternalDraft() const noexcept { return impl_->hasExternalDraft; }
uint32_t NemoChonk::maxProposals() const noexcept {
  return impl_->hasExternalDraft ? SPLASH_DRAFT_PROPOSAL_TOKENS : (impl_->hasPredictor ? predictionDepth : 0u);
}
metal::AllocationResult NemoChonk::growExpertChunk(const metal::AllocationAdmission &admit) {
  if (!impl_->expertStore) return {};
  return impl_->expertStore->growTowardCap(admit);
}
uint64_t NemoChonk::visionArenaBytes() const noexcept { return impl_->encoder ? impl_->encoder->arenaBytes() : 0; }
uint32_t NemoChonk::lanes() const noexcept { return impl_->numLanes; }
uint32_t NemoChonk::context() const noexcept { return impl_->context; }
uint32_t NemoChonk::poolPages() const noexcept { return impl_->poolPages; }

void NemoChonk::reset(bool predict, uint32_t lane) {
  dropImages(lane);
  impl_->resetLane(lane);
  impl_->laneAt(lane).predict = predict && impl_->hasPredictor;
}

void NemoChonk::dropImages(uint32_t lane) { impl_->laneAt(lane).images.clear(); }

void NemoChonk::prepareImages(const ModelRequest &request, uint32_t laneIndex) {
  auto &model = *impl_;
  auto &lane = model.laneAt(laneIndex);
  auto &backend = model.backend;
  auto pixels = request.imagePixels;
  for (const auto &image : request.images) {
    const auto bytes = image.pixelBytes(imagePatchPixels);
    const auto width = image.gridWidth / 2, height = image.gridHeight / 2;
    if (image.rowSeparators != imageRowSeparators || image.end() > request.prompt.size())
      throw std::invalid_argument("invalid Pixtral image span");
    if (image.end() <= request.restoredTokens) {
      if (!image.pixelsOmitted) {
        if (pixels.size() < bytes) throw std::invalid_argument("invalid Pixtral image span");
        pixels = pixels.subspan(bytes);
      }
      continue;
    }
    if (!model.encoder || image.pixelsOmitted || pixels.size() < bytes)
      throw std::invalid_argument("invalid Pixtral image span");
    const auto input = shared(backend, bytes, "Pixtral image");
    std::memcpy(input.contents(), pixels.data(), bytes);
    pixels = pixels.subspan(bytes);
    const auto output = shared(backend, image.tokens * Impl::rowBytes, "image embeddings");
    CommandGraph graph;
    model.encoder->encode(graph, image.grid(), input, output);
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    // Each grid row has its own separator. Those positions keep the text
    // embedding even when the row straddles two prefill commands.
    for (uint32_t y = 0; y < height; ++y) {
      const auto start = image.offset + y * (width + 1);
      const auto row = request.prompt.subspan(start, width);
      if (!std::ranges::all_of(row, [](uint32_t id) { return id == 10; }) ||
          request.prompt[start + width] != (y + 1 == height ? 13u : 12u))
        throw std::invalid_argument("invalid Pixtral image markers");
      lane.images.push_back({start, width, backend.view(output, y * width * Impl::rowBytes, width * Impl::rowBytes)});
    }
  }
}

uint32_t NemoChonk::length(uint32_t lane) const noexcept { return impl_->lanes.at(lane).used; }

std::span<const float> NemoChonk::append(std::span<const uint32_t> tokens) {
  auto &lane = impl_->laneAt(0);
  if (tokens.empty() || tokens.size() > impl_->context - lane.used)
    throw std::invalid_argument("NemoChonk input outside the context window");
  if (std::any_of(tokens.begin(), tokens.end(), [](auto id) { return id >= vocabulary; }))
    throw std::invalid_argument("NemoChonk token outside the vocabulary");
  const uint32_t perLanePages = pageCount(impl_->context);
  std::vector<uint32_t> identityPages(perLanePages);
  for (uint32_t i = 0; i < perLanePages; ++i) identityPages[i] = i;
  while (!tokens.empty()) {
    const auto part = tokens.first(std::min<size_t>(impl_->capacity, tokens.size()));
    tokens = tokens.subspan(part.size());
    const LaneSubmit item{0u, part, tokens.empty(), identityPages, 0u, {}};
    static_cast<void>(impl_->forwardBatch({&item, 1}, {}, Phase::Prefill).wait());
    finishStep(0);
  }
  return logits(0);
}

metal::CommandTicket NemoChonk::submitBatch(std::span<const LaneSubmit> batch, metal::CommandCompletion completion,
                                             Phase phase) {
  return impl_->forwardBatch(batch, std::move(completion), phase);
}

std::span<const float> NemoChonk::logits(uint32_t lane) const {
  return {static_cast<const float *>(impl_->laneAt(lane).logits.contents()), vocabulary};
}

uint32_t NemoChonk::proposal(uint32_t index, uint32_t laneIndex) const {
  const auto &L = impl_->laneAt(laneIndex);
  if (index >= L.pending) throw std::out_of_range("prediction index");
  return static_cast<const uint32_t *>(impl_->targetIds.contents())[L.batchRowOffset + index + 1];
}

uint32_t NemoChonk::dflashProposalCount(uint32_t laneIndex) const {
  const auto &L = impl_->laneAt(laneIndex);
  if (!impl_->hasExternalDraft || !L.pending) return 0;
  const uint32_t size = static_cast<const uint32_t *>(impl_->dflashSelector.treeSizes.contents())[L.predSlot];
  return size > 1 ? std::min<uint32_t>(L.pending, size - 1) : 0u;
}

NemoProposalDist NemoChonk::proposalDist(uint32_t index, uint32_t laneIndex) const {
  const auto &L = impl_->laneAt(laneIndex);
  if (index >= L.pending) throw std::out_of_range("proposal distribution index");
  if (impl_->hasExternalDraft) {
    const uint32_t token = static_cast<const uint32_t *>(impl_->dflashSelector.treeTokens.contents())
        [uint64_t{L.predSlot} * SPLASH_TARGET_VERIFY_ROWS + index + 1];
    const auto *cands = static_cast<const uint32_t *>(impl_->dflashSelector.candidates.contents()) +
                        (uint64_t{L.predSlot} * SPLASH_DRAFT_PROPOSAL_TOKENS + index) * SPLASH_DRAFT_CANDIDATES;
    const auto *probs = static_cast<const float *>(impl_->dflashSelector.treeNext.contents()) +
                        (uint64_t{L.predSlot} * SPLASH_TARGET_VERIFY_ROWS + index) * SPLASH_DRAFT_CANDIDATES;
    return {token, {cands, SPLASH_DRAFT_CANDIDATES}, {probs, SPLASH_DRAFT_CANDIDATES}};
  }
  if (!impl_->hasPredictor) throw std::out_of_range("proposal distribution unavailable");
  const auto &d = static_cast<const TextProxySampleDist *>(impl_->proxySampleDist.contents())
      [uint64_t{index} * impl_->numLanes + L.predSlot];
  const uint32_t n = std::min<uint32_t>(d.count, TEXT_PROXY_TOP_CANDS);
  return {d.token, {d.ids, n}, {d.probs, n}};
}

uint32_t NemoChonk::verifiedArgmax(uint32_t index, uint32_t laneIndex) const {
  const auto &L = impl_->laneAt(laneIndex);
  if (index > L.pending || !L.usedGpuArgmax) throw std::out_of_range("verification argmax index");
  return static_cast<const uint32_t *>(impl_->batchGreedyIds.contents())[L.verifyOffset + index];
}

std::span<const float> NemoChonk::verifiedLogits(uint32_t index, uint32_t laneIndex) const {
  const auto &L = impl_->laneAt(laneIndex);
  if (index > L.pending || !L.hasLogits) throw std::out_of_range("verification index");
  return {static_cast<const float *>(impl_->batchLogits.contents()) + uint64_t{L.verifyOffset + index} * vocabulary,
          vocabulary};
}

std::optional<NemoFilteredLogits> NemoChonk::verifiedFiltered(uint32_t index, uint32_t laneIndex) const {
  const auto &L = impl_->laneAt(laneIndex);
  if (index > L.pending || !L.hasFiltered) return std::nullopt;
  const uint32_t row = L.verifyOffset + index;
  const auto &s = static_cast<const TextLogitsSummary *>(impl_->filterSummaries.contents())[row];
  const auto *tg = static_cast<const float *>(impl_->filterTgSums.contents()) + uint64_t{row} * TEXT_FILTER_GROUPS;
  double sum = 0.0;
  for (uint32_t g = 0; g < TEXT_FILTER_GROUPS; ++g) sum += tg[g];
  const auto *cands =
      static_cast<const TextCandidate *>(impl_->filterCandidates.contents()) + uint64_t{row} * TEXT_MAX_CANDIDATES;
  return NemoFilteredLogits{s.max_val, s.nonfinite != 0, s.overflow != 0, sum,
                            {cands, std::min<uint32_t>(s.count, TEXT_MAX_CANDIDATES)}};
}

void NemoChonk::commit(uint32_t acceptedProposals, uint32_t laneIndex, bool copyLogits) {
  auto &L = impl_->laneAt(laneIndex);
  if (!L.pending || acceptedProposals > L.pending) throw std::invalid_argument("invalid verified prefix");
  for (auto &state : L.states) ops::DeltaProduct::commit(state, acceptedProposals + 1);
  L.used -= L.pending - acceptedProposals;
  const auto *srcReadout = static_cast<const uint8_t *>(impl_->batchReadout.contents()) +
                           uint64_t{L.batchRowOffset + acceptedProposals} * Impl::rowBytes;
  auto *dstReadout = static_cast<uint8_t *>(impl_->prevReadouts.contents()) + uint64_t{laneIndex} * Impl::rowBytes;
  std::memcpy(dstReadout, srcReadout, Impl::rowBytes);
  if (impl_->hasExternalDraft && L.pendingDraftCommit) {
    const uint32_t count = acceptedProposals + 1;
    const auto *srcTap = static_cast<const uint8_t *>(impl_->capturedHiddenBuf.contents()) +
                         uint64_t{L.batchRowOffset} * Impl::tapRowBytes;
    std::memcpy(L.pendingContextHidden.contents(), srcTap, uint64_t{count} * Impl::tapRowBytes);
    L.pendingContextStart = L.lastStartPos;
    L.pendingContextRows = count;
    L.pendingDraftCommit = false;
  }
  if (copyLogits && L.hasLogits) {
    const auto *srcLogits =
        static_cast<const float *>(impl_->batchLogits.contents()) + uint64_t{L.verifyOffset + acceptedProposals} * vocabulary;
    std::memcpy(L.logits.contents(), srcLogits, uint64_t{vocabulary} * 4);
  }
  L.pending = 0;
}

void NemoChonk::finishStep(uint32_t laneIndex, bool copyLogits) {
  auto &L = impl_->laneAt(laneIndex);
  if (!L.batchRows) return;
  const auto *srcReadout = static_cast<const uint8_t *>(impl_->batchReadout.contents()) +
                           uint64_t{L.batchRowOffset + L.batchRows - 1} * Impl::rowBytes;
  auto *dstReadout = static_cast<uint8_t *>(impl_->prevReadouts.contents()) + uint64_t{laneIndex} * Impl::rowBytes;
  std::memcpy(dstReadout, srcReadout, Impl::rowBytes);
  if (impl_->hasExternalDraft && L.pendingDraftCommit) {
    const uint32_t count = std::min(L.batchRows, Impl::verifyRows);
    const uint32_t srcRow = L.batchRowOffset + (L.batchRows - count);
    const auto *srcTap =
        static_cast<const uint8_t *>(impl_->capturedHiddenBuf.contents()) + uint64_t{srcRow} * Impl::tapRowBytes;
    std::memcpy(L.pendingContextHidden.contents(), srcTap, uint64_t{count} * Impl::tapRowBytes);
    L.pendingContextStart = L.lastStartPos + (L.batchRows - count);
    L.pendingContextRows = count;
    L.pendingDraftCommit = false;
  }
  if (copyLogits && L.hasLogits) {
    const auto *srcLogits =
        static_cast<const float *>(impl_->batchLogits.contents()) + uint64_t{L.verifyOffset} * vocabulary;
    std::memcpy(L.logits.contents(), srcLogits, uint64_t{vocabulary} * 4);
  }
}

uint64_t NemoChonk::pageBytes() {
  const uint64_t targetLayers = static_cast<uint64_t>(std::ranges::count(kLayers, '*'));
  const uint64_t targetPerToken = 2 * (SPARSE_MQA_WIDTH + SPARSE_MQA_WIDTH / 128u) + SPARSE_INDEX_WIDTH + 1u;
  const uint64_t predictorPerToken = targetPerToken;
  return kv::kPageTokens * (targetLayers * targetPerToken + predictorPerToken);
}

uint64_t NemoChonk::stateSnapshotBytes(bool externalDraft) {
  const uint64_t deltaLayers = static_cast<uint64_t>(std::ranges::count(kLayers, 'M'));
  uint64_t perLayer = ops::DeltaProduct::stateBytes;
  for (uint32_t j = 0; j < 3; ++j) perLayer += uint64_t{GDP_TAPS - 1} * ops::DeltaProduct::widths[j] * 2;
  const uint64_t base = deltaLayers * perLayer + Impl::rowBytes;
  return externalDraft ? (base + ops::DraftAttention::contextWindowBytes(WIDE_WIDTH)) : base;
}

uint64_t NemoChonk::snapshotBytes() const noexcept { return stateSnapshotBytes(impl_->hasExternalDraft); }

void NemoChonk::captureState(uint32_t laneIndex, std::span<uint8_t> dst) const {
  const auto &L = impl_->laneAt(laneIndex);
  if (L.pending) throw std::logic_error("cannot capture uncommitted NemoChonk state");
  if (dst.size() != snapshotBytes()) throw std::invalid_argument("invalid NemoChonk state snapshot size");
  if (impl_->hasExternalDraft && L.pendingContextRows) impl_->flushPendingDraftContext(laneIndex);
  size_t off = 0;
  for (const auto &s : L.states) {
    for (uint32_t j = 0; j < 3; ++j) {
      const size_t bytes = size_t{GDP_TAPS - 1} * ops::DeltaProduct::widths[j] * 2;
      const auto *src = static_cast<const uint8_t *>(s.history[j].contents()) + size_t{s.slot} * bytes;
      std::memcpy(dst.data() + off, src, bytes);
      off += bytes;
    }
    const size_t memBytes = ops::DeltaProduct::stateBytes;
    const auto *src = static_cast<const uint8_t *>(s.memory.contents()) + size_t{s.slot} * memBytes;
    std::memcpy(dst.data() + off, src, memBytes);
    off += memBytes;
  }
  const auto *readout = static_cast<const uint8_t *>(impl_->prevReadouts.contents()) + size_t{laneIndex} * Impl::rowBytes;
  std::memcpy(dst.data() + off, readout, Impl::rowBytes);
  off += Impl::rowBytes;
  if (impl_->hasExternalDraft) {
    const auto &win = L.draftWindow->buffer();
    std::memcpy(dst.data() + off, win.contents(), win.sizeBytes());
  }
}

void NemoChonk::restoreState(uint32_t laneIndex, uint32_t boundary, std::span<const uint8_t> src, bool predict) {
  auto &L = impl_->laneAt(laneIndex);
  if (boundary > impl_->context || src.size() != snapshotBytes())
    throw std::invalid_argument("invalid NemoChonk state restore");
  size_t off = 0;
  for (auto &s : L.states) {
    for (uint32_t j = 0; j < 3; ++j) {
      const size_t bytes = size_t{GDP_TAPS - 1} * ops::DeltaProduct::widths[j] * 2;
      std::memcpy(s.history[j].contents(), src.data() + off, bytes);
      off += bytes;
    }
    const size_t memBytes = ops::DeltaProduct::stateBytes;
    std::memcpy(s.memory.contents(), src.data() + off, memBytes);
    off += memBytes;
    s.slot = 0;
  }
  auto *readout = static_cast<uint8_t *>(impl_->prevReadouts.contents()) + size_t{laneIndex} * Impl::rowBytes;
  std::memcpy(readout, src.data() + off, Impl::rowBytes);
  off += Impl::rowBytes;
  if (impl_->hasExternalDraft) {
    auto &win = L.draftWindow->buffer();
    std::memcpy(win.contents(), src.data() + off, win.sizeBytes());
    L.pendingContextRows = 0;
    L.pendingDraftCommit = false;
    L.needsDraftRebuild = boundary > 0;
  }
  L.used = boundary;
  L.pending = 0;
  L.predict = predict && impl_->hasPredictor;
  L.batchRowOffset = L.batchRows = L.verifyOffset = L.verifyCount = L.predSlot = 0;
  L.usedGpuArgmax = L.hasLogits = L.hasFiltered = false;
}

void NemoChonk::copyPage(uint32_t from, uint32_t to) {
  if (std::max(from, to) >= impl_->poolPages) throw std::out_of_range("NemoChonk cache page");
  for (auto &layer : impl_->history)
    for (const auto &buffer :
         {layer.keys, layer.keyScales, layer.values, layer.valueScales, layer.index, layer.indexScales}) {
      if (!buffer) continue;
      auto *base = static_cast<uint8_t *>(buffer.contents());
      const size_t bytes = buffer.sizeBytes() / impl_->poolPages;
      std::memmove(base + to * bytes, base + from * bytes, bytes);
    }
}

void NemoChonk::clearPage(uint32_t page) {
  if (page >= impl_->poolPages) throw std::out_of_range("NemoChonk cache page");
  for (auto &layer : impl_->history)
    for (const auto &buffer :
         {layer.keys, layer.keyScales, layer.values, layer.valueScales, layer.index, layer.indexScales}) {
      if (!buffer) continue;
      const size_t bytes = buffer.sizeBytes() / impl_->poolPages;
      std::memset(static_cast<uint8_t *>(buffer.contents()) + page * bytes, 0, bytes);
    }
}

} // namespace splash::model
