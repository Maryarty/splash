#include "DFlashDraft.hpp"
#include "Checked.hpp"
#include "DraftCheckpoint.hpp"
#include "metal/abi/DraftAttention.h"
#include "metal/abi/QuantFormat.h"
#include "ops/Embedding.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace splash::model {
namespace {

void requireLayout(const DFlashDraftLayout &layout) {
  if (!layout.layers || !layout.hiddenSize || !layout.vocabularySize ||
      !layout.dynamicSize || !layout.qkvSize || !layout.attentionSize ||
      !layout.intermediateSize || !layout.attentionHeadDimension ||
      !(layout.rotaryTheta > 0.0F) ||
      !layout.targetLayerCount || !layout.selectorRank ||
      !layout.kvHeads) {
    throw WeightStoreError("DFlash draft layout contains a zero dimension");
  }
  if (layout.selectorRank != SPLASH_DRAFT_SELECTOR_RANK) {
    throw WeightStoreError("draft selector kernels are compiled for rank " +
                           std::to_string(SPLASH_DRAFT_SELECTOR_RANK));
  }
}

// The key and value rows of each layer's fused QKV projection, a view of its
// rows (ops::Projection::rows) without a copy.
std::vector<ops::Projection> contextKvRows(const metal::MetalBackend &backend,
                                           const DFlashDraftWeights &weights) {
  const DFlashDraftLayout &layout = weights.layout;
  std::vector<ops::Projection> result;
  result.reserve(weights.layers.size());
  for (const DFlashDraftLayerWeights &layer : weights.layers)
    result.push_back(layer.qkvProjection.rows(backend, {{layout.attentionSize, layout.contextKvSize()}}));
  return result;
}

// The head's rows of the subset's tokens (ops::DraftVocabulary::rows); the
// head itself for the whole vocabulary.
ops::Projection subsetRows(const metal::MetalBackend &backend, const ops::Projection &head,
                           ops::DraftVocabulary subset) {
  if (subset == ops::DraftVocabulary{}) return head;
  const std::array<ops::Projection::RowRange, 2> rows = subset.rows(head.outputSize);
  return head.rows(backend, {rows[0], rows[1]});
}

// Loads a binary little-endian uint32_t token ID list, validates every ID is
// below `vocabularySize`, sorts ascending, and deduplicates.
std::vector<uint32_t> loadCompactVocabIds(const char *path, uint32_t vocabularySize) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in)
    throw std::runtime_error(std::string("failed to open SPLASH_DRAFT_VOCAB file: ") + path);
  const std::streamoff size = in.tellg();
  if (size <= 0 || (size % static_cast<std::streamoff>(sizeof(uint32_t))) != 0)
    throw std::runtime_error(std::string("SPLASH_DRAFT_VOCAB file size must be a positive multiple of 4: ") + path);
  const size_t count = static_cast<size_t>(size) / sizeof(uint32_t);
  std::vector<uint32_t> ids(count);
  in.seekg(0, std::ios::beg);
  in.read(reinterpret_cast<char *>(ids.data()), static_cast<std::streamsize>(size));
  if (!in)
    throw std::runtime_error(std::string("failed to read SPLASH_DRAFT_VOCAB file: ") + path);
  for (const uint32_t id : ids) {
    if (id >= vocabularySize)
      throw std::invalid_argument("SPLASH_DRAFT_VOCAB token id " + std::to_string(id) +
                                  " is out of range for vocabulary size " + std::to_string(vocabularySize));
  }
  std::sort(ids.begin(), ids.end());
  ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
  return ids;
}

// Builds a compacted projection by scatter-copying rows `ids` from `head`
// (padded up to a multiple of QUANT_TILE_ROWS, zero-filling padding rows).
struct CompactHeadResult final {
  ops::Projection projection;
  uint32_t paddedRows = 0;
  uint64_t totalBytes = 0;
};

CompactHeadResult buildCompactHead(metal::MetalBackend &backend, const ops::Projection &head,
                                   std::span<const uint32_t> ids) {
  if (head.blocks().segments.size() != 1 || head.planeInputs())
    throw std::invalid_argument("SPLASH_DRAFT_VOCAB requires a single-segment vocabulary head");
  const ops::QuantizedSegment &tensor = head.blocks().segments.front();
  const uint32_t compactCount = static_cast<uint32_t>(ids.size());
  const uint32_t paddedRows = static_cast<uint32_t>(
      ((uint64_t{compactCount} + QUANT_TILE_ROWS - 1) / QUANT_TILE_ROWS) * QUANT_TILE_ROWS);

  ops::QuantizedSegment segment;
  uint64_t totalBytes = 0;
  if (tensor.isFloat()) {
    const uint64_t rowBytes = ops::QuantizedSegment::rowBytes(tensor.formatId, tensor.inputSize);
    const auto *srcRows = static_cast<const uint8_t *>(tensor.plane0.contents());
    if (!srcRows)
      throw std::runtime_error("SPLASH_DRAFT_VOCAB requires CPU-accessible head weights");
    const uint64_t dstBytes = uint64_t{paddedRows} * rowBytes;
    metal::MetalBuffer dstBuf =
        backend.allocateBuffer(dstBytes, metal::BufferStorage::Shared, "draft-compact-head-rows");
    auto *dstRows = static_cast<uint8_t *>(dstBuf.contents());
    std::memset(dstRows, 0, dstBytes);
    for (uint32_t dstRow = 0; dstRow < compactCount; ++dstRow) {
      std::memcpy(dstRows + uint64_t{dstRow} * rowBytes, srcRows + uint64_t{ids[dstRow]} * rowBytes, rowBytes);
    }
    segment = ops::QuantizedSegment::rows(tensor.formatId, paddedRows, tensor.inputSize, std::move(dstBuf));
    totalBytes = dstBytes;
  } else {
    const QuantFormat &fmt = tensor.format();
    const uint32_t groups = tensor.inputSize / 32;
    const uint32_t metaUnits = groups / fmt.meta_groups;
    const auto *srcP0 = static_cast<const uint8_t *>(tensor.plane0.contents());
    const auto *srcP1 = fmt.plane1_bytes ? static_cast<const uint8_t *>(tensor.plane1.contents()) : nullptr;
    const auto *srcMeta = static_cast<const uint8_t *>(tensor.meta.contents());
    if (!srcP0 || !srcMeta || (fmt.plane1_bytes && !srcP1))
      throw std::runtime_error("SPLASH_DRAFT_VOCAB requires CPU-accessible head weight planes");

    const uint64_t plane0Bytes = uint64_t{paddedRows} * groups * fmt.plane0_bytes;
    const uint64_t plane1Bytes = fmt.plane1_bytes ? uint64_t{paddedRows} * groups * fmt.plane1_bytes : 0;
    const uint64_t metaBytes = uint64_t{paddedRows} * metaUnits * fmt.meta_bytes;

    metal::MetalBuffer dstP0Buf =
        backend.allocateBuffer(plane0Bytes, metal::BufferStorage::Shared, "draft-compact-head-plane0");
    auto *dstP0 = static_cast<uint8_t *>(dstP0Buf.contents());
    std::memset(dstP0, 0, plane0Bytes);

    metal::MetalBuffer dstP1Buf;
    uint8_t *dstP1 = nullptr;
    if (plane1Bytes) {
      dstP1Buf = backend.allocateBuffer(plane1Bytes, metal::BufferStorage::Shared, "draft-compact-head-plane1");
      dstP1 = static_cast<uint8_t *>(dstP1Buf.contents());
      std::memset(dstP1, 0, plane1Bytes);
    }

    metal::MetalBuffer dstMetaBuf =
        backend.allocateBuffer(metaBytes, metal::BufferStorage::Shared, "draft-compact-head-meta");
    auto *dstMeta = static_cast<uint8_t *>(dstMetaBuf.contents());
    std::memset(dstMeta, 0, metaBytes);

    for (uint32_t dstRow = 0; dstRow < compactCount; ++dstRow) {
      const uint32_t srcRow = ids[dstRow];
      for (uint32_t g = 0; g < groups; ++g) {
        const uint64_t srcIdx = quant_tile_index(srcRow, g, groups);
        const uint64_t dstIdx = quant_tile_index(dstRow, g, groups);
        std::memcpy(dstP0 + dstIdx * fmt.plane0_bytes, srcP0 + srcIdx * fmt.plane0_bytes, fmt.plane0_bytes);
        if (dstP1)
          std::memcpy(dstP1 + dstIdx * fmt.plane1_bytes, srcP1 + srcIdx * fmt.plane1_bytes, fmt.plane1_bytes);
      }
      for (uint32_t m = 0; m < metaUnits; ++m) {
        const uint64_t srcIdx = quant_tile_index(srcRow, m, metaUnits);
        const uint64_t dstIdx = quant_tile_index(dstRow, m, metaUnits);
        std::memcpy(dstMeta + dstIdx * fmt.meta_bytes, srcMeta + srcIdx * fmt.meta_bytes, fmt.meta_bytes);
      }
    }

    segment = ops::QuantizedSegment::planes(tensor.formatId, paddedRows, tensor.inputSize, std::move(dstP0Buf),
                                            std::move(dstP1Buf), std::move(dstMetaBuf));
    totalBytes = plane0Bytes + plane1Bytes + metaBytes;
  }

  ops::Projection compact(paddedRows, head.inputSize, ops::BlockWeights{{std::move(segment)}});
  compact.destination = head.destination;
  compact.rotation = head.rotation;
  return {std::move(compact), paddedRows, totalBytes};
}

} // namespace

DFlashDraftLayout draftLayout(uint32_t hiddenSize, uint32_t vocabularySize, uint32_t layers,
                              uint32_t intermediateSize, float rotaryTheta, std::span<const uint32_t> targetLayers,
                              DraftAttentionHeads heads) {
  constexpr uint32_t most = ExecutionLimits::maximumDraftTargetLayers;
  if (targetLayers.empty() || targetLayers.size() > most ||
      std::ranges::adjacent_find(targetLayers, std::ranges::greater_equal{}) != targetLayers.end())
    throw std::invalid_argument("a DFlash2 draft reads 1 to " + std::to_string(most) +
                                " target layers, ascending");
  if (!layers) throw std::invalid_argument("a DFlash2 draft has at least one layer");
  // Its projections quantize in groups of 64 columns (DraftCheckpoint.cpp).
  if (!intermediateSize || intermediateSize % 64)
    throw std::invalid_argument("a DFlash2 draft's intermediate size is a positive multiple of 64");
  if (!(rotaryTheta > 0)) throw std::invalid_argument("a DFlash2 draft's rotary theta is positive");
  if (!draft_heads_compiled(heads.query, heads.kv)) {
    std::vector<std::string> pairs;
#define SPLASH_DRAFT_HEADS_NAME(q, kv, suffix, kv_suffix) pairs.push_back(std::to_string(q) + " over " + std::to_string(kv));
    SPLASH_DRAFT_HEAD_PAIRS(SPLASH_DRAFT_HEADS_NAME)
#undef SPLASH_DRAFT_HEADS_NAME
    std::string compiled = pairs.front();
    for (size_t i = 1; i < pairs.size(); ++i) compiled += (i + 1 == pairs.size() ? " and " : ", ") + pairs[i];
    throw std::invalid_argument("a DFlash2 draft's attention has " + std::to_string(heads.query) + " query heads over " +
                                std::to_string(heads.kv) + " KV heads; the draft kernels are built for " + compiled);
  }
  DFlashDraftLayout layout{.layers = layers,
                           .hiddenSize = hiddenSize,
                           .vocabularySize = vocabularySize,
                           .dynamicSize = draft_dynamic_width(hiddenSize),
                           .qkvSize = draft_qkv_width(heads.query, heads.kv),
                           .attentionSize = draft_attention_width(heads.query),
                           .intermediateSize = intermediateSize,
                           .attentionHeadDimension = SPLASH_DRAFT_HEAD_DIMENSION,
                           .rotaryTheta = rotaryTheta,
                           .selectorRank = SPLASH_DRAFT_SELECTOR_RANK,
                           .kvHeads = heads.kv,
                           .causalAttention = heads.causal,
                           .targetLayerCount = static_cast<uint32_t>(targetLayers.size())};
  std::ranges::copy(targetLayers, layout.targetLayers.begin());
  requireLayout(layout);
  return layout;
}

DFlashDraftRing::DFlashDraftRing(
    metal::MetalBackend &backend, std::shared_ptr<StateAllocationTracker> tracker,
    DraftStateLayout layout, std::string_view label)
    : tracker_(std::move(tracker)), layers_(layout.layers) {
  if (!tracker_)
    throw std::invalid_argument("draft state allocation tracker is empty");
  const uint64_t before = backend.memoryStats().allocatedBytes;
  const metal::MetalBuffer base = backend.allocateBuffer(
      layout.ringBytes(), metal::BufferStorage::Shared, label);
  uint64_t cursor = 0;
  for (DFlashDraftRingLayer &layer : layers_) {
    layer.keys = backend.view(base, cursor, layout.tensorBytes());
    cursor += layout.tensorBytes();
    layer.values = backend.view(base, cursor, layout.tensorBytes());
    cursor += layout.tensorBytes();
  }
  if (cursor != layout.ringBytes())
    throw std::logic_error("draft ring accounting mismatch");
  actualAllocatedBytes_ =
      metal::allocationDelta(before, backend.memoryStats().allocatedBytes);
  if (actualAllocatedBytes_ < layout.ringBytes())
    throw std::logic_error("draft ring allocation is below declared bytes");
  tracker_->bytes.fetch_add(actualAllocatedBytes_, std::memory_order_relaxed);
}

DFlashDraftRing::~DFlashDraftRing() {
  tracker_->bytes.fetch_sub(actualAllocatedBytes_, std::memory_order_relaxed);
}

DFlashContextWindow::DFlashContextWindow(
    metal::MetalBackend &backend, std::shared_ptr<StateAllocationTracker> tracker,
    DraftStateLayout layout, std::string_view label)
    : tracker_(std::move(tracker)) {
  if (!tracker_)
    throw std::invalid_argument("draft state allocation tracker is empty");
  const uint64_t before = backend.memoryStats().allocatedBytes;
  buffer_ = backend.allocateBuffer(layout.windowBytes(), metal::BufferStorage::Shared, label);
  actualAllocatedBytes_ =
      metal::allocationDelta(before, backend.memoryStats().allocatedBytes);
  if (actualAllocatedBytes_ < layout.windowBytes())
    throw std::logic_error("context window allocation is below declared bytes");
  tracker_->bytes.fetch_add(actualAllocatedBytes_, std::memory_order_relaxed);
}

DFlashContextWindow::~DFlashContextWindow() {
  tracker_->bytes.fetch_sub(actualAllocatedBytes_, std::memory_order_relaxed);
}

DFlashDraft::DFlashDraft(const DFlashDraftWeights &weights,
                         metal::MetalBackend &backend,
                         const ops::ExecutionPlans &operators,
                         const ops::Projection &head, ops::DraftVocabulary subset,
                         ops::LogitFinishValues finish, ops::StopTokens stopTokens)
    : weights_(weights), backend_(backend), operators_(operators),
      selector_(finish.tokens, stopTokens), head_(head), subset_(subset), finish_(finish),
      subsetHead_(subsetRows(backend, head, subset)),
      contextKvProjections_(contextKvRows(backend, weights)) {
  if (head.outputSize != weights.layout.vocabularySize)
    throw std::invalid_argument("a draft's head is its vocabulary's");
  if (!finish.tokens || finish.tokens > head.outputSize || !(finish.softcap >= 0.0F) ||
      (finish.tokens != head.outputSize && subset != ops::DraftVocabulary{}))
    throw std::invalid_argument("a draft's head finish holds its tokens, a padded head's over its whole vocabulary");

  if (const char *vocabPath = std::getenv("SPLASH_DRAFT_VOCAB"); vocabPath && vocabPath[0] != '\0') {
    const std::vector<uint32_t> ids = loadCompactVocabIds(vocabPath, finish.tokens);
    compactVocabColumns_ = static_cast<uint32_t>(ids.size());
    const uint64_t idsBytes = uint64_t{compactVocabColumns_} * sizeof(uint32_t);
    compactVocabIds_ = backend_.allocateBuffer(idsBytes, metal::BufferStorage::Shared, "draft-compact-vocab-ids");
    std::memcpy(compactVocabIds_.contents(), ids.data(), idsBytes);
    compactHolds_.assign(finish.tokens, 0);
    for (const uint32_t id : ids)
      compactHolds_[id] = 1;
    CompactHeadResult built = buildCompactHead(backend_, head_, ids);
    compactHead_ = std::move(built.projection);
    const double mib = static_cast<double>(built.totalBytes + idsBytes) / (1024.0 * 1024.0);
    std::fprintf(stderr,
                 "SPLASH_DRAFT_VOCAB: loaded %s (%u unique tokens, %u padded rows, %.2f MiB)\n",
                 vocabPath, compactVocabColumns_, built.paddedRows, mib);
  }
}

ops::DraftVocabulary DFlashDraft::vocabulary(ops::DraftVocabulary subset,
                                             std::span<const std::span<const uint32_t>> tokens,
                                             std::span<const uint32_t> anchors) {
  if (tokens.size() != anchors.size())
    throw std::invalid_argument("a draft step's lanes each have tokens and an anchor");
  const auto holds = [&](uint32_t token) { return subset.holds(token); };
  for (size_t lane = 0; lane < anchors.size(); ++lane) {
    const std::span<const uint32_t> read = tokens[lane];
    if (!holds(anchors[lane]) ||
        !std::ranges::all_of(read.last(std::min<size_t>(read.size(), kVocabularyWindow - 1)), holds))
      return {};
  }
  return subset;
}

DFlashDraftStep DFlashDraft::step(std::span<const uint32_t> cacheLengths,
                                  std::span<const std::span<const uint32_t>> tokens,
                                  std::span<const ops::DraftTreeLane> lanes) const {
  std::array<uint32_t, ExecutionLimits::maximumBatchWidth> anchors{};
  if (cacheLengths.size() != lanes.size() || lanes.size() > anchors.size())
    throw std::invalid_argument("a draft step's lanes, a batch's at most, each have a cache length and a tree");
  std::ranges::transform(lanes, anchors.begin(), &ops::DraftTreeLane::anchor);
  const std::span<const uint32_t> anchorSpan = std::span(anchors).first(lanes.size());
  if (compactVocabIds_) {
    if (tokens.size() != anchorSpan.size())
      throw std::invalid_argument("a draft step's lanes each have tokens and an anchor");
    const auto holds = [&](uint32_t token) {
      return token < compactHolds_.size() && compactHolds_[token] != 0;
    };
    bool allInCompact = true;
    for (size_t lane = 0; lane < anchorSpan.size(); ++lane) {
      const std::span<const uint32_t> read = tokens[lane];
      if (!holds(anchorSpan[lane]) ||
          !std::ranges::all_of(read.last(std::min<size_t>(read.size(), kVocabularyWindow - 1)), holds)) {
        allInCompact = false;
        break;
      }
    }
    return {cacheLengths, lanes, {}, allInCompact};
  }
  return {cacheLengths, lanes, vocabulary(subset_, tokens, anchorSpan), false};
}

const ops::Projection &DFlashDraft::head(ops::DraftVocabulary vocabulary) const {
  if (vocabulary == subset_) return subsetHead_;
  if (vocabulary == ops::DraftVocabulary{}) return head_;
  throw std::invalid_argument("a draft proposes from the whole vocabulary or its subset");
}

void DFlashDraft::addSelection(metal::CommandGraph &graph, const ops::DraftSelectorBuffers &buffers,
                               const DFlashDraftStep &step) const {
  if (step.useCompactVocab) {
    selector_.add(graph, buffers, {weights_.predecessorCodebook, weights_.successorCodebook}, {},
                  compactHead_.outputSize, step.lanes,
                  operators_.draftSelectorShards(static_cast<uint32_t>(step.lanes.size())), finish_.softcap,
                  compactVocabIds_, compactVocabColumns_);
    return;
  }
  selector_.add(graph, buffers, {weights_.predecessorCodebook, weights_.successorCodebook}, step.vocabulary,
                head(step.vocabulary).outputSize, step.lanes,
                operators_.draftSelectorShards(static_cast<uint32_t>(step.lanes.size())), finish_.softcap);
}

void DFlashDraft::addContextPrefill(
    metal::CommandGraph &graph, DFlashPrefillBuffers buffers, uint32_t rows,
    std::span<const DFlashPrefillSpan> spans,
    std::span<const DFlashWindowCapture> windowCaptures) const {
  if (!rows || rows > ExecutionLimits::prefillTokenBudget || spans.empty())
    throw std::invalid_argument("invalid draft context prefill");
  const DFlashDraftLayout &layout = weights_.layout;
  for (const DFlashPrefillSpan &span : spans) {
    if (span.ring.size() != layout.layers)
      throw std::invalid_argument("draft prefill ring layer mismatch");
  }
  operators_.draftLinear().addProjection(graph, buffers.capturedTargetHidden, weights_.contextProjection,
                                         buffers.projected, rows, buffers.linearScratch);
  ops::Normalization::addRms(graph, buffers.projected, weights_.hiddenNorm, buffers.hidden, layout.hiddenSize,
                             rows);
  const uint64_t rowBytes = uint64_t{layout.hiddenSize} * sizeof(uint16_t);
  const auto store = [&](uint32_t compactRow, uint32_t count, uint32_t startPosition,
                         const metal::MetalBuffer &window) {
    ops::DraftAttention::addWindowStore(graph,
                                        backend_.view(buffers.hidden, compactRow * rowBytes, count * rowBytes),
                                        window, count, startPosition, layout.hiddenSize);
  };
  for (const DFlashPrefillSpan &span : spans)
    store(span.compactRow, span.rows, span.startPosition, span.window);
  // Only the window: a cached state keeps no rings.
  for (const DFlashWindowCapture &capture : windowCaptures)
    store(capture.compactRow, capture.rows, capture.startPosition, capture.window);
  addContextKv(graph, buffers, rows, spans);
}

void DFlashDraft::addContextRebuild(metal::CommandGraph &graph,
                                    DFlashPrefillBuffers buffers,
                                    const metal::MetalBuffer &window,
                                    std::span<const DFlashDraftRingLayer> ring,
                                    uint32_t rows, uint32_t startPosition) const {
  static_assert(ExecutionLimits::draftContextTokens <= ExecutionLimits::prefillTokenBudget,
                "a whole draft window passes through buffers of one prefill chunk's rows");
  const DFlashDraftLayout &layout = weights_.layout;
  if (!rows || rows > ExecutionLimits::draftContextTokens || ring.size() != layout.layers)
    throw std::invalid_argument("invalid draft context rebuild");
  ops::DraftAttention::addWindowLoad(graph, window, buffers.hidden, rows, startPosition,
                                     layout.hiddenSize);
  const DFlashPrefillSpan span{0, rows, startPosition, ring, window};
  addContextKv(graph, buffers, rows, {&span, 1});
}

void DFlashDraft::addContextKv(metal::CommandGraph &graph,
                               const DFlashPrefillBuffers &buffers, uint32_t rows,
                               std::span<const DFlashPrefillSpan> spans) const {
  const DFlashDraftLayout &layout = weights_.layout;
  for (uint32_t layer = 0; layer < layout.layers; ++layer) {
    operators_.draftLinear().addProjection(graph, buffers.hidden, contextKvProjections_[layer], buffers.contextKv,
                                           rows, buffers.linearScratch);
    for (const DFlashPrefillSpan &span : spans) {
      const uint64_t kvOffset =
          uint64_t{span.compactRow} * layout.contextKvSize() * sizeof(uint16_t);
      const uint64_t ropeOffset =
          uint64_t{span.compactRow} * (layout.attentionHeadDimension / 2) * sizeof(float);
      ops::DraftAttention::addContextPrefill(
          graph,
          backend_.view(buffers.contextKv, kvOffset,
                        uint64_t{span.rows} * layout.contextKvSize() *
                            sizeof(uint16_t)),
          weights_.layers[layer].keyNorm,
          backend_.view(buffers.ropeCos, ropeOffset,
                        uint64_t{span.rows} * (layout.attentionHeadDimension / 2) * sizeof(float)),
          backend_.view(buffers.ropeSin, ropeOffset,
                        uint64_t{span.rows} * (layout.attentionHeadDimension / 2) * sizeof(float)),
          span.ring[layer].keys, span.ring[layer].values, span.rows,
          span.startPosition, layout.attentionShape());
    }
  }
}

void DFlashDraft::addDecode(metal::CommandGraph &graph, DFlashDecodeBuffers buffers,
                            const DFlashDraftStep &step) const {
  const std::span<const uint32_t> cacheLengths = step.cacheLengths;
  const uint32_t lanes = static_cast<uint32_t>(cacheLengths.size());
  if (!lanes || lanes > ExecutionLimits::maximumBatchWidth ||
      buffers.persistentKeys.size() != weights_.layout.layers ||
      buffers.persistentValues.size() != weights_.layout.layers) {
    throw std::invalid_argument("invalid draft decode batch");
  }
  const DFlashDraftLayout &layout = weights_.layout;
  const uint32_t rows = lanes * ExecutionLimits::draftQueryRows;
  const auto attentionPlan =
      operators_.draftAttention(layout.attentionShape(), lanes);
  const ops::Linear &linear = operators_.draftLinear();
  const ops::LinearScratch &scratch = buffers.linearScratch;

  for (uint32_t layer = 0; layer < layout.layers; ++layer) {
    const uint32_t current = layer & 1;
    const uint32_t next = current ^ 1;
    const DFlashDraftLayerWeights &weights = weights_.layers[layer];
    const ops::LinearPlan attentionDynamicPlan = linear.plan(weights.attentionDynamic, rows);
    const ops::PreparedInput attentionNormalized = ops::Normalization::addRms(
        graph, buffers.hidden[current], weights.inputNorm, buffers.normalized,
        layout.hiddenSize, rows, scratch, attentionDynamicPlan.input());
    linear.add(graph,
               {.input = buffers.normalized, .output = buffers.dynamic, .scratch = scratch,
                .prepared = attentionNormalized},
               weights.attentionDynamic, attentionDynamicPlan);
    ops::DraftAttention::addConvolution(
        graph,
        {buffers.normalized, buffers.dynamic, weights.attentionConvolution,
         buffers.hidden[current], buffers.convolved},
        attentionPlan, ops::DraftConvolutionStage::Prepare);
    linear.add(graph, {.input = buffers.convolved, .output = buffers.proposalQkv, .scratch = scratch},
               weights.qkvProjection, linear.plan(weights.qkvProjection, rows));
    ops::DraftAttention::addPrepare(
        graph,
        {buffers.proposalQkv, buffers.attention, weights.queryNorm,
         weights.keyNorm, buffers.ropeCos, buffers.ropeSin, buffers.queryKeys,
         buffers.queryValues},
        attentionPlan);
    ops::DraftAttention::addDecode(
        graph,
        {buffers.attention, buffers.persistentKeys[layer],
         buffers.persistentValues[layer], buffers.queryKeys,
         buffers.queryValues},
        cacheLengths, attentionPlan);
    linear.add(graph, {.input = buffers.attention, .output = buffers.projected, .scratch = scratch},
               weights.outputProjection, linear.plan(weights.outputProjection, rows));
    ops::DraftAttention::addConvolution(
        graph,
        {buffers.projected, buffers.dynamic, weights.attentionConvolution,
         buffers.hidden[current], buffers.residual},
        attentionPlan, ops::DraftConvolutionStage::Residual);
    const ops::LinearPlan mlpDynamicPlan = linear.plan(weights.mlpDynamic, rows);
    const ops::PreparedInput mlpNormalized = ops::Normalization::addRms(
        graph, buffers.residual, weights.postAttentionNorm, buffers.normalized,
        layout.hiddenSize, rows, scratch, mlpDynamicPlan.input());
    linear.add(graph,
               {.input = buffers.normalized, .output = buffers.dynamic, .scratch = scratch,
                .prepared = mlpNormalized},
               weights.mlpDynamic, mlpDynamicPlan);
    ops::DraftAttention::addConvolution(
        graph,
        {buffers.normalized, buffers.dynamic, weights.mlpConvolution,
         buffers.residual, buffers.convolved},
        attentionPlan, ops::DraftConvolutionStage::Prepare);
    linear.add(graph,
               {.input = buffers.convolved, .output = buffers.intermediate, .gateScratch = buffers.gateScratch,
                .scratch = scratch},
               weights.upProjection,
               linear.plan(weights.upProjection, rows, ops::LinearEpilogue::GateUp, &weights.gateProjection),
               &weights.gateProjection);
    linear.add(graph, {.input = buffers.intermediate, .output = buffers.projected, .scratch = scratch},
               weights.downProjection, linear.plan(weights.downProjection, rows));
    ops::DraftAttention::addConvolution(
        graph,
        {buffers.projected, buffers.dynamic, weights.mlpConvolution,
         buffers.residual, buffers.hidden[next]},
        attentionPlan, ops::DraftConvolutionStage::Residual);
  }

  // The final norm feeds the shared vocabulary head and then the selector;
  // the selector reuses whatever table the head leaves when the layouts match.
  // The head is the target's weights, so it runs on the target's plans of a
  // decode step, as its storage and scratch are sized (draftStepLanes,
  // DecodeArena::linearScratchSize): only the draft's own projections keep
  // bf16 activations.
  const ops::Linear &target = operators_.decodeLinear();
  const ops::Projection &vocabularyProjection = step.useCompactVocab ? compactHead_ : head(step.vocabulary);
  const ops::LinearPlan headPlan = target.plan(vocabularyProjection, rows);
  const ops::PreparedInput finalHidden = ops::Normalization::addRms(
      graph, buffers.hidden[weights_.layout.layers & 1], weights_.finalNorm,
      buffers.finalHidden, layout.hiddenSize, rows, scratch, headPlan.input());
  const ops::PreparedInput afterHead = target.add(
      graph, {.input = buffers.finalHidden, .output = buffers.logits, .scratch = scratch, .prepared = finalHidden},
      vocabularyProjection, headPlan);
  // The logits are left as the head writes them: the selector reads only its
  // tokens' columns of a padded head's rows (the constructor holds such a
  // head to its whole vocabulary: a view of the head holds whole tiles of its
  // rows, QUANT_TILE_ROWS, which need not end at its tokens), and the softcap
  // waits for the selector's edges (addSelection).
  linear.add(graph,
             {.input = buffers.finalHidden, .output = buffers.selectorHidden, .scratch = scratch,
              .prepared = afterHead},
             weights_.selectorProjection, linear.plan(weights_.selectorProjection, rows));
}

void DFlashDraft::addMaskRows(metal::CommandGraph &graph, metal::MetalBuffer rows, uint32_t lanes) const {
  if (!weights_.maskEmbedding) return;
  ops::Embedding::addDraftMaskRows(graph, weights_.maskEmbedding, std::move(rows), weights_.layout.hiddenSize,
                                   lanes);
}

void DFlashDraft::addContextCommit(
    metal::CommandGraph &graph, DFlashContextBuffers buffers,
    std::span<const uint32_t> startPositions, const ops::StepRows &step) const {
  const uint32_t lanes = static_cast<uint32_t>(startPositions.size());
  if (!lanes || lanes > ExecutionLimits::maximumBatchWidth || step.lanes != lanes ||
      buffers.persistentKeys.size() != weights_.layout.layers ||
      buffers.persistentValues.size() != weights_.layout.layers) {
    throw std::invalid_argument("invalid draft context batch");
  }
  ops::requireStepRows(step);
  const DFlashDraftLayout &layout = weights_.layout;
  // The context projections run over the step's rows, on the draft's plans
  // of a decode step.
  const uint32_t rows = step.rows;
  const ops::Linear &linear = operators_.draftDecodeLinear();
  const ops::LinearScratch &scratch = buffers.linearScratch;
  linear.add(graph, {.input = buffers.capturedTargetHidden, .output = buffers.projected, .scratch = scratch},
             weights_.contextProjection, linear.plan(weights_.contextProjection, rows));
  // Every layer's key and value projection reads the same normalized rows,
  // prepared for the first layer's plan.
  ops::LinearPlan kvPlan = linear.plan(contextKvProjections_[0], rows);
  ops::PreparedInput hidden = ops::Normalization::addRms(
      graph, buffers.projected, weights_.hiddenNorm, buffers.hidden, layout.hiddenSize, rows,
      scratch, kvPlan.input());
  // A lane holds at most the cap's rows and the step's: a one-lane step of
  // 9 to 15 rows takes the cap of 16.
  for (uint32_t lane = 0; lane < lanes; ++lane)
    if (buffers.windows[lane])
      ops::DraftAttention::addWindowCommit(
          graph, buffers.hidden, buffers.windows[lane],
          backend_.view(buffers.retainedRows, lane * sizeof(uint32_t), sizeof(uint32_t)),
          backend_.view(buffers.laneRows, lane * sizeof(ops::LaneRows), sizeof(ops::LaneRows)), rows,
          std::min(step.laneCap, rows), startPositions[lane], layout.hiddenSize);

  for (uint32_t layer = 0; layer < layout.layers; ++layer) {
    const ops::Projection &projection = contextKvProjections_[layer];
    if (layer) kvPlan = linear.plan(projection, rows);
    hidden = linear.add(graph,
                        {.input = buffers.hidden, .output = buffers.contextKv, .scratch = scratch,
                         .prepared = hidden},
                        projection, kvPlan);
    ops::DraftAttention::addContextCommit(
        graph, buffers.contextKv, weights_.layers[layer].keyNorm, buffers.ropeCos,
        buffers.ropeSin, buffers.persistentKeys[layer],
        buffers.persistentValues[layer], buffers.retainedRows, buffers.laneRows,
        startPositions, step, layout.attentionShape());
  }
}

// Reads a draft's images in their section order: each layer, then model.bin.
DFlashDraftWeights loadDFlashDraftWeights(metal::MetalBackend &backend,
                                          DraftCheckpointLoader &files,
                                          DFlashDraftLayout layout) {
  requireLayout(layout);
  const uint64_t allocationBaseline = backend.memoryStats().allocatedBytes;
  DFlashDraftWeights result;
  result.layout = layout;
  result.layers.reserve(layout.layers);
  const uint64_t convolutionBytes = checkedMultiply<WeightStoreError>(
      checkedMultiply<WeightStoreError>(SPLASH_DRAFT_CONVOLUTION_STAGES * SPLASH_DRAFT_CONVOLUTION_TAPS,
                                        layout.hiddenSize, "draft convolution elements"),
      kBFloat16Bytes, "draft convolution bytes");
  const uint64_t headNormBytes = checkedMultiply<WeightStoreError>(
      layout.attentionHeadDimension, kBFloat16Bytes,
      "draft head norm bytes");

  for (uint32_t layerIndex = 0; layerIndex < layout.layers; ++layerIndex) {
    WeightFile file = files.layer(layerIndex);
    DFlashDraftLayerWeights layer;
    layer.inputNorm = readNorm(file, layout.hiddenSize, false, "input-norm");
    layer.attentionConvolution =
        file.section(convolutionBytes, "attention-convolution");
    layer.attentionDynamic = readBlockProjection(
        file, layout.dynamicSize, layout.hiddenSize,
        "attention-dynamic");
    layer.qkvProjection = readBlockProjection(
        file, layout.qkvSize, layout.hiddenSize, "qkv");
    layer.queryNorm = file.section(headNormBytes, "query-norm");
    layer.keyNorm = file.section(headNormBytes, "key-norm");
    layer.outputProjection = readBlockProjection(
        file, layout.hiddenSize, layout.attentionSize,
        "attention-output");
    layer.postAttentionNorm =
        readNorm(file, layout.hiddenSize, false, "post-attention-norm");
    layer.mlpConvolution = file.section(convolutionBytes, "mlp-convolution");
    layer.mlpDynamic = readBlockProjection(
        file, layout.dynamicSize, layout.hiddenSize, "mlp-dynamic");
    layer.gateProjection = readBlockProjection(
        file, layout.intermediateSize, layout.hiddenSize, "mlp-gate");
    layer.upProjection = readBlockProjection(
        file, layout.intermediateSize, layout.hiddenSize, "mlp-up");
    layer.downProjection = readBlockProjection(
        file, layout.hiddenSize, layout.intermediateSize, "mlp-down");
    file.finish();
    result.files.push_back(file.record());
    result.layers.push_back(std::move(layer));
  }

  {
    WeightFile file = files.model();
    result.contextProjection = readBlockProjection(
        file, layout.hiddenSize, layout.targetHiddenSize(),
        "context-projection");
    result.hiddenNorm = readNorm(file, layout.hiddenSize, false, "hidden-norm");
    result.finalNorm = readNorm(file, layout.hiddenSize, false, "final-norm");
    result.selectorProjection = readBlockProjection(
        file, layout.selectorRank, layout.hiddenSize, "selector");
    const uint64_t codebookBytes = checkedMultiply<WeightStoreError>(
        checkedMultiply<WeightStoreError>(layout.vocabularySize,
                                          layout.selectorRank,
                                          "draft codebook elements"),
        kBFloat16Bytes, "draft codebook bytes");
    result.predecessorCodebook =
        file.section(codebookBytes, "predecessor-codebook");
    result.successorCodebook =
        file.section(codebookBytes, "successor-codebook");
    if (files.hasMaskEmbedding())
      result.maskEmbedding = file.section(uint64_t{layout.hiddenSize} * kBFloat16Bytes, "mask-embedding");
    file.finish();
    result.files.push_back(file.record());
  }

  result.actualAllocatedBytes = metal::allocationDelta(
      allocationBaseline, backend.memoryStats().allocatedBytes);
  return result;
}

} // namespace splash::model
