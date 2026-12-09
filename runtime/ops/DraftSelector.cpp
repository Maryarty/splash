#include "ops/DraftSelector.hpp"

#include "metal/abi/Sampling.h"
#include "ops/BufferExtent.hpp"
#include "ops/KernelCalibration.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace splash::ops {
namespace {

constexpr uint32_t kMostShards = SPLASH_DRAFT_SAMPLING_MOST_SHARDS;
constexpr uint32_t kPositions = SPLASH_DRAFT_PROPOSAL_TOKENS;
// Each position's group scores its 16 x 16 edge table eight edges per
// simdgroup task; eight simdgroups balance the seven-group B1 dispatch
// against the 28 groups of B4 (wider groups speed up B1 and slow down B4).
constexpr uint32_t kEdgeThreads = 256;

// Optional tree branching cap via SPLASH_DRAFT_TREE:
//   unset/empty -> 0 (preserve caller's children, default SPLASH_TREE_CHILDREN=4)
//   "0"|"chain" -> 1 (linear chain, no branching)
//   "1"         -> 2 (2-branch speculative tree: top-2 candidates per node)
//   "2".."4"    -> explicit branch cap clamped to [1, SPLASH_TREE_CHILDREN]
uint32_t draftTreeChildrenCap() {
  static const uint32_t cap = []() -> uint32_t {
    const char *env = std::getenv("SPLASH_DRAFT_TREE");
    if (!env || env[0] == '\0')
      return 0;
    uint32_t value = 0;
    if (std::strcmp(env, "chain") == 0 || std::strcmp(env, "0") == 0) {
      value = 1;
    } else if (std::strcmp(env, "1") == 0) {
      value = 2;
    } else {
      char *end = nullptr;
      const long parsed = std::strtol(env, &end, 10);
      if (end != env && *end == '\0' && parsed >= 1)
        value = std::clamp<uint32_t>(static_cast<uint32_t>(parsed), 1u, SPLASH_TREE_CHILDREN);
    }
    if (value)
      std::fprintf(stderr, "SPLASH_DRAFT_TREE: capping draft tree branching to %u children/node\n", value);
    return value;
  }();
  return cap;
}

// Optional max draft depth cap via SPLASH_DRAFT_MAX_DEPTH (1..15).
uint32_t draftMaxDepthCap() {
  static const uint32_t cap = []() -> uint32_t {
    const char *env = std::getenv("SPLASH_DRAFT_MAX_DEPTH");
    if (!env || env[0] == '\0')
      return 0;
    char *end = nullptr;
    const long parsed = std::strtol(env, &end, 10);
    if (end == env || *end != '\0' || parsed < 1)
      return 0;
    const uint32_t value = std::clamp<uint32_t>(static_cast<uint32_t>(parsed), 1u, SPLASH_TARGET_VERIFY_ROWS - 1u);
    std::fprintf(stderr, "SPLASH_DRAFT_MAX_DEPTH: capping draft tree depth to %u\n", value);
    return value;
  }();
  return cap;
}

// Optional confidence floor via SPLASH_DRAFT_FLOOR (in (0, 1)): prunes verify
// rows whose cumulative acceptance estimate falls below the floor on-device.
float draftVerifyFloor() {
  static const float envFloor = []() -> float {
    const char *env = std::getenv("SPLASH_DRAFT_FLOOR");
    if (!env || env[0] == '\0')
      return 0.0F;
    char *end = nullptr;
    const float parsed = std::strtof(env, &end);
    if (end == env || *end != '\0' || !std::isfinite(parsed) || !(parsed > 0.0F) || !(parsed < 1.0F))
      return 0.0F;
    std::fprintf(stderr, "SPLASH_DRAFT_FLOOR: setting minimum verify confidence floor to %.3f\n", parsed);
    return parsed;
  }();
  return envFloor;
}

} // namespace

DraftSelector::DraftSelector(uint32_t vocabulary, StopTokens stopTokens)
    : vocabulary_(vocabulary), stopTokens_(stopTokens) {
  if (!vocabulary)
    throw std::invalid_argument("invalid draft selector vocabulary");
}

DraftSelectorWorkspace DraftSelector::workspace(uint32_t positions) {
  if (!positions)
    throw std::invalid_argument("invalid draft selector workspace position count");
  const uint64_t candidates = uint64_t{positions} * SPLASH_DRAFT_CANDIDATES;
  // Room for the most shards' partial values, then each position's 16 x 16
  // edge table.
  return {candidates * kMostShards * sizeof(uint32_t),
          candidates * (kMostShards + SPLASH_DRAFT_CANDIDATES) * sizeof(float),
          candidates * sizeof(uint32_t), candidates * sizeof(float)};
}

uint32_t DraftSelector::shards(uint32_t lanes, uint32_t cores, uint32_t threadgroupsPerFourCores) {
  if (!lanes || lanes > SPLASH_MAXIMUM_BATCH_WIDTH)
    throw std::invalid_argument("invalid draft selector batch");
  if (!cores)
    throw std::invalid_argument("a draft selector's shards are of a GPU's cores");
  if (threadgroupsPerFourCores == kNever)
    return kMostShards;
  // The rows' share x = resident / rows; the power of two p nearest it in
  // ratio, p / sqrt(2) <= x < p sqrt(2), doubles while x^2 >= 2 p^2.
  const uint64_t resident = uint64_t{threadgroupsPerFourCores} * cores;
  const uint64_t rows = uint64_t{4} * kPositions * lanes;
  uint32_t shards = 2;
  while (shards < kMostShards && resident * resident >= 2 * uint64_t{shards} * shards * rows * rows)
    shards *= 2;
  return shards;
}

void DraftSelector::add(metal::CommandGraph &graph, const DraftSelectorBuffers &buffers,
                        const DraftCodebooks &codebooks, DraftVocabulary vocabulary, uint32_t stride,
                        std::span<const DraftTreeLane> lanes, uint32_t shards, float softcap,
                        metal::MetalBuffer vocabIds, uint32_t vocabColumns) const {
  if (lanes.empty() || lanes.size() > SPLASH_MAXIMUM_BATCH_WIDTH)
    throw std::invalid_argument("invalid draft selector batch");
  if (shards < 2 || shards > kMostShards || (shards & (shards - 1)))
    throw std::invalid_argument("a draft selector's rows take a power of two of shards, 2 to its most");
  if (!(softcap >= 0.0F && std::isfinite(softcap)))
    throw std::invalid_argument("invalid draft selector softcap");
  const bool useVocabTable = static_cast<bool>(vocabIds);
  uint32_t columns = 0;
  if (useVocabTable) {
    if (!vocabColumns || vocabColumns > vocabulary_)
      throw std::invalid_argument("invalid draft vocabulary table columns");
    columns = vocabColumns;
    requireBytes(vocabIds, uint64_t{columns} * sizeof(uint32_t), "draft vocabulary ids");
  } else {
    if (vocabulary.leading > vocabulary.trailing || vocabulary.trailing > vocabulary_ || !vocabulary.columns(vocabulary_))
      throw std::invalid_argument("a draft's tokens lie in its vocabulary");
    columns = vocabulary.columns(vocabulary_);
  }
  const uint32_t count = static_cast<uint32_t>(lanes.size());
  if (stride < columns)
    throw std::invalid_argument("a draft's logits rows hold its tokens' columns");
  SelectorBatchParams params{};
  params.lanes = count;
  params.vocabulary = vocabulary_;
  params.columns = columns;
  params.stride = stride;
  params.leading = useVocabTable ? 0u : vocabulary.leading;
  params.trailing = useVocabTable ? 0u : vocabulary.trailing;
  params.shards = shards;
  params.use_vocab_table = useVocabTable ? 1u : 0u;
  DraftTreeParams tree{};
  tree.lanes = count;
  tree.softcap = softcap;
  std::ranges::copy(stopTokens_.ids, tree.stop_tokens);
  const uint32_t childrenCap = draftTreeChildrenCap();
  const uint32_t maxDepthCap = draftMaxDepthCap();
  for (uint32_t lane = 0; lane < count; ++lane) {
    const DraftTreeLane &l = lanes[lane];
    // A tree's rows hold its anchor and every row's path below it, a verify
    // block's rows.
    if (l.depth >= SPLASH_TARGET_VERIFY_ROWS || l.chain > SPLASH_TREE_CHAIN_TOKENS ||
        l.children > SPLASH_TREE_CHILDREN)
      throw std::invalid_argument("invalid draft tree lane");
    if (!std::isfinite(l.calibration.slope) ||
        !std::ranges::all_of(l.calibration.intercepts, [](float value) { return std::isfinite(value); }))
      throw std::invalid_argument("invalid draft tree calibration");
    if (!(l.temperature >= 0.0F && std::isfinite(l.temperature)))
      throw std::invalid_argument("invalid draft tree temperature");
    params.anchor[lane] = tree.anchor[lane] = l.anchor;
    tree.depth[lane] = (l.children > 0 && maxDepthCap > 0) ? std::min(l.depth, maxDepthCap) : l.depth;
    tree.chain[lane] = std::min(l.chain, tree.depth[lane]);
    tree.children[lane] = (l.children > 0 && childrenCap > 0) ? std::min(l.children, childrenCap) : l.children;
    tree.slope[lane] = l.calibration.slope;
    std::ranges::copy(l.calibration.intercepts, tree.intercept[lane]);
    tree.temperature[lane] = l.temperature;
    tree.noise[lane][0] = static_cast<uint32_t>(l.noise);
    tree.noise[lane][1] = static_cast<uint32_t>(l.noise >> 32);
  }
  // A lane's proposal positions take rows 1-7 of its eight query rows of the
  // logits and the selector hidden rows; its tree takes a verify block's rows.
  const DraftSelectorWorkspace workspace = DraftSelector::workspace(count * kPositions);
  const uint64_t queryRows = uint64_t{count} * SPLASH_DRAFT_QUERY_ROWS;
  const uint64_t codebook = uint64_t{vocabulary_} * SPLASH_DRAFT_SELECTOR_RANK * 2;
  const uint64_t treeRows = uint64_t{count} * SPLASH_TARGET_VERIFY_ROWS;
  requireBytes(buffers.logits, queryRows * stride * sizeof(float), "draft logits");
  requireBytes(buffers.partialIds, workspace.partialIdsBytes, "draft selector partial id");
  requireBytes(buffers.partialValues, workspace.partialValuesBytes, "draft selector partial value");
  requireBytes(buffers.candidates, workspace.candidatesBytes, "draft candidate");
  requireBytes(buffers.unary, workspace.unaryBytes, "draft candidate score");
  requireBytes(buffers.selectorHidden, queryRows * SPLASH_DRAFT_SELECTOR_RANK * 2, "draft selector hidden");
  requireBytes(codebooks.predecessor, codebook, "draft predecessor codebook");
  requireBytes(codebooks.successor, codebook, "draft successor codebook");
  requireBytes(buffers.chainTokens, uint64_t{count} * SPLASH_TREE_CHAIN_TOKENS * sizeof(uint32_t),
               "draft tree chain token");
  requireBytes(buffers.chainRates,
               uint64_t{count} * SPLASH_TREE_CHAIN_TOKENS * SPLASH_TREE_AGREEMENTS * sizeof(float),
               "draft tree chain rate");
  requireBytes(buffers.treeTokens, treeRows * sizeof(uint32_t), "draft tree token");
  requireBytes(buffers.trees, treeRows * sizeof(TreeRow), "draft tree row");
  requireBytes(buffers.treeScores, treeRows * 2 * sizeof(float), "draft tree score");
  requireBytes(buffers.treeSizes, uint64_t{count} * sizeof(uint32_t), "draft tree size");
  requireBytes(buffers.treeDraws, treeRows * SPLASH_TREE_CHILDREN, "draft tree draw");
  requireBytes(buffers.treeNext, treeRows * SPLASH_DRAFT_CANDIDATES * sizeof(float), "draft tree next");
  requireBytes(buffers.treeCaps, treeRows * sizeof(float), "draft tree cap");
  graph.add("draft_select_top16_sharded",
            {buffers.logits, buffers.partialIds, buffers.partialValues,
             useVocabTable ? std::move(vocabIds) : buffers.partialIds},
            params, {uint64_t{count} * kPositions * shards, 1, 1});
  graph.add("draft_select_edges",
            {buffers.partialIds, buffers.partialValues, buffers.candidates,
             buffers.unary, buffers.selectorHidden, codebooks.predecessor,
             codebooks.successor},
            params, {uint64_t{count} * kPositions, 1, 1},
            {kEdgeThreads, 1, 1});
  // A group's threads take the lattice's rows, one a position and
  // predecessor, before its first thread grows the tree.
  graph.add("draft_select_tree",
            {buffers.candidates, buffers.unary, buffers.partialValues, buffers.chainTokens, buffers.chainRates,
             buffers.treeTokens, buffers.trees, buffers.treeScores, buffers.treeSizes, buffers.treeDraws,
             buffers.treeNext, buffers.treeCaps},
            tree, {count, 1, 1}, {kPositions * SPLASH_DRAFT_CANDIDATES, 1, 1});
}

void DraftSelector::addVerifyRows(metal::CommandGraph &graph, const DraftSelectorBuffers &buffers,
                                  const StepRows &step, float floor) {
  requireStepRows(step);
  if (!(floor >= 0.0F && std::isfinite(floor)))
    throw std::invalid_argument("invalid verify rows floor");
  const float effectiveFloor = std::max(floor, draftVerifyFloor());
  const VerifyRowsParams params{.lanes = step.lanes, .rows = step.rows, .lane_cap = step.laneCap, .floor = effectiveFloor};
  // It reads each lane's tree and writes the step's rows.
  const uint64_t treeRows = uint64_t{step.lanes} * SPLASH_TARGET_VERIFY_ROWS;
  requireBytes(buffers.treeTokens, treeRows * sizeof(uint32_t), "draft tree token");
  requireBytes(buffers.trees, treeRows * sizeof(TreeRow), "draft tree row");
  requireBytes(buffers.treeScores, treeRows * 2 * sizeof(float), "draft tree score");
  requireBytes(buffers.treeSizes, uint64_t{step.lanes} * sizeof(uint32_t), "draft tree size");
  requireBytes(buffers.inputTokens, uint64_t{step.rows} * sizeof(uint32_t), "verify input token");
  requireBytes(buffers.treeRows, uint64_t{step.rows} * sizeof(TreeRow), "verify tree row");
  requireBytes(buffers.laneRows, uint64_t{step.lanes} * sizeof(LaneRows), "verify lane rows");
  requireBytes(buffers.verifySources, uint64_t{step.rows} * sizeof(uint32_t), "verify source");
  graph.add("draft_verify_rows",
            {buffers.treeTokens, buffers.trees, buffers.treeScores, buffers.treeSizes, buffers.inputTokens,
             buffers.treeRows, buffers.laneRows, buffers.verifySources},
            params, {1, 1, 1}, {SPLASH_VERIFY_ROWS_THREADS, 1, 1});
}

} // namespace splash::ops
