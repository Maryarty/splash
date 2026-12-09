#pragma once

// The online estimates a decode cycle's rows take: each lane's chances that
// the target accepts its tree's rows, which a cycle's choice of its step's
// rows weighs (StepCosts) and its GPU's layout of the step's best rows reads
// (ops::DraftSelector::addVerifyRows).
// A draft row's own chance, that the target selects its token where it
// accepted the row's parent, is logit(p) = slope * logit(q) +
// intercepts[position] for its draft probability q at its proposal position,
// at most its cap, what its parent's host chain child and earlier draws left
// of 1, and a row's chance its own times its parent's (DraftTreeParams):
// greedy lanes fit theirs to the last kLabels labels of their trees' rows,
// sampled lanes, whose drawn children their verify rows' rejection sampling
// accepts, apart.
#include "metal/abi/ExecutionGeometry.h"
#include "ops/LaneRows.hpp"

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace splash::model {

class VerifyBudget final {
public:
  static constexpr uint32_t kPositions = SPLASH_DRAFT_PROPOSAL_TOKENS;
  // A lane's most rows, a verify block's (ops::verifyLaneCap).
  static constexpr uint32_t kBlockRows = SPLASH_TARGET_VERIFY_ROWS;
  static constexpr uint32_t kLanes = SPLASH_MAXIMUM_BATCH_WIDTH;
  static constexpr uint32_t kRefitCycles = 64;
  static constexpr std::array<uint32_t, 5> kWarmupRefitCycles{2, 4, 8, 16, 32};
  [[nodiscard]] static constexpr bool shouldRefit(uint64_t cycle) noexcept {
    if (cycle % kRefitCycles == 0)
      return true;
    for (const uint32_t warmup : kWarmupRefitCycles)
      if (cycle == warmup)
        return true;
    return false;
  }
  static constexpr uint32_t kLabels = 4096;
  // The prior's precision on the slope and on each intercept: moderate enough
  // to prevent overfitting on a handful of labels while converging rapidly on
  // Apple7 / Qwen4 (especially at deep positions 3..6 with sparser labels).
  static constexpr double kSlopePrecision = 16.0;
  static constexpr double kInterceptPrecision = 1.5;
  [[nodiscard]] static constexpr double priorPrecision(uint32_t parameter) noexcept {
    return parameter ? kInterceptPrecision : kSlopePrecision;
  }

  struct Acceptance final {
    float slope = 0.0F;
    std::array<float, kPositions> intercepts{};
    bool operator==(const Acceptance &) const = default;
  };
  // Calibrated optimistic prior for causal DFlash2 drafts (Qwen4-35B-A3B on
  // Apple7, where verifying 8-16 rows is cheap relative to under-drafting):
  // avoids the censoring trap of pessimistic Qwen3.6 intercepts (-0.75..-0.85)
  // so deep positions are verified and observed immediately, then converges
  // quickly via online Newton refits (cycles 2, 4, 8, 16, 32, 64...).
  static constexpr Acceptance kPrior{0.85F, {0.15F, 0.0F, -0.15F, -0.20F, -0.25F, -0.25F, -0.20F}};

  // A label: a draft row at proposal position `position` (its depth less
  // one), whose draft probability had logit `feature`, under a parent its
  // lane's walk accepted: whether the target selected the row's token there.
  // The model's chance of it is at most its `cap`, as its tree's was; where
  // the cap bounds it, the label tells the fit nothing.
  struct Label final {
    uint32_t position = 0;
    float feature = 0.0F;
    bool accepted = false;
    float cap = 1.0F;
    bool operator==(const Label &) const = default;
  };

  // A lane of a completed cycle: whether it samples, and its tree's labels
  // (treeLabels).
  struct Lane final {
    bool samples = false;
    std::vector<Label> labels;
  };

  // The labels of a lane's tree, its selector's rows in the order it took
  // them (ops::DraftSelectorBuffers: each row's token, its tree row, its
  // scores, pairs of its draft probability and its estimate, and its cap),
  // after a walk whose `selections`, the target's, are those of its path's
  // rows in order from its anchor's: each row whose parent is one of those
  // rows, labeled with whether the parent's selection is its token, a row
  // past the lane's verify rows too, but none whose draft probability or cap
  // is not one (a host chain's row no draft step joined, a forced chain's
  // row, or a draft row that is not finite).
  [[nodiscard]] static std::vector<Label> treeLabels(std::span<const uint32_t> tokens,
                                                     std::span<const ops::TreeRow> rows,
                                                     std::span<const float> scores, std::span<const float> caps,
                                                     std::span<const uint32_t> selections);

  // The acceptance model of the lanes that sample, or of the greedy ones.
  [[nodiscard]] const Acceptance &acceptance(bool samples) const noexcept { return acceptance_[samples]; }
  // A completed cycle's lanes, whose labels it keeps.
  void observe(std::span<const Lane> lanes);

  // The labels kept of the lanes that sample, or of the greedy ones, oldest
  // first.
  [[nodiscard]] std::vector<Label> labels(bool samples) const;
  // The maximum a posteriori model of `labels` under the prior, by damped
  // Newton steps from `start`.
  [[nodiscard]] static Acceptance fit(std::span<const Label> labels, const Acceptance &start);
  // A lane's chances for a cycle's choice of rows (StepCosts): the estimates
  // that the target accepts each row its tree would add past its anchor,
  // best first, no more of them than its tree's `depth` (its output left
  // past its anchor) nor than a verify block's rows past it. They are the
  // `tree`'s, the draft's rows of the latest tree in which its draft made a
  // child of its anchor (ops::DraftSelectorBuffers::treeScores, a row's
  // drawn children's summing to at most its own), less its lookup chain's
  // path (a lane before its first cycle takes every row's 1 of a draft's
  // block), merged with the `chain`'s: this cycle's host chain's, a lookup
  // chain's each the product of its tokens' rates to its depth
  // (LookupAcceptance, whose agreement with the draft the host does not
  // know), a chain the grammar or the thinking end forces every token's 1;
  // without one, the last chain's path's rows that draft steps joined.
  [[nodiscard]] static std::vector<float> laneChances(std::span<const float> tree, std::span<const float> chain,
                                                      uint32_t depth);

private:
  // The greedy lanes', then the sampled ones'.
  std::array<Acceptance, 2> acceptance_{kPrior, kPrior};
  std::array<std::vector<Label>, 2> labels_;
  std::array<size_t, 2> next_{};
  uint64_t cycles_ = 0;
};

} // namespace splash::model
