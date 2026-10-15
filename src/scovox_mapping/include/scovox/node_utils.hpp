#pragma once
/// @file node_utils.hpp
/// @brief Shared utilities for scovox_node and dscovox_node.

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>
#include <cmath>

#include <bonxai/bonxai.hpp>

#include "scovox/beta_voxel.hpp"
#include "scovox/dir_voxel.hpp"
#include "scovox/voxel.hpp"
#include "scovox/uncertainty.hpp"

namespace scovox {

// Window-restricted variant of Bonxai::VoxelGrid::forEachCell (audit items
// 4/5) — shared by scovox_node's planning-map walk and dscovox_node's
// region/occupancy-service walks. Bonxai root-map keys are block-base voxel
// coords with the low (inner_bits + leaf_bits) bits zero (getRootKey), so a
// whole root block — 2^(inner_bits+leaf_bits) voxels per axis — can be
// rejected with six integer compares before its masks are touched; surviving
// blocks descend with the same bit arithmetic as forEachCell. `box_min`/
// `box_max` are INCLUSIVE voxel-coord bounds and must be conservative
// (over-cover the region of interest): the visitor's own predicates stay the
// sole authority on cell membership, so the output is identical to a full
// walk — only the iteration domain shrinks. Unlike forEachCell this has no
// EmptyVoxel special case (Grid::cell static_asserts on it) — extend before
// reusing on such a grid.
template <typename DataT, typename VisitorFn>
void forEachCellInBox(
    const Bonxai::VoxelGrid<DataT>& grid, const Bonxai::CoordT& box_min,
    const Bonxai::CoordT& box_max, VisitorFn&& fn) {
  const int32_t leaf_bits = int32_t(grid.leafBits());
  const int32_t inner_bits = int32_t(grid.innetBits());  // [sic] Bonxai API
  const int32_t mask_leaf = (1 << leaf_bits) - 1;
  const int32_t mask_inner = (1 << inner_bits) - 1;
  const int32_t root_span = 1 << (inner_bits + leaf_bits);
  const int32_t leaf_span = 1 << leaf_bits;
  for (const auto& [root_key, inner_grid] : grid.rootMap()) {
    if (root_key.x + root_span <= box_min.x || root_key.x > box_max.x ||
        root_key.y + root_span <= box_min.y || root_key.y > box_max.y ||
        root_key.z + root_span <= box_min.z || root_key.z > box_max.z) {
      continue;
    }
    for (auto inner_it = inner_grid.mask().beginOn(); inner_it; ++inner_it) {
      const int32_t inner_index = *inner_it;
      const int32_t xB = root_key.x | ((inner_index & mask_inner) << leaf_bits);
      const int32_t yB =
          root_key.y | (((inner_index >> inner_bits) & mask_inner) << leaf_bits);
      const int32_t zB =
          root_key.z |
          (((inner_index >> (inner_bits * 2)) & mask_inner) << leaf_bits);
      if (xB + leaf_span <= box_min.x || xB > box_max.x ||
          yB + leaf_span <= box_min.y || yB > box_max.y ||
          zB + leaf_span <= box_min.z || zB > box_max.z) {
        continue;
      }
      const auto& leaf_grid = inner_grid.cell(inner_index);
      for (auto leaf_it = leaf_grid->mask().beginOn(); leaf_it; ++leaf_it) {
        const int32_t leaf_index = *leaf_it;
        const Bonxai::CoordT c = {
            xB | (leaf_index & mask_leaf),
            yB | ((leaf_index >> leaf_bits) & mask_leaf),
            zB | ((leaf_index >> (leaf_bits * 2)) & mask_leaf)};
        if (c.x < box_min.x || c.x > box_max.x || c.y < box_min.y ||
            c.y > box_max.y || c.z < box_min.z || c.z > box_max.z) {
          continue;
        }
        fn(leaf_grid->cell(leaf_index), c);
      }
    }
  }
}

// The wire publish's per-grid traversal. A publish tick is either a SNAPSHOT
// (a subscriber just arrived and needs the whole map) or a DELTA (emit only
// what the integrator touched since the last tick), and every grid the frame
// carries — TSDF, fine TSDF, Beta, Dir — makes that choice the same way. Both
// arms leave the touched set empty, which is what lets the caller treat the
// two tick kinds as interchangeable; forgetting the `clear()` on the snapshot
// arm would re-emit the touched coords on the very next delta tick.
//
// `drain` must return the touched container BY REFERENCE: this is a hot path
// and the touched set is a whole frame's worth of coords, so a lambda written
// without an explicit `-> const std::vector<CoordT>&` would let `auto` strip
// the reference and deep-copy the lot every tick — correct, silent, and slow.
// The static_assert below makes that a build error instead of a comment.
//
// A voxel that was touched and has since been erased yields no accessor hit
// and is skipped, exactly as a per-grid inline loop did.
//
// The accessor is created here rather than passed in. It is used on one arm
// only, it has no state worth sharing across calls, and taking it as a
// parameter meant handing the helper a grid and an accessor as two unrelated
// positional arguments — the live grid and its change-gate grid have the same
// type, so passing the gate's accessor by mistake would compile and quietly
// emit last-emitted state in place of live state.
template <typename Grid, typename DrainFn, typename ClearFn, typename EmitFn>
void emitSnapshotOrTouched(bool snapshot, Grid& grid, DrainFn&& drain,
                           ClearFn&& clear, EmitFn&& emit) {
  static_assert(std::is_reference_v<std::invoke_result_t<DrainFn&>>,
                "drain must return the touched container by reference; returning "
                "by value copies a frame's worth of coords on every publish tick");
  if (snapshot) {
    // std::ref: Bonxai's forEachCell takes its visitor BY VALUE, so an emit
    // functor carrying by-value state would have its mutations dropped on
    // snapshot ticks and kept on delta ticks. Passing a reference wrapper makes
    // the two arms agree on which object they are calling.
    grid.forEachCell(std::ref(emit));
    clear();  // the snapshot emitted everything, so nothing is still pending
  } else {
    auto acc = grid.createAccessor();
    for (const auto& c : drain())
      if (auto* v = acc.value(c, false)) emit(*v, c);
  }
}

// The wire publish's change gate, shared by the Beta and Dir sections. The gate
// grid holds each voxel's last EMITTED state; a delta tick drops a voxel whose
// live state has not moved since. Returns true when the caller should emit.
//
// Three properties this centralises, each of which was a separate hazard while
// the Beta and Dir copies were maintained side by side:
//
//   1. Snapshot ticks bypass the comparison but still refresh the gate — a
//      fresh subscriber needs full state, and the gate must not go stale.
//   2. The refresh MUST be `setValue`, not `*value(c, true) = v`. The miss
//      lookup just above caches prev_leaf_ptr_ = nullptr for this inner key,
//      and `value(c, true)` skips the leaf refresh on a same-key hit, so it
//      returns nullptr even with create_if_missing. setValue re-fetches on a
//      null cached leaf.
//   3. The stamp twin moves in lockstep with the gate (allocated only when the
//      heartbeat is armed), for the same setValue reason.
//
// No gate grid configured means gating is off: emit unconditionally.
template <typename GateAcc, typename StampAcc, typename VoxelT,
          typename ChangedFn>
bool gateAndRefresh(std::optional<GateAcc>& gate, std::optional<StampAcc>& stamps,
                    const Bonxai::CoordT& c, const VoxelT& v, bool snapshot,
                    double t_now, ChangedFn&& changed_since_emit) {
  if (!gate) return true;
  if (!snapshot) {
    if (auto* g = gate->value(c, false); g && !changed_since_emit(*g, v))
      return false;
  }
  gate->setValue(c, v);
  if (stamps) stamps->setValue(c, t_now);
  return true;
}

// The change gate of the exact wire (share_exact): the significance and
// state-flip tests evaluated on the integers the revision-9 payload carries,
// so the decision to emit depends only on what the receiver can tell apart.
// A Beta voxel is its two parameters in lattice steps, prior included; a Dir
// voxel is its deposits above alpha_0 per slot and above the OTHER prior.
// Ratios are compared cross-multiplied over kRatioDen, and evidence growth is
// the evidence above the prior against what was last sent. Thresholds are
// fixed at construction.
// The settings under which a Dirichlet slot stops being alpha_0 plus a whole
// number of looks. The revision-9 payload carries Dir counts in whole looks,
// so any one of these would send every Dir-bearing frame as f32 while the
// integer gate rounded away the fractions the f32 payload carries. The Beta
// channel is not checked: its weights are snapped to the storage lattice.
struct ExactWireKnobs {
  bool   count_rule = true;
  bool   binarize = false;              // state_flip_binary payload
  double kappa0 = 1.0;
  bool   fusion = false;                // the two per-source profiles below apply
  double lidar_kappa0 = 1.0, rgbd_kappa0 = 1.0, rgbd_kernel_radius = 0.0;
  int    inc_mode = 1;                  // 0 soft, 1 hard, 2 thresh
  bool   hit_flat_share = true;
  double class_cap = 0.0;               // resolved class_evidence_saturation
  double range_decay_length = -1.0;
  double semantic_spread_radius = 0.0;
};

inline std::vector<std::string> exactWireBlockers(const ExactWireKnobs& k) {
  std::vector<std::string> out;
  auto whole = [](double x) { return x >= 0.0 && std::fabs(x - std::nearbyint(x)) < 1e-6; };
  if (k.binarize) out.emplace_back("share_gate_mode state_flip_binary (the payload is not a count)");
  if (!k.count_rule) out.emplace_back("deposit_rule soft");
  if (!whole(k.kappa0)) out.emplace_back("kappa0 not a whole number");
  if (k.fusion && !whole(k.lidar_kappa0)) out.emplace_back("lidar_kappa0 not a whole number");
  if (k.fusion && !whole(k.rgbd_kappa0)) out.emplace_back("rgbd_kappa0 not a whole number");
  if (k.fusion && k.rgbd_kernel_radius > 0.0) out.emplace_back("rgbd_kernel_radius > 0 (weighted spread)");
  if (k.inc_mode != 1) out.emplace_back("inc_mode not hard");
  if (!k.hit_flat_share) out.emplace_back("hit_flat_share false");
  if (k.class_cap > 0.0) out.emplace_back("a class-channel cap (class_evidence_saturation)");
  if (k.range_decay_length > 0.0) out.emplace_back("range_decay_length > 0");
  if (k.semantic_spread_radius > 0.0) out.emplace_back("semantic_spread_radius > 0 (weighted spread)");
  return out;
}

struct ExactGate {
  static constexpr long long kRatioDen = 1000000;

  long long tau_q = 0, rel_beta_q = 0, rel_dir_q = 0, flip_q = kRatioDen / 2;
  bool  state_flip = false;
  float alpha_0 = 0.f, dir_other_prior = 0.f;

  static long long ratio(double r) {
    return std::llround(r * static_cast<double>(kRatioDen));
  }
  ExactGate() = default;
  ExactGate(double tau, double rel_beta, double rel_dir, double flip_p_occ,
            bool flip, float a0, float other_prior)
      : tau_q(ratio(tau)), rel_beta_q(ratio(rel_beta)), rel_dir_q(ratio(rel_dir)),
        flip_q(ratio(flip_p_occ)), state_flip(flip), alpha_0(a0),
        dir_other_prior(other_prior) {}

  struct BetaInts { long long occ, free; };
  static BetaInts betaInts(const BetaVoxel& v) {
    const double k = 1.0 / static_cast<double>(kBetaLatticeStep);
    return {std::llround(static_cast<double>(v.a_occ) * k),
            std::llround(static_cast<double>(v.a_free) * k)};
  }
  static long long betaPriorUnits() {
    return std::llround(static_cast<double>(kBetaOccPrior + kBetaFreePrior) /
                        static_cast<double>(kBetaLatticeStep));
  }
  // p_occ >= flip_p_occ, on the integers.
  bool betaOcc(const BetaInts& b) const {
    return b.occ * kRatioDen >= flip_q * (b.occ + b.free);
  }
  bool beta(const BetaVoxel& last, const BetaVoxel& now) const {
    const BetaInts a = betaInts(last), b = betaInts(now);
    if (state_flip) return betaOcc(a) != betaOcc(b);
    const long long sa = a.occ + a.free, sb = b.occ + b.free;
    // |occ_b/s_b - occ_a/s_a| > tau
    const long long num = b.occ * sa - a.occ * sb;
    if ((num < 0 ? -num : num) * kRatioDen > tau_q * sa * sb) return true;
    const long long ea = sa - betaPriorUnits(), eb = sb - betaPriorUnits();
    return (eb - ea) * kRatioDen > rel_beta_q * ea;
  }

  struct DirInts { long long n[K_TOP]; long long other, total; };
  DirInts dirInts(const DirVoxel& v) const {
    DirInts d;
    d.other = std::llround(static_cast<double>(v.other()) -
                           static_cast<double>(dir_other_prior));
    d.total = d.other;
    for (int i = 0; i < K_TOP; ++i) {
      d.n[i] = std::llround(static_cast<double>(v.cnt[i]) - static_cast<double>(alpha_0));
      d.total += d.n[i];
    }
    return d;
  }
  // dominantClass on the integers: the slot with the most deposits, the
  // first of equals, vetoed by OTHER when it holds more.
  static uint16_t dominant(const DirVoxel& v, const DirInts& d) {
    uint16_t cls = kEmptySlot;
    long long best = 0;
    for (int i = 0; i < K_TOP; ++i) {
      if (v.cls[i] == kEmptySlot) continue;
      if (d.n[i] > best) { best = d.n[i]; cls = v.cls[i]; }
    }
    return d.other > best ? kEmptySlot : cls;
  }
  bool dir(const DirVoxel& last, const DirVoxel& now) const {
    const DirInts a = dirInts(last), b = dirInts(now);
    if (state_flip) return dominant(last, a) != dominant(now, b);
    for (int i = 0; i < K_TOP; ++i)
      if (now.cls[i] != last.cls[i]) return true;
    return (b.total - a.total) * kRatioDen > rel_dir_q * a.total;
  }
};

// Heartbeat re-emit sweep for the change-gate wire path (audit item 7 split
// the last-emit timestamp out of the gate grids so it is allocated only when
// share_heartbeat_sec > 0). `stamps` is written one-for-one with `gate` at
// every wire emit, so its active set and iteration order ARE the ever-emitted
// set in the order the pre-split single-grid walk used to yield. For each
// voxel whose stamp is at least `period` old: fetch the live voxel via
// `live`; if absent, leave the stamp untouched (retried next tick, as
// before); if `accept(live)` rejects (the Dir binarize veto), leave the stamp
// too — the voxel is re-checked every tick until it becomes emittable;
// otherwise refresh the gate copy, stamp t_now, and hand the voxel to `emit`.
// The stamp stays a double: node-clock epoch seconds are outside float's
// exact-integer range and the sweep compares differences of these.
template <typename GateV, typename LiveAcc, typename AcceptFn, typename EmitFn>
void heartbeatReemit(Bonxai::VoxelGrid<GateV>& gate,
                     Bonxai::VoxelGrid<double>& stamps, LiveAcc& live,
                     double t_now, double period, AcceptFn&& accept,
                     EmitFn&& emit) {
  auto gacc = gate.createAccessor();
  stamps.forEachCell([&](double& t_emit, const Bonxai::CoordT& c) {
    if (t_now - t_emit < period) return;
    const auto* v = live.value(c, false);
    if (!v) return;
    if (!accept(*v)) return;
    if (auto* g = gacc.value(c, false)) *g = *v;
    t_emit = t_now;
    emit(*v, c);
  });
}

/// Generate a semantic color palette of the given size.
/// First 10 entries are fixed well-known colors, rest are golden-angle HSV.
inline std::vector<std::array<float, 3>> generateSemanticColors(size_t count) {
  static const std::array<float, 3> kBase[] = {
    {.5f,.5f,.5f}, {0,1,0}, {.5f,.3f,.1f}, {.3f,.3f,.3f}, {.1f,.5f,.1f},
    {1,0,0}, {0,0,1}, {1,1,0}, {1,0,1}, {0,1,1}
  };
  std::vector<std::array<float, 3>> colors;
  colors.reserve(count);
  for (size_t i = 0; i < 10 && i < count; ++i)
    colors.push_back(kBase[i]);
  while (colors.size() < count) {
    float h = std::fmod(colors.size() * 137.508f / 360.f, 1.f);
    float h6 = h * 6, x = 1 - std::fabs(std::fmod(h6, 2.f) - 1.f);
    std::array<float, 3> c;
    if (h6 < 1) c = {1, x, 0};
    else if (h6 < 2) c = {x, 1, 0};
    else if (h6 < 3) c = {0, 1, x};
    else if (h6 < 4) c = {0, x, 1};
    else if (h6 < 5) c = {x, 0, 1};
    else c = {1, 0, x};
    colors.push_back(c);
  }
  return colors;
}

/// Result of selecting the strongest top-K semantic slots from a Voxel.
/// `kept` holds the chosen (class_id, count) pairs in descending count order;
/// only the first `kept_count` entries are valid. `dropped_mass` is the sum
/// of the counts that were *not* kept and must be folded into the consumer's
/// `a_unk` to preserve total semantic mass.
struct TopKSemantics {
  std::array<std::pair<uint16_t, float>, K_TOP> kept{};
  size_t kept_count = 0;
  float dropped_mass = 0.f;
};

/// Select the `top_k` strongest semantic slots from `v` (sorted descending by
/// count) and report any dropped slots' mass via `dropped_mass`.
///
/// `sparse_add` does not maintain slot order, so the K_TOP slots in a Voxel
/// are in arbitrary order with respect to count. A naive "first K non-zero
/// slots" loop can both promote a weak slot over a strong one (label bug) and,
/// if the dropped counts aren't folded into `a_unk`, leak total semantic mass
/// (mass-conservation bug). This helper exists so every consumer that wants
/// fewer than K_TOP classes uses the same correct selection rule.
inline TopKSemantics selectTopKSemantics(const Voxel& v, int top_k) {
  std::array<std::pair<uint16_t, float>, K_TOP> pairs{};
  size_t n = 0;
  for (int i = 0; i < K_TOP; ++i) {
    if (v.sem_cnt[i] > 0.f) {
      pairs[n++] = {v.sem_cls[i], v.sem_cnt[i]};
    }
  }
  // Hand-rolled insertion sort (n ≤ K_TOP) instead of std::sort: at -O3 the
  // inlined std::sort pulls in its 16-element introsort fallback, whose dead
  // `__first + 16` access trips a -Warray-bounds false positive when this is
  // inlined into the dscovox refold path. Descending by count; identical output
  // for this n.
  for (size_t i = 1; i < n; ++i) {
    const std::pair<uint16_t, float> key = pairs[i];
    size_t j = i;
    while (j > 0 && key.second > pairs[j - 1].second) { pairs[j] = pairs[j - 1]; --j; }
    pairs[j] = key;
  }

  TopKSemantics out;
  // Clamp the request to [0, K_TOP]. A negative `top_k` is treated as 0 (not 1):
  // a caller asking for "no semantic slots" (occupancy-only emit) must get
  // kept_count == 0 and have the *entire* semantic mass folded into
  // `dropped_mass`, rather than silently keeping one class and under-folding by
  // one slot. The previous std::max(1, top_k) floor violated that intent and
  // leaked the strongest slot's mass past the dropped_mass accumulation.
  const size_t cap = std::min<size_t>(static_cast<size_t>(K_TOP),
                                      top_k < 0 ? 0u : static_cast<size_t>(top_k));
  out.kept_count = std::min(n, cap);
  for (size_t i = 0; i < out.kept_count; ++i) out.kept[i] = pairs[i];
  for (size_t i = out.kept_count; i < n; ++i) out.dropped_mass += pairs[i].second;
  return out;
}

/// Argmax tracked semantic class + Hutter-framework-consistent posterior
/// probability. Returns (best_class_id, p_best) under the (Kv + 1)-Dirichlet
/// over { active tracked classes } ∪ { unknown bucket }, with +1 prior on
/// every slot. Kv = `n_active` is *per-voxel* (the count of tracked slots
/// with sem_cnt > 0 at this voxel), not the compile-time K_TOP cap:
///
///   p(best) = (best_cnt + 1) / [Σ_{tracked active} (cnt + 1) + (effectiveResidual(v) + 1)]
///
/// Matches the categorical used by `semanticEntropy` / `semanticVariance`
/// in scovox_core, so all three uncertainty signals (entropy, variance,
/// and the published confidence) stay mutually consistent. Replaces the
/// pre-2026-05-03 inline `cf = best_cnt / Σ tracked` rule, which dropped
/// `a_unk` and the Dirichlet prior from the denominator and was therefore
/// systematically over-confident whenever K_TOP eviction had occurred.
///
/// Edge cases:
///   - n_active == 0 (Beta evidence but no semantic observations): returns
///     (0, 0.f). Callers gating on `p_best >= threshold` will not colour /
///     emit a label — correct behaviour.
///   - Tied counts: first-index-wins from the inner strict-`>` test, which
///     matches `sparse_add`'s eviction rule (also strict-`>`). The argmax
///     is therefore *not unique* under exact ties; this propagates the
///     same first-arrival bias flagged by C4 in the ablations punch list,
///     and the paper should not claim uniqueness without that caveat.
/// Template form (D6): shared body for Voxel and SemBetaVoxel. Both
/// expose `sem_cnt[K_TOP]`, `sem_cls[K_TOP]`, and the
/// `effectiveResidual(v)` Hutter helper accepts both via its own
/// template overload (uncertainty.hpp). Existing call sites pass a
/// Voxel and the deduction picks the same body that used to be the
/// non-template overload — no behavioural change for the legacy path.
template <typename V>
inline std::pair<uint16_t, float> argmaxClassConfidence(const V& v) {
  uint16_t best_cls = 0;
  float    best_cnt = 0.f;
  float    sum_cnt  = 0.f;
  int      n_active = 0;
  for (int i = 0; i < K_TOP; ++i) {
    if (v.sem_cnt[i] > 0.f) {
      sum_cnt += v.sem_cnt[i];
      ++n_active;
      if (v.sem_cnt[i] > best_cnt) {
        best_cnt = v.sem_cnt[i];
        best_cls = v.sem_cls[i];
      }
    }
  }
  if (n_active == 0) return {0, 0.f};
  // The residual term here is `effectiveResidual(v)`, which is now bounded above
  // by N = Σ sem_cnt + a_unk (the Hutter escape mass is clamped to N in
  // uncertainty.hpp). That bound is what keeps this confidence denominator sane
  // for weakly-observed voxels: e.g. sem_cnt={0.05}, a_unk=0 gives residual 0.05
  // (not the unbounded ~10 the raw m/(2 ln ratio) term used to produce), so
  // p_best ≈ 1.05/2.1 ≈ 0.5 rather than collapsing to ~0.087 below the labelling
  // threshold. We deliberately do NOT add a second, tighter cap (e.g. clamp the
  // residual to sum_cnt) here: this categorical must stay identical to the one
  // used by semanticEntropy / semanticVariance so all three uncertainty signals
  // remain mutually consistent, and the bound that fixes the collapse lives in
  // the shared effectiveResidual helper.
  const float denom = sum_cnt + static_cast<float>(n_active)
                    + effectiveResidual(v) + 1.f;
  if (denom <= 0.f) return {best_cls, 0.f};
  return {best_cls, (best_cnt + 1.f) / denom};
}

} // namespace scovox
