#pragma once

/// @file scovox_map_split.hpp
/// @brief Composer for the split-grid SCovox substrate (split).
///
/// Owns one `TsdfMap` (band-only, SLIM-VDB-equivalent) and one `SemSplitMap`
/// semantic substrate — a `BetaVoxel` occupancy grid ∥ a `DirVoxel` semantics
/// grid (de-unified). This is the wire path; it is the only substrate.
///
/// Per-frame integration dispatches to TSDF + the SemSplitMap substrate.
/// Mesh / pointcloud extraction comes from TsdfMap geometry + labelMesh /
/// labelPointCloud against the Dir (semantics) grid.

#include <Eigen/Core>
#include <algorithm>
#include <bonxai/bonxai.hpp>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <vector>

#include "scovox/marching_cubes.hpp"
#include "scovox/mesh_labelling.hpp"
#include "scovox/ray_iterator.hpp"
#include "scovox/refinement_regions.hpp"
#include "scovox/sem_split_map.hpp"
#include "scovox/tsdf_map.hpp"
#include "scovox/tsdf_voxel.hpp"
#include "scovox/walker_timers.hpp"

// Margin in voxels between the deposit window and where the seeded carve-off
// walk starts. Two half-diagonals (a dropped voxel's centre may sit h*sqrt(3)
// off the segment, and the aim point centre(k_far) may sit h*sqrt(3) off
// end_pos) plus one voxel of headroom. Guarded, never bare: an unpassed -D
// would otherwise compile to 0 and silently break the suffix. It sits at file
// scope, rather than beside its only reader, so `version.cpp` can include this
// header and report the compiled value: a build that widens the margin to
// measure what it buys must not print the same banner as the shipped default.
#ifndef SCOVOX_WALK_MARGIN_VOX
#define SCOVOX_WALK_MARGIN_VOX 2.7320508f
#endif

namespace scovox {

class ScovoxMapSplit {
 public:
  using CoordT = Bonxai::CoordT;

  struct Params {
    /// Shared resolution / leaf hierarchy for all grids — coord identity
    /// across grids is required by labelMesh and the per-voxel cross-grid
    /// queries in scovox_node's publisher.
    double  resolution = 0.05;
    uint8_t inner_bits = 2;
    uint8_t leaf_bits  = 3;
    /// Semantic (Dir) grid leaf bits — the ONE piece of geometry that is not
    /// shared. Coord identity across grids is a function of `resolution` only,
    /// so the labelMesh / cross-grid queries above are unaffected. See
    /// SemSplitMap::Params::dir_leaf_bits. 0 = inherit leaf_bits.
    uint8_t dir_leaf_bits = 2;

    TsdfMap::Params     tsdf;
    SemSplitMap::Params semsplit;

    /// Fused ray walker. When true, `integrateHit` runs a single exact DDA
    /// over the union range and feeds per-voxel updates into both the TSDF and
    /// the semantic substrate. When false, falls back to the two-DDA split
    /// path. Default true.
    bool fused_walker = true;

    /// When false, the fused walker skips every TSDF band write, so the TsdfMap
    /// grid stays empty. For callers that disabled TSDF (sdf_trunc passed as 0)
    /// but whose TsdfMap::Params still sanitises sdf_trunc back to a positive
    /// default — the band integration is then pure dead work if the TsdfMap grid
    /// is never read. Default true → TSDF integrates exactly as before. The
    /// occupancy (Beta) and semantic (Dir) substrates are unaffected either way.
    bool tsdf_enabled = true;

    /// Far-voxel fast paths in the fused walker (the skip and the fast carve
    /// documented at their gates in integrateHitFused). Both are shortcuts
    /// AROUND the exact per-voxel body, not reimplementations of it: false
    /// simply declines to take them and every voxel runs the same float body
    /// the near voxels always run.
    ///
    /// The shortcuts' correctness is a claim of BIT identity with that body,
    /// and this flag is how it is checked — the differential tests build one
    /// map with it false and one with it true, feed both the same rays, and
    /// compare all three grids byte-for-byte. Nothing in production sets it
    /// false; it is here rather than behind an environment variable so the
    /// switch is visible in the params the node prints.
    bool far_voxel_fast_paths = true;

    // ---- Fine TSDF band (localized two-lattice refinement) ----
    // 0 = off (default —
    // byte-identical behaviour, no fine grid allocated). k > 0 adds a second
    // sparse TSDF-only lattice at res_fine = resolution / 2^k, written only
    // inside registered refinement cylinders (addRefinementRegion), in a
    // ±fine_sdf_trunc_voxels fine-voxel band around gated hits. Independent
    // of tsdf_enabled: the fine band can run with the coarse TSDF off
    // (e.g. the occupancy-only LiDAR config).
    uint8_t fine_ratio_log2       = 0;
    int     fine_sdf_trunc_voxels = 3;      ///< fine trunc = this · res_fine
    float   fine_region_margin    = 0.15f;  ///< gate radius = model r + margin
    /// Per-scan anchor re-registration (drift absorption). When true, each
    /// scan's staged in-region hits are rigidly shifted by the 2-DoF fit
    /// against the region's canonical cylinder before fusing — see
    /// fitCylinderAnchorShift. When false, hits fuse at their odometry pose.
    bool            fine_anchor_enable = true;
    AnchorFitParams fine_anchor;
  };

  explicit ScovoxMapSplit(const Params& p)
      : tsdf_(    [&]{ auto t = p.tsdf;
                       t.resolution = p.resolution;
                       t.inner_bits = p.inner_bits;
                       t.leaf_bits  = p.leaf_bits;
                       return t; }())
      , semsplit_([&]{ auto s = p.semsplit;
                       s.resolution    = p.resolution;
                       s.inner_bits    = p.inner_bits;
                       s.leaf_bits     = p.leaf_bits;
                       s.dir_leaf_bits = p.dir_leaf_bits;
                       return s; }())
      , resolution_(p.resolution)
      , fused_walker_(p.fused_walker)
      , tsdf_enabled_(p.tsdf_enabled)
      , far_voxel_fast_paths_(p.far_voxel_fast_paths)
      , sem_band_(semsplit_.params().semantic_band_length)
      , fine_ratio_log2_(p.fine_ratio_log2)
      , fine_region_margin_(p.fine_region_margin)
      , fine_anchor_enable_(p.fine_anchor_enable)
      , fine_anchor_params_(p.fine_anchor) {
    // The band lives in the fused walker only (see integrateHitSplit). Asking
    // for both is a request that cannot be honoured, and honouring it silently
    // as "endpoint only" would hand back a null result that looks like a
    // measurement. Refuse loudly and zero the knob so `sem_band_` and the
    // params() the node prints agree with what actually runs.
    if (sem_band_ > 0.f && !fused_walker_) {
      std::fprintf(stderr,
          "[scovox] FATAL CONFIG: semantic_band_length=%.3f requires "
          "fused_walker=true; the split walker does not implement the band. "
          "Refusing to run endpoint-only under a band label.\n",
          static_cast<double>(sem_band_));
      std::abort();
    }
    if (fine_ratio_log2_ > 0) {
      // Second, independent TSDF lattice at res_fine. Band-only by
      // construction (space_carving=false → integrateRay walks exactly
      // [hit − trunc·û, hit + trunc·û]); trunc derives from the FINE voxel
      // count so it works with the coarse TSDF disabled (sdf_trunc = 0).
      TsdfMap::Params fp;
      fp.resolution    = p.resolution / static_cast<double>(1u << fine_ratio_log2_);
      fp.inner_bits    = p.inner_bits;
      fp.leaf_bits     = p.leaf_bits;
      fp.sdf_trunc     = static_cast<float>(
          std::max(1, p.fine_sdf_trunc_voxels) * fp.resolution);
      fp.space_carving = false;
      fine_tsdf_ = std::make_unique<TsdfMap>(fp);
    }
  }

  // -------------------------------------------------------------------
  // Per-frame integration
  // -------------------------------------------------------------------

  /// `is_dynamic` (default false) routes the endpoint's occupancy + semantics to
  /// the transient substrate and suppresses the persistent TSDF surface for this
  /// ray, so moving objects leave no permanent geometry; the free-space carve
  /// stays persistent. See SemSplitMap::applyHitUpdate / decayTransient.
  /// `carve_reach` bounds the free-space carve to the last `carve_reach`
  /// metres of the ray before the hit; <= 0, or a reach at least the ray
  /// length, carves the whole ray. `origin` is always the TRUE sensor origin:
  /// the reach only shortens the carve, it never moves where the ray starts,
  /// so the TSDF sign of every voxel is taken against the sensor.
  void integrateHit(const Eigen::Vector3f&         origin,
                    const Eigen::Vector3f&         endpoint,
                    const std::vector<float>*      sem_probs,
                    bool                           is_dynamic = false,
                    const HitWeights*              prof = nullptr,
                    float                          carve_reach = 0.f) {
    // Fine TSDF band routing — walker-independent, so the fused and split
    // paths stay in parity. Dynamic rays leave no fine surface (same rule
    // as the coarse TSDF); geometry-off sources (RGB-D overlay) never
    // touch geometry. One null-check when the fine band is off.
    if (fine_tsdf_ && !is_dynamic && !(prof && prof->geometry_off)) {
      stageFineHit(origin, endpoint);
    }
    if (fused_walker_) {
      integrateHitFused(origin, endpoint, sem_probs, is_dynamic, prof,
                        carve_reach);
    } else {
      integrateHitSplit(origin, endpoint, sem_probs, is_dynamic, prof,
                        carve_reach);
    }
  }

  /// Fused walker — one exact DDA, per-voxel SDF computed once and
  /// dispatched into both `TsdfMap::applyBandUpdate` and (in the carve zone)
  /// the semantic substrate's `applyCarveUpdate`/`applyHitUpdate`.
  void integrateHitFused(const Eigen::Vector3f&    origin,
                         const Eigen::Vector3f&    endpoint,
                         const std::vector<float>* sem_probs,
                         bool                      is_dynamic = false,
                         const HitWeights*         prof = nullptr,
                         float                     carve_reach = 0.f) {
    // A geometry-off source (RGB-D semantics overlay) writes NO TSDF band this
    // ray, so its noisy depth never enters the Curless–Levoy surface — geometry
    // stays 100% LiDAR. Null prof / geometry_off=false keeps TSDF exactly as
    // before. Combined with the existing is_dynamic suppression below.
    const bool geometry_off = (prof && prof->geometry_off);
    const auto t0 = walkNow();

    const Eigen::Vector3f d = endpoint - origin;
    const float depth = d.norm();
    if (depth < 1e-4f) {
      // Degenerate ray (origin≈endpoint): no TSDF or semantic work happens.
      // Attribute the (near-zero) bracket to tsdf_ns_ — same accumulator the
      // main return below uses — so the fused walker reports ALL of its time in
      // one bucket. (Routing this to sem_ns_ would be doubly wrong: it does
      // no semantic work, and it splits the fused path's time across two
      // accumulators whose per-substrate split is meaningless on this path.)
      const auto t1 = walkNow();
      tsdf_ns_ += walkNs(t0, t1);
      return;
    }
    const Eigen::Vector3f u = d / depth;
    // The carve window. Full-ray by default: every voxel in front of the
    // surface is free space, so the carve gate below is `sdf <= depth`. A
    // positive reach shorter than the ray carves only its last `carve_reach`
    // metres. The window shortens the WALK too (see `walk_back`), but never
    // the ray: `origin` stays the sensor, so `sdf` keeps its sign against the
    // sensor for every voxel — a voxel between the sensor and the window is
    // in FRONT of the surface, and its TSDF says so.
    const bool  windowed   = carve_reach > 0.f && carve_reach < depth;
    const float carve_band = windowed ? carve_reach : depth;

    const auto& tparams = tsdf_.params();
    const float trunc = tparams.sdf_trunc;
    // `grid` below was constructed from this exact double (TsdfMap's ctor
    // passes its sanitised params_.resolution through unchanged), so
    // `(double)c.x * res` in visit_one reproduces grid.coordToPos()
    // bit-for-bit. Hoisted here so the DDA loop pays no accessor call.
    const double res  = tparams.resolution;
    const float h     = 0.5f * static_cast<float>(tparams.resolution);

    // SLIM-VDB-style flat semantic band (Params::semantic_band_length). Decided
    // once per ray, not per voxel, so the branch inside the DDA is a bool test.
    // Excluded cases, all of them deliberate:
    //   is_dynamic     — a moving object must not paint its class onto the
    //                    static surfaces its beam passes through or stops on;
    //                    its endpoint already routes to the transient grids.
    //   geometry_off /
    //   kernel_radius  — an RGB-D overlay source owns the BKI ball path
    //                    (applyHitUpdateKernel). Running the band as well would
    //                    deposit that source's class twice per hit.
    //   no observation — a bare geometric return has no opinion to pool.
    //
    // The observation itself is prepared once here too, for the same reason the
    // branch is decided once: the walk below deposits into many more voxels
    // than the frame has pixels, and nothing about the preparation depends on
    // which voxel it lands in.
    const SemObs& obs = semsplit_.prepareRayObs(sem_probs);
    const bool band_active = sem_band_ > 0.f && !is_dynamic && !geometry_off
                          && !(prof && prof->kernel_radius > 0.f)
                          && obs.present;

    // Is the free-space carve a guaranteed no-op for THIS ray? applyCarveUpdate
    // returns on `w_inc <= 0` before it touches any state — no grid read, no
    // carve_stage_ entry, no wall latch — and `w_inc` is exactly the expression
    // below, per-ray profile override included. Decided once per ray because
    // two things downstream turn on it: which far-voxel fast path arms, and how
    // far back the walk has to start.
    const bool carve_off =
        (prof ? prof->w_free : semsplit_.params().w_free) <= 0.f;

    // How far in front of the hit the walk starts. `carve_band` is `depth`
    // unless a window is set, so the full-ray walk starts at the sensor. A
    // windowed walk starts at the window's near edge, or at `trunc` when the
    // TSDF band reaches further: the band is written from the same walk, and
    // every voxel it can write must be stepped on.
    const float walk_back = tparams.space_carving
        ? carve_band
        : std::max(carve_band, trunc);
    // The band is symmetric about the surface, but the walk behind it normally
    // stops at `trunc`. Extend the far end when the band reaches deeper, else
    // the behind-surface half is silently clipped and the knob stops meaning
    // what it says. At band ≤ trunc — the mirror configuration, both 0.30 m on
    // KITTI — this is the old expression exactly and costs no extra steps.
    // Voxels gained beyond trunc have sdf ≤ −trunc, which applyBandUpdate drops
    // and the semCarve gate (sdf > 0) never sees, so TSDF/occupancy are unmoved.
    //
    // This is also the DDA's aim point, and that is why it is not trimmed when
    // part of it is dead. ExactRayIterator steers at the CENTRE of `coord_to`
    // (see its caveat), so `k_far` sets the direction of the whole segment, not
    // just where it ends: shortening it rotates the walk and changes which
    // voxels are crossed IN FRONT of the surface too, where every write
    // actually happens. Measured rather than argued — a shortened `k_far`
    // changes the dump. The dead tail is dropped by ending the walk early
    // instead; see `trim_tail` below.
    const float back_reach = band_active ? std::max(trunc, sem_band_) : trunc;

    // Behind-surface tail trim. `TsdfMap::sanitise` re-clamps a non-positive
    // `sdf_trunc` back to 0.15 m, so a ray integrated with the TSDF switched
    // off still carries a positive `trunc` into `back_reach` and walks past the
    // surface for a band that reaches nowhere near as deep — at trunc 0.15,
    // band 0.10, res 0.05 that is the deepest 0.05 m of every ray, and the
    // exact DDA crosses ~1.8 voxels per voxel of extent.
    //
    // Armed only when the TSDF cannot write this ray, which makes the semantic
    // band the ONLY surviving behind-surface write and `useful_back` exactly
    // its reach. The reduction is then exact. Behind the hit the carve gate
    // (sdf > 0) cannot fire and the band gate needs `dist < sem_band_`; the
    // stop is taken on the ALONG-RAY offset `t` past the hit, which satisfies
    // `dist >= t` and is non-decreasing along the walk (the iterator steps one
    // axis at a time and always in the direction of travel, so each step adds
    // `res·|u_i| >= 0` to it). So the first voxel with `t >= useful_back`
    // proves every later voxel is outside the band as well.
    //
    // `t` is measured, not bounded from `dist`. Bounding it costs a squared
    // compare instead of a dot product and is wrong here: the bound needs the
    // voxel centre's offset from the TRUE ray, while the half-voxel-diagonal
    // guarantee is against the AIMED segment, and the two differ by up to
    // another half diagonal. Using the tighter bound stops the walk one voxel
    // early on the rays where those two deviations add, and the dump says so.
    const bool  tsdf_writes = tsdf_enabled_ && !is_dynamic && !geometry_off;
    const float useful_back = band_active ? sem_band_ : 0.f;
    const bool  trim_tail   = !tsdf_writes && useful_back < back_reach;

    const Eigen::Vector3f start_pos = endpoint - walk_back * u;
    const Eigen::Vector3f end_pos   = endpoint + back_reach * u;

    auto& grid = tsdf_.grid();
    const auto k0    = grid.posToCoord(start_pos.x(), start_pos.y(), start_pos.z());
    const auto k_far = grid.posToCoord(end_pos.x(),   end_pos.y(),   end_pos.z());
    const auto k_hit = grid.posToCoord(endpoint.x(),  endpoint.y(),  endpoint.z());

    // SLIM-VDB-shaped walk for the carve-off pipeline.
    //
    // The walk reaches all the way back to the sensor origin for ONE reason:
    // the free-space carve deposits on every voxel in front of the surface.
    // With the carve a no-op for this ray, everything outside a short window
    // around the hit is traversed in order to write nothing — and that window
    // is the same span SLIM-VDB integrates over (depth ± trunc). Cutting to it
    // is what puts the two mappers' traversal on the same footing.
    //
    // This does NOT weaken the traversal. The exact DDA still runs, one axis
    // per step, over every voxel that can be written; what changes is where the
    // segment starts. The cut is a true SUFFIX of the full walk, not a new
    // shorter ray: the seed is placed ON the segment the full walk traverses —
    // A = start_pos to B = centre(k_far), the line the aim caveat defines — so
    // the boundary crossings from there on are the same events in the same
    // order. exact_body reads only (c, origin, endpoint) and never the walk's
    // start, so a surviving voxel computes exactly what it computed before; and
    // with the carve off no latch (carve_blocked, ring_left) can be set by a
    // dropped voxel. Held to byte-identical dumps against the full walk.
    //
    // How far back the window must reach. A dropped voxel is entered and left
    // before the seed, so every point X of the segment inside it lies at least
    // `front_reach` along the line before the foot of `endpoint`, and the
    // voxel centre is within h·√3 of some such X. Hence
    // `dist(centre, endpoint) >= front_reach − h·√3`, and no gate can fire once
    // that clears the widest one still active:
    //   TSDF band     sdf <= trunc + h   — only on a ray that writes TSDF
    //   semantic band sdf <= sem_band_   — only while the band is active
    //   carve         — the no-op that armed this in the first place
    // Two half-diagonals, then, not one: the seed is placed by measuring back
    // from B, and B is itself within h·√3 of end_pos, so the foot of
    // `endpoint` sits `back_reach` from B only to that same tolerance. The
    // margin is therefore G + 2·h·√3 = G + √3·res, plus one voxel of headroom
    // so it clears the derivation rather than sitting on it.
    // Everything the cut needs is computed INSIDE the branch: the carving
    // pipeline is the shipped one and must not pay a flop for a window it
    // never uses.
    Eigen::Vector3d seed_pos = start_pos.cast<double>();
    auto k_start = k0;
    constexpr float kWalkMarginVox = SCOVOX_WALK_MARGIN_VOX;

    // Held OUT OF LINE for the same reason exact_body is: this is a ray-rate
    // computation on a walker whose frame is sized for its voxel-rate one, and
    // the carving pipeline never runs it at all. Inline, its Eigen temporaries
    // widen that frame for every ray of every arm.
    auto seed_carve_off_walk = [&]() __attribute__((noinline)) {
      const float useful_front = std::max(tsdf_writes ? trunc + h : 0.f,
                                          band_active ? sem_band_ : 0.f);
      const float front_reach =
          useful_front + static_cast<float>(res) * kWalkMarginVox;
      const Eigen::Vector3d B((static_cast<double>(k_far.x) + 0.5) * res,
                              (static_cast<double>(k_far.y) + 0.5) * res,
                              (static_cast<double>(k_far.z) + 0.5) * res);
      const Eigen::Vector3d AB = B - seed_pos;
      const double len  = AB.norm();
      const double keep = static_cast<double>(front_reach)
                        + static_cast<double>(back_reach);
      if (len <= keep) return;
      seed_pos += AB * ((len - keep) / len);
      k_start = grid.posToCoord(seed_pos.x(), seed_pos.y(), seed_pos.z());
    };
    if (carve_off) seed_carve_off_walk();

    // Far-voxel skip. When free-space carving is a guaranteed no-op — a carve
    // frame is open (the live pipeline) AND batch_free_carve=false, so
    // applyCarveUpdate returns before touching any state — and space_carving
    // is off (the upper TSDF band gate is active), a voxel far enough from
    // the hit can produce NO observable write:
    //   - TSDF band:  front voxels beyond trunc+h fail `sdf <= trunc + h`;
    //     the walk never extends more than back_reach behind the hit, so
    //     every behind-surface voxel stays inside the threshold.
    //   - semantic band: |sdf| <= sem_band_ fails beyond the threshold.
    //   - carve: the no-op above, which also returns true, so carve_blocked
    //     latches identically with or without the skip.
    // The threshold is Chebyshev distance in COORD units, which is a LOWER
    // bound on the Euclidean voxel distance — so "Chebyshev beyond far_thr"
    // implies "metrically beyond the band" whatever path the traversal took,
    // and the test errs toward running the exact body. +1 is a guard ring
    // absorbing float rounding at the gate boundaries (endpoint-inside-voxel
    // offset is < h·√3 < res). Computed in double and clamped BEFORE the int
    // cast so an absurd sdf_trunc cannot overflow it into "skip everything".
    //
    // `carve_off` is the third way that no-op arises, and the only one that
    // does not need a frame open: applyCarveUpdate returns on `w_inc <= 0`
    // ahead of both the batched and the immediate branch. Routing those rays
    // here rather than to the fast carve below writes nothing either way
    // (semCarve returns true without touching state, so the carve_blocked
    // latch is unmoved) and skips the call.
    const bool far_skip = far_voxel_fast_paths_
                       && !tparams.space_carving
                       && (carve_off
                           || (semsplit_.carveFrameOpen()
                               && !semsplit_.params().batch_free_carve));

    // Far-voxel fast CARVE — the batch_free_carve=true counterpart of the skip
    // above (the two share every gate except that flag, so at most one arms per
    // ray). Beyond far_thr a voxel's exact body reduces to the carve branch
    // ALONE: the TSDF gate (sdf <= trunc + h) and the band gate
    // (sdf <= sem_band_) fail by the same far_thr construction the skip relies
    // on, no behind-surface voxel can be beyond far_thr (the walk extends only
    // back_reach ≈ far_thr·res − res behind the hit), and c != k_hit is free
    // (the hit is at Chebyshev 0). So the fast path calls semCarve directly —
    // all-integer distance tests, none of the vc/dist/proj float work — with
    // the carve_blocked latch guard kept verbatim.
    //
    // Two structural guards make the reduction exact, not approximate:
    //   depth >= trunc (arming): then walk_back = max(depth, trunc) = depth,
    //     so start_pos reconstructs the ray ORIGIN (to float rounding) and no
    //     walk voxel lies behind the origin — behind-origin voxels have
    //     proj < 0, sdf < 0, and carve NOTHING in the exact body, so the fast
    //     path (which always carves) must never see one. With depth < trunc
    //     the walk does start behind the origin; the fast carve stays off and
    //     the ray runs the exact body for every voxel, as before.
    //   Chebyshev(c, k_origin) > 2 (origin guard ring): within ~2 voxels of
    //     the origin, dist can exceed carve_band = depth (a voxel centre up to
    //     h·√3 BEHIND the origin along the ray) and proj approaches the 1e-12
    //     degeneracy guard. Outside the ring the along-ray offset is
    //     ≥ ~1.9·res, giving carve_band − dist ≥ ~1.8·res and
    //     proj ≥ ~5·res² — orders of magnitude beyond float noise — so
    //     `sdf > 0 && sdf <= carve_band` holds with certainty. Ring voxels
    //     fall through to the exact float body; their outcome is unchanged.
    //     The ring is measured from the EXACT origin voxel (posToCoord of the
    //     true origin, below), not from k0: start_pos = endpoint − depth·u
    //     reconstructs the origin only to ~2 ulp, so k0 can land one voxel off
    //     across a voxel boundary, which would shift the ring the margins
    //     above were derived for.
    // Operating envelope (shared with the far-voxel skip above): the margins
    // scale with res, but the voxel-centre float `float(coord)·res + h`
    // quantizes at ulp(|world position|) — at |world coord| ≳ 4×10⁶ m with
    // res = 0.05 that ulp is 10 voxels, swamping the ring, and the reduction
    // has an executed counterexample (a fast-carved voxel whose exact body
    // computes proj < 0). The map frame must keep |world coord|/res ≲ 8×10⁷
    // and ray length/res ≲ 3×10⁷; local/odometry frames sit 3–4 orders of
    // magnitude inside both.
    // The arming guard is really `walk_back == depth`: start_pos IS the sensor
    // origin, so nothing walked lies behind it. That needs BOTH `depth >=
    // trunc` (the max() picks depth) and no carve window (`carve_band` is
    // depth). A windowed walk starts `max(carve_band, trunc)` short of the
    // hit, which is inside far_thr, so it has no far voxel to offer anyway.
    //
    // `back_reach <= trunc` keeps the walk's tail inside the radius. Sized
    // from `trunc + h`, the radius is trunc/res + 2 voxels against a tail of
    // trunc/res, so k_far, which rounds up to √3 voxels further out on a
    // diagonal ray, stays inside it. A semantic band wider than trunc
    // stretches the tail to sem_band_/res while the radius it sets is only
    // sem_band_/res + 1.5, so the end of a diagonal ray can lie outside, where
    // the fast path would carve a behind-surface voxel that the exact body
    // refuses (sdf < 0). Those rays run the exact body throughout.
    const bool far_carve = far_voxel_fast_paths_
                        && !tparams.space_carving
                        && !carve_off          // far_skip owns those rays
                        && semsplit_.carveFrameOpen()
                        && semsplit_.params().batch_free_carve
                        && !windowed
                        && depth >= trunc
                        && back_reach <= trunc;
    int64_t far_thr = 0;
    int64_t far_thr_sq = 0;
    if (far_skip || far_carve) {
      // The two fast paths need DIFFERENT radii, because they are different
      // reductions.
      //
      // far_skip claims a voxel writes nothing, so its radius is the widest
      // gate that can still FIRE on this ray -- not the widest that exists. A
      // ray whose TSDF is switched off (or which is dynamic / geometry-off)
      // can never take the `sdf <= trunc + h` branch, so carrying `trunc`
      // there reserves the exact body for voxels already decided, and
      // `sanitise` re-clamps a non-positive sdf_trunc back to 0.15 m, so that
      // reservation survives switching the TSDF off. These are the same two
      // terms, for the same reason, as `useful_front` above: front and back
      // halves of one window, which must not disagree about its size.
      //
      // far_carve CARVES out there instead of returning, and only a voxel in
      // FRONT of the surface may be carved -- the exact body decides that with
      // `sdf > 0`, the fast path instead relies on no behind-surface voxel
      // ever reaching the far side of the radius. That holds only while the
      // radius clears the walk's reach behind the hit, which is a second
      // precondition the skip does not have and which shrinking would break.
      // So far_carve keeps the widest-gate-that-exists form unchanged.
      const double gate_reach = far_skip
          ? std::max(tsdf_writes ? static_cast<double>(trunc) + h : 0.0,
                     band_active ? static_cast<double>(sem_band_) : 0.0)
          : std::max(static_cast<double>(trunc) + h,
                     static_cast<double>(sem_band_));
      const double thr_vox = (gate_reach + h) / res + 1.0;
      far_thr = (thr_vox >= static_cast<double>(std::numeric_limits<int64_t>::max()))
          ? std::numeric_limits<int64_t>::max()
          : static_cast<int64_t>(thr_vox);
      // The gate below tests the EUCLIDEAN coord distance, which is what the
      // derivations above are actually written in — Chebyshev appears there
      // only as a lower bound on it ("the test errs toward running the exact
      // body"). Testing the distance itself is sound by the same argument and
      // strictly tighter: every voxel the Chebyshev form classified as far is
      // still far, plus the corners of the cube that lie outside the sphere.
      // Saturated at a cap that keeps 3·far_thr² inside int64; above the cap
      // the per-axis tests can never fire either, so the gate is inert exactly
      // as it was before.
      constexpr int64_t kSqCap = int64_t(1) << 30;
      far_thr_sq = (far_thr >= kSqCap) ? std::numeric_limits<int64_t>::max()
                                       : far_thr * far_thr;
    }
    // Origin voxel for the fast-carve guard ring (see above). k_hit when the
    // fast carve is off: never read, but keeps the value initialized.
    const auto k_origin = far_carve
        ? grid.posToCoord(origin.x(), origin.y(), origin.z())
        : k_hit;

    // SLIM-VDB default weight, as a plain float: the constant case is the only
    // one the fused walker uses, and applyBandUpdate's float overload skips the
    // per-voxel std::function indirect call (weight_fn(sdf) ≡ 1.0f here).
    constexpr float tsdf_weight = 1.0f;
    bool carve_blocked = false;
    // Set by the behind-surface tail trim; ends the DDA loop, and ALSO skips
    // the explicit visit_one(k_far) that follows it -- provably a no-op once
    // latched, see the skip site. visit_one(k_hit) still runs unguarded.
    bool stop_walk = false;
    // Latched once the walk is provably clear of the origin guard ring
    // for the rest of THIS ray; see the latch site below.
    bool ring_left = false;
    bool k_hit_visited = false;

    // The exact float body is held OUT OF LINE from the DDA lambda below.
    // With it inline the loop's register allocation is sized for the float
    // case, so the integer far path -- 63% of the voxels this walker steps
    // through -- pays for a frame it never uses. Out of line, the hot path's
    // frame is small enough to stay in registers. Same arithmetic, same
    // evaluation order, same iterator over the same segment: this is a codegen
    // change only and the dumps are byte-identical, which is the acceptance
    // test it was held to (REVIEW_LOG E-W5).
    auto exact_body = [&](const CoordT& c) __attribute__((noinline)) {
      ++exact_body_voxels_;
      if (c == k_hit) k_hit_visited = true;

      // Inlined grid.coordToPos(c): identical double multiply (`res` is the
      // grid's own resolution), identical float narrowing order — the product
      // narrows to float BEFORE the +h add, as coordToPos's double return did
      // via static_cast<float>(p.x). An all-double form narrowed once at the
      // end rounds differently on 244 of 801 coords at res=0.05 — enough to
      // land a centre exactly on the ray origin or endpoint, where proj
      // collapses to 0 and the voxel takes the degeneracy return below.
      // Covered by AxisAlignedTsdfValuesBitIdenticalToSplitWalker.
      const Eigen::Vector3f vc(
          static_cast<float>(static_cast<double>(c.x) * res) + h,
          static_cast<float>(static_cast<double>(c.y) * res) + h,
          static_cast<float>(static_cast<double>(c.z) * res) + h);
      const Eigen::Vector3f v_voxel_origin = vc - origin;
      const Eigen::Vector3f v_point_voxel  = endpoint - vc;
      const float dist = v_point_voxel.norm();
      const float proj = v_voxel_origin.dot(v_point_voxel);

      // (3) Hit (endpoint voxel) — semantic/occupancy update. Run this BEFORE
      // the proj≈0 early-return: when the endpoint lands exactly on a voxel
      // centre, v_point_voxel≈0 so proj≈0, and returning here would skip the
      // hit update entirely — leaving the surface voxel at prior and diverging
      // the fused walker from the non-fused SemSplitMap::integrateHit, which
      // applies the hit unconditionally. The TSDF band update below may still
      // skip on proj≈0 (its sign is ill-defined there), but semHit must not.
      if (c == k_hit) {
        semHit(c, obs, is_dynamic, prof);
      }

      if (std::fabs(proj) < 1e-12f) return;
      const float sign = (proj > 0.f) ? 1.f : -1.f;
      const float sdf  = sign * dist;

      // Behind-surface tail trim (armed above, and only when the TSDF cannot
      // write). The `sdf < 0` test keeps the dot product off the front of the
      // ray, which is all but a few voxels of it. Every gate below is already
      // decided for this voxel: the carve needs sdf > 0, the band needs
      // dist < sem_band_ = useful_back and dist >= t — so returning here drops
      // nothing, and latching the stop drops nothing for the rest of the walk.
      if (trim_tail && sdf < 0.f) {
        const float t_back = -v_point_voxel.dot(u);  // offset past the hit
        if (t_back >= useful_back) {
          stop_walk = true;
          return;
        }
      }

      // (1) TSDF band update — gate + clamp + Curless–Levoy. The fused walker
      // walks the whole carve window (walk_back = max(carve_band, trunc)), so
      // the upper gate here must MATCH the non-fused TsdfMap::integrateRay
      // band, which depends on space_carving:
      //   - space_carving=false (Replica/KITTI default): the non-fused path
      //     walks only [hit−trunc, hit+trunc], so we keep the `sdf <= trunc + h`
      //     band gate; dropping it would write the whole front ray that the
      //     non-fused path never touches (and break the band invariant).
      //   - space_carving=true: the non-fused path walks [origin, hit+trunc] and
      //     applyBandUpdate clamps every in-front voxel (incl. sdf > trunc) to
      //     +trunc, so we drop the upper gate to integrate the full carve front.
      // applyBandUpdate owns the lower gate (`sdf <= -trunc` → drop) for both.
      // Dynamic rays write NO persistent TSDF: a moving object must not leave a
      // permanent surface. Its occupancy/semantics live in the transient grids
      // (semHit above, is_dynamic=true); the free-space carve below stays
      // persistent (the air the object passed through is genuinely free).
      if (tsdf_enabled_ && !is_dynamic && !geometry_off && (tparams.space_carving || sdf <= trunc + h)) {
        tsdf_.applyBandUpdate(c, sdf, tsdf_weight);
      }

      // (1b) SLIM-VDB-style flat semantic band. This is the exact window
      // SLIM-VDB's Integrate writes `alpha[label] += 1` over — `sdf > -trunc`
      // on a ray it truncates at depth ± trunc — evaluated on voxels this DDA
      // is already standing on, which is why it costs no traversal.
      //
      // The endpoint is excluded: semHit above already deposited there, and
      // banding it too would give the surface voxel double weight relative to
      // its neighbours, inverting the smoothing this is meant to apply.
      //
      // Ordered BEFORE the carve so the occupancy `applyBandSemantic` reads is
      // this voxel's pre-carve state on the immediate path. On the live batched
      // path the carve is staged until flushCarveFrame, so p_occ cannot move
      // mid-scan and the two orders coincide — but they must not diverge
      // between paths, so the order is pinned here rather than left to luck.
      if (band_active && c != k_hit && sdf > -sem_band_ && sdf <= sem_band_) {
        semBand(c, obs, prof);
      }

      // (2) semantic carve (interior of carve band, not the hit voxel).
      // `carve_off` short-circuits the whole branch: applyCarveUpdate returns
      // on the identical `w_inc <= 0` test before it reads any state, and it
      // returns TRUE, so `carve_blocked` cannot latch either. The call is
      // out-of-line, so declining to make it is worth more than the test.
      if (!carve_off && c != k_hit && !carve_blocked
          && sdf > 0.f && sdf <= carve_band) {
        if (!semCarve(c, prof)) {
          carve_blocked = true;
        }
      }
    };

    auto visit_one = [&](const CoordT& c) {
      // A few integer subtractions replace the whole float body on far
      // voxels (see the derivations above). The hit voxel is at distance 0,
      // so k_hit can never take a fast path and the flag below stays correct.
      if (far_skip || far_carve) {
        const int64_t dx = static_cast<int64_t>(c.x) - k_hit.x;
        const int64_t dy = static_cast<int64_t>(c.y) - k_hit.y;
        const int64_t dz = static_cast<int64_t>(c.z) - k_hit.z;
        // The six per-axis comparisons come FIRST and unchanged, so the
        // common far voxel still leaves after one or two of them with no
        // arithmetic at all. Only a voxel inside the cube reaches the
        // squared term, and reaching it proves every |d| <= far_thr, which
        // bounds the sum at 3·far_thr² so the squares cannot overflow.
        // The term catches the cube corners that lie outside the sphere.
        if (dx > far_thr || -dx > far_thr ||
            dy > far_thr || -dy > far_thr ||
            dz > far_thr || -dz > far_thr ||
            dx * dx + dy * dy + dz * dz > far_thr_sq) {
          if (far_skip) {
            ++far_skipped_voxels_;  // carve OFF: provably no observable write
            return;
          }
          // far_carve: only the carve branch can fire out here — take it
          // directly unless inside the origin guard ring, whose voxels fall
          // through to the exact body (see the arming comment).
          bool outside_ring = ring_left;
          if (!outside_ring) {
            const int64_t ox = static_cast<int64_t>(c.x) - k_origin.x;
            const int64_t oy = static_cast<int64_t>(c.y) - k_origin.y;
            const int64_t oz = static_cast<int64_t>(c.z) - k_origin.z;
            outside_ring = ox > 2 || -ox > 2 || oy > 2 || -oy > 2 ||
                           oz > 2 || -oz > 2;
            if (outside_ring) {
              // Latch it. The walk leaves the ring once and never re-enters:
              // the iterator steps one axis at a time, always in the direction
              // of travel, so every |c.i − k0.i| is non-decreasing and so is
              // their max. k0 sits within 2 voxels of k_origin (start_pos =
              // endpoint − depth·u reconstructs the origin to ~2 ulp, which is
              // sub-voxel across the operating envelope above; 2 is a doubled
              // margin), so Chebyshev(c, k0) ≥ 5 puts Chebyshev(c, k_origin)
              // ≥ 3 — outside the ring — for the whole remainder of the ray.
              // k_hit is revisited out of order after the walk, but it sits at
              // distance 0 from itself and never reaches this branch, so the
              // latch is never consulted out of order.
              const int64_t bx = static_cast<int64_t>(c.x) - k0.x;
              const int64_t by = static_cast<int64_t>(c.y) - k0.y;
              const int64_t bz = static_cast<int64_t>(c.z) - k0.z;
              ring_left = bx >= 5 || -bx >= 5 || by >= 5 || -by >= 5 ||
                          bz >= 5 || -bz >= 5;
            }
          }
          if (outside_ring) {
            if (!carve_blocked) {
              if (!semCarve(c, prof)) {
                carve_blocked = true;
              }
            }
            ++far_carved_voxels_;
            return;
          }
        }
      }

      exact_body(c);
    };

    // k_start is the full walk's k0 unless the carve-off seed moved it forward
    // along the same segment; seed_pos tracks it so the iterator keeps the line.
    if (k_start == k_far) {
      visit_one(k_start);
      // Degenerate span. On the full walk it forces k_hit into that same voxel
      // (the hit lies between k0 and k_far), so this guard is inert there; the
      // carve-off seed starts closer to k_far, so the hit is covered
      // explicitly rather than by that argument.
      if (k_hit != k_start) visit_one(k_hit);
    } else {
      // k_start in, k_far out — hence the explicit visit_one(k_far) below. The
      // k_hit guard after it covers the near-endpoint deviation the walk's
      // centre-aiming caveat allows.
      ExactRayIterator(seed_pos, k_start, k_far, res,
                       [&](const CoordT& c) -> bool {
                         visit_one(c);
                         return !stop_walk;
                       });
      // `stop_walk` means the tail trim already fired on a voxel behind the
      // surface. k_far lies further back along the same ray, so its exact body
      // would recompute dist/proj only to take the same `t_back >= useful_back`
      // return -- it can deposit nothing, so skipping it cannot change the map.
      // Safe against k_far == k_hit too: the trim latches only on sdf < 0, so
      // if k_far were the hit voxel every DDA voxel would lie in FRONT of the
      // surface and nothing could have latched -- stop_walk would be false and
      // this guard would not fire. The one observable difference is the
      // `exact_body_voxels_` counter, which no longer counts these dead visits
      // (~1 per ray).
      if (!stop_walk) visit_one(k_far);
      if (!k_hit_visited && k_hit != k_far && k_hit != k_start) {
        visit_one(k_hit);
      }
    }

    // §16 ray-spread: one extra Stream-B deposit on the first distinct voxel
    // past the hit's boundary behind and/or in front along the ray. Runs
    // AFTER the walk so the p_occ it reads at k_hit is the post-commit one —
    // the same ordering as the split path, whose integrateHit calls it after
    // applyHitUpdate. Dynamic endpoints route to the transient substrate and
    // must not smear persistent neighbours (same rule as the TSDF gate).
    if (semsplit_.params().ray_spread != 0 && !is_dynamic) {
      semsplit_.raySpreadDeposit(origin, endpoint, k_hit, obs, prof);
    }

    const auto t1 = walkNow();
    // Fused walker: TSDF band updates and semantic hit/carve are interleaved in
    // ONE per-voxel loop, so wall-clock cannot be cleanly attributed per
    // substrate without bracketing every applyBandUpdate vs semHit/semCarve with
    // a clock read — two steady_clock::now() calls per voxel would dominate and
    // distort the very cost being measured in this hot walk. We
    // therefore report the COMBINED TSDF+semantic time under tsdf_ns_ and leave
    // sem_ns_ untouched on the fused path (it reads 0). For a true per-substrate
    // split, run the non-fused integrateHitSplit walker, which times the two
    // DDAs separately. See tsdfTimeUs()/semdirTimeUs() docs.
    //
    // This bracket is PER RAY, deliberately. A once-per-scan bracket in
    // beginCarveFrame/flushCarveFrame would be cheaper in clock calls but also
    // swallows the caller's per-pixel deproject/label/normal work, silently
    // redefining tsdf_ms from "the walker" to "the whole scan loop" under an
    // unchanged log token, and double-counts on the non-fused path, whose own
    // brackets sit inside it. Scope comparability with SLIM-VDB's
    // Integrate+Prune column depends on this staying per-walker.
    tsdf_ns_ += walkNs(t0, t1);
  }

  /// Non-fused split walker (two DDAs). Kept for A/B parity testing.
  ///
  /// NOTE: this path does NOT implement `semantic_band_length`. The band is
  /// defined as "deposit on the voxels the walker is already standing on", and
  /// the whole claim being tested is that this costs no extra traversal — which
  /// is only true of the fused walker's single DDA. Reimplementing it here
  /// would mean a third DDA and would measure something else. Callers get a
  /// hard warning at construction rather than silent endpoint-only numbers;
  /// see the `band + !fused_walker` check in ScovoxMapSplit's constructor.
  void integrateHitSplit(const Eigen::Vector3f&    origin,
                         const Eigen::Vector3f&    endpoint,
                         const std::vector<float>* sem_probs,
                         bool                      is_dynamic = false,
                         const HitWeights*         prof = nullptr,
                         float                     carve_reach = 0.f) {
    const auto t0 = walkNow();
    // Dynamic rays write no persistent TSDF (no ghost surface); the carve inside
    // semsplit_.integrateHit stays persistent, only the endpoint routes. A
    // geometry-off source (RGB-D overlay) also writes no TSDF — geometry stays
    // LiDAR-only (parity with the fused walker's band-write gate).
    //
    // `tsdf_enabled_` is tested here for the same reason, so the flag means one
    // thing on both walkers. It did not use to be: this path ran the whole
    // `TsdfMap::integrateRay` DDA — a second traversal of its own, not a few
    // voxels tacked onto a shared one — and filled a grid the flag declares
    // unread. A split-path run therefore paid in full for a TSDF it had
    // switched off, and any fused-vs-split comparison taken with the flag off
    // had one walker doing that work and one not.
    if (tsdf_enabled_ && !is_dynamic && !(prof && prof->geometry_off))
      tsdf_.integrateRay(origin, endpoint);
    const auto t1 = walkNow();
    // The carve window is a start point on this path: carveRay walks
    // [origin, hit), so the carve covers the last `carve_reach` metres when
    // the walk is started there. The TSDF above kept the true origin — its
    // band is placed about the hit and signed against the sensor either way.
    Eigen::Vector3f carve_from = origin;
    if (carve_reach > 0.f) {
      const Eigen::Vector3f d = endpoint - origin;
      const float depth = d.norm();
      if (carve_reach < depth)
        carve_from = origin + d.normalized() * (depth - carve_reach);
    }
    semsplit_.integrateHit(carve_from, endpoint, sem_probs, is_dynamic, prof);
    const auto t2 = walkNow();
    tsdf_ns_ += walkNs(t0, t1);
    sem_ns_  += walkNs(t1, t2);
  }

  /// No-return: semantic carve only; no TSDF update.
  void integrateMiss(const Eigen::Vector3f& origin,
                     const Eigen::Vector3f& endpoint,
                     const HitWeights*      prof = nullptr) {
    const auto t0 = walkNow();
    semsplit_.integrateMiss(origin, endpoint, prof);
    const auto t1 = walkNow();
    sem_ns_ += walkNs(t0, t1);
  }

  /// Per-frame decay of the transient (dynamic-class) substrate. Call once per
  /// integrated frame; see SemSplitMap::decayTransient.
  void decayTransient(float rate) { semsplit_.decayTransient(rate); }

  // -------------------------------------------------------------------
  // Per-scan carve batching (universal free-space path)
  // -------------------------------------------------------------------

  /// Open a carve frame on the semantic substrate: every carve (fused walker or
  /// non-fused integrateHit/Miss) is staged read-free until flushCarveFrame().
  /// Wrap a whole scan's rays in beginCarveFrame()/flushCarveFrame(). See
  /// SemSplitMap for the rationale (full-ray free-space, one write per voxel).
  /// Also opens the fine-band scan frame: gated hits are staged per region
  /// so flushCarveFrame can anchor-correct the whole scan before fusing.
  void beginCarveFrame() {
    semsplit_.beginCarveFrame();
    beginFineFrame();
  }

  /// Write all staged carves for the scan (one Beta update per unique voxel,
  /// block-ordered, occupied-wins). Timed into the same tsdf_ns_ bucket as the
  /// fused walk, so tsdfTimeUs() reflects total carve cost (walk staging +
  /// flush). Returns the number of voxels written (carve only — fine-band ray
  /// count is reported via fineLastFrameRays()).
  std::size_t flushCarveFrame() {
    const auto t0 = walkNow();
    const std::size_t n = semsplit_.flushCarveFrame();
    flushFineFrame();
    const auto t1 = walkNow();
    tsdf_ns_ += walkNs(t0, t1);
    return n;
  }

  // -------------------------------------------------------------------
  // Fine TSDF band — localized two-lattice refinement
  // -------------------------------------------------------------------

  bool fineEnabled() const noexcept { return fine_tsdf_ != nullptr; }
  uint8_t fineRatioLog2() const noexcept { return fine_ratio_log2_; }
  double fineResolution() const {
    return fine_tsdf_ ? fine_tsdf_->params().resolution : 0.0;
  }

  /// Register (or replace, keyed on id) a refinement cylinder. Hits inside
  /// `radius + fine_region_margin` (and the z band) start routing to the
  /// fine lattice immediately. No-op returning -1 when the fine band is off.
  int addRefinementRegion(const RefinementCylinder& cyl) {
    if (!fine_tsdf_) return -1;
    const int idx = fine_regions_.add(cyl, fine_region_margin_);
    if (static_cast<std::size_t>(idx) >= fine_staged_.size())
      fine_staged_.resize(fine_regions_.slotCount());
    return idx;
  }

  /// Unregister a region. Already-fused fine voxels stay in the lattice
  /// (the region gate is an integration-time policy, not storage).
  bool removeRefinementRegion(uint32_t id) {
    return fine_tsdf_ ? fine_regions_.remove(id) : false;
  }

  const RefinementRegions& refinementRegions() const { return fine_regions_; }

  /// Feed one raw sensor return to the fine band ONLY — no coarse-map write.
  /// This is the full-density path: nodes typically voxel-grid-downsample
  /// each scan before `integrateHit`, which caps what the fine lattice can
  /// see at one return per downsample cell. Routing every raw (deskewed)
  /// return here instead gives refinement regions the sensor's native point
  /// density while the coarse map keeps its downsampled diet. Same gate,
  /// staging, and per-scan anchor treatment as dispatcher-staged hits;
  /// out-of-region endpoints are a no-op after one O(1) hash lookup.
  void refineHit(const Eigen::Vector3f& origin, const Eigen::Vector3f& endpoint) {
    if (fine_tsdf_) stageFineHit(origin, endpoint);
  }

  TsdfMap&       fineTsdf()       { return *fine_tsdf_; }
  const TsdfMap& fineTsdf() const { return *fine_tsdf_; }

  const std::vector<CoordT>& drainTouchedFine() {
    static const std::vector<CoordT> kEmpty;
    return fine_tsdf_ ? fine_tsdf_->drainTouched() : kEmpty;
  }
  void clearTouchedFine() noexcept {
    if (fine_tsdf_) fine_tsdf_->clearTouched();
  }
  std::size_t fineVoxelCount() const {
    return fine_tsdf_ ? fine_tsdf_->voxelCount() : 0;
  }
  std::size_t fineGridBytes() const {
    return fine_tsdf_ ? fine_tsdf_->gridMemoryBytes() : 0;
  }

  /// Fine-band rays fused in the last flushed scan frame.
  std::size_t fineLastFrameRays() const noexcept { return fine_last_rays_; }
  /// Anchor shift magnitude applied in the last flushed frame (max over
  /// regions; 0 when no region had enough points or the anchor is off).
  float fineLastFrameShift() const noexcept { return fine_last_shift_; }
  /// Cumulative scans-with-region where the anchor fit fell back to
  /// odometry (too few points / rejected shift).
  std::size_t fineAnchorFallbacks() const noexcept { return fine_anchor_fallbacks_; }

  // -------------------------------------------------------------------
  // Per-call timing accumulators
  // -------------------------------------------------------------------

  /// Accumulated TSDF time. NOTE: on the fused walker (fused_walker=true, the
  /// default) this is the COMBINED TSDF+semantic integration time — the fused
  /// loop interleaves both substrates and is not separable without per-voxel
  /// clock overhead. Only the non-fused integrateHitSplit / integrateMiss paths
  /// attribute TSDF and semantic time to separate accumulators.
  ///
  /// Scope is the RAY WALKS PLUS THE CARVE FLUSH, and nothing else — in
  /// particular it excludes the caller's per-pixel/per-point preparation
  /// (deproject, label lookup, normals, deskew). Downstream `tsdf_ms` columns
  /// are quoted as walker-scope against SLIM-VDB's Integrate+Prune; do not
  /// widen this bracket without renaming the field. A once-per-scan bracket
  /// spanning beginCarveFrame→flushCarveFrame was tried and reverted for
  /// exactly that reason (see integrateHitFused).
  std::int64_t tsdfTimeUs()   const noexcept { return tsdf_ns_ / 1000; }
  /// Accumulated semantic-substrate time. On the fused walker this is 0 by
  /// design (the combined cost is reported under tsdfTimeUs()); it is non-zero
  /// only via integrateHitSplit (non-fused) and integrateMiss.
  std::int64_t semdirTimeUs() const noexcept { return sem_ns_ / 1000; }
  void         resetTiming()        noexcept { tsdf_ns_ = 0; sem_ns_ = 0; }

  // -------------------------------------------------------------------
  // Surface extraction
  // -------------------------------------------------------------------

  /// Triangle mesh from TSDF zero-crossing with per-triangle semantic labels.
  TriangleMesh extractMesh(float min_weight) const {
    auto geom = scovox::extractMesh(tsdf_.grid(), min_weight, resolution_);
    geom.tri_labels = scovox::labelMesh(geom, tsdf_.grid(),
                                        semsplit_.dirGrid(), semsplit_.params().alpha_0);
    return geom;
  }

  /// Voxel-centre point cloud with per-point semantic labels.
  std::pair<std::vector<Eigen::Vector3f>, std::vector<uint16_t>>
  extractPointCloud(float min_weight) const {
    auto positions = scovox::extractPointCloud(tsdf_.grid(), min_weight, resolution_);
    auto labels = scovox::labelPointCloud(positions, semsplit_.dirGrid(),
                                          semsplit_.params().alpha_0);
    return {positions, labels};
  }

  // -------------------------------------------------------------------
  // Wire-format support (drain-on-publish)
  // -------------------------------------------------------------------

  /// Drains return a reference into the owning grid's member scratch, valid
  /// until that stream's next drain (see TsdfMap::drainTouched).
  const std::vector<CoordT>& drainTouchedTsdf() { return tsdf_.drainTouched(); }

  /// SPLIT substrate: per-grid touched sets (split publish). Beta is full-ray;
  /// Dir is hit-sparse.
  const std::vector<CoordT>& drainTouchedBeta() { return semsplit_.drainTouchedBeta(); }
  const std::vector<CoordT>& drainTouchedDir()  { return semsplit_.drainTouchedDir(); }

  void clearTouchedTsdf()   noexcept { tsdf_.clearTouched(); }
  void clearTouchedBeta()   noexcept { semsplit_.clearTouchedBeta(); }
  void clearTouchedDir()    noexcept { semsplit_.clearTouchedDir(); }
  void clearTouchedSemDir() noexcept { semsplit_.clearTouched(); }

  // -------------------------------------------------------------------
  // Memory / diagnostics
  // -------------------------------------------------------------------

  std::size_t tsdfVoxelCount()   const { return tsdf_.voxelCount();      }
  std::size_t tsdfGridBytes()    const { return tsdf_.gridMemoryBytes(); }

  /// Voxel count reports the Dir (semantics) grid; bytes report Beta + Dir
  /// combined, so existing memlog call sites stay meaningful.
  std::size_t semdirVoxelCount() const { return semsplit_.dirVoxelCount(); }
  std::size_t semdirGridBytes()  const {
    return semsplit_.betaGridMemoryBytes() + semsplit_.dirGridMemoryBytes();
  }

  // SPLIT per-grid accounting (for memlog / parity reporting).
  std::size_t betaVoxelCount() const { return semsplit_.betaVoxelCount(); }
  std::size_t dirVoxelCount()  const { return semsplit_.dirVoxelCount();  }
  std::size_t betaGridBytes()  const { return semsplit_.betaGridMemoryBytes(); }
  std::size_t dirGridBytes()   const { return semsplit_.dirGridMemoryBytes();  }

  // -------------------------------------------------------------------
  // Direct grid / substrate access
  // -------------------------------------------------------------------

  TsdfMap&         tsdf()         { return tsdf_;   }
  const TsdfMap&   tsdf()   const { return tsdf_;   }

  SemSplitMap&       semsplit()       { return semsplit_; }
  const SemSplitMap& semsplit() const { return semsplit_; }

  double resolution() const { return resolution_; }

  /// Reads back Params::far_voxel_fast_paths. The differential tests assert on
  /// it so that dropping the flag from either gate's conjunction turns them
  /// red: without the check they would silently become fast-vs-fast and pass.
  bool farVoxelFastPaths() const noexcept { return far_voxel_fast_paths_; }

  /// Voxels each far-voxel fast path has removed from the exact float body
  /// since construction. Zero whenever far_voxel_fast_paths is false, and zero
  /// on any config that disarms the paths. The differential tests read these to
  /// prove the shortcut actually EXECUTED: identity alone is the absence of a
  /// difference, which a fast path that never armed also produces.
  std::uint64_t farSkippedVoxels() const noexcept { return far_skipped_voxels_; }
  std::uint64_t farCarvedVoxels()  const noexcept { return far_carved_voxels_; }
  /// Voxels that ran the full float body (vc/dist/proj + the gates below it),
  /// as opposed to leaving through one of the far-voxel integer paths above.
  /// Fused walker only; the split walker never runs this body.
  std::uint64_t exactBodyVoxels()  const noexcept { return exact_body_voxels_; }
  /// Split-walker walk lengths, one counter per DDA, so the two structures can
  /// be compared per voxel rather than per ray.
  std::uint64_t carveWalkVoxels()  const noexcept { return semsplit_.carveVoxels(); }
  std::uint64_t bandWalkVoxels()   const noexcept { return tsdf_.bandVoxels(); }

 private:
  // -------------------------------------------------------------------
  // Fine-band internals
  // -------------------------------------------------------------------

  struct FineStagedHit {
    Eigen::Vector3f origin;
    Eigen::Vector3f endpoint;
  };

  void beginFineFrame() {
    if (!fine_tsdf_) return;
    fine_frame_open_ = true;
    if (fine_staged_.size() < fine_regions_.slotCount())
      fine_staged_.resize(fine_regions_.slotCount());
    for (auto& v : fine_staged_) v.clear();
  }

  /// Gate + stage one hit for the fine band. Inside an open scan frame the
  /// hit is buffered per region for the anchor-corrected flush; outside a
  /// frame (direct integrateHit callers, e.g. unit tests without the carve
  /// bracket) it fuses immediately, uncorrected — mirroring SemSplitMap's
  /// immediate-vs-batched carve semantics.
  void stageFineHit(const Eigen::Vector3f& origin,
                    const Eigen::Vector3f& endpoint) {
    const int idx =
        fine_regions_.lookup(endpoint.x(), endpoint.y(), endpoint.z());
    if (idx < 0) return;
    if (fine_frame_open_ && static_cast<std::size_t>(idx) < fine_staged_.size()) {
      fine_staged_[static_cast<std::size_t>(idx)].push_back({origin, endpoint});
    } else {
      fine_tsdf_->integrateRay(origin, endpoint);
    }
  }

  /// Per-region anchor fit + band fusion of all staged hits. The whole
  /// scan's in-region rays are translated by the fitted Δ (a rigid shift of
  /// the sensor pose in the horizontal plane) so the fusion input aligns
  /// with the region's canonical cylinder — drift is absorbed at the door,
  /// before the irreversible Curless–Levoy average. Fit failure → Δ = 0.
  std::size_t flushFineFrame() {
    fine_frame_open_ = false;
    if (!fine_tsdf_) return 0;
    fine_last_rays_  = 0;
    fine_last_shift_ = 0.f;
    for (std::size_t slot = 0; slot < fine_staged_.size(); ++slot) {
      auto& hits = fine_staged_[slot];
      if (hits.empty()) continue;
      if (!fine_regions_.slotActive(static_cast<int>(slot))) {
        hits.clear();  // region removed mid-frame
        continue;
      }
      Eigen::Vector3f shift = Eigen::Vector3f::Zero();
      if (fine_anchor_enable_) {
        const auto& cyl = fine_regions_.cylinder(static_cast<int>(slot));
        std::vector<Eigen::Vector2f> xy;
        xy.reserve(hits.size());
        for (const auto& hh : hits)
          xy.emplace_back(hh.endpoint.x(), hh.endpoint.y());
        // Align the scan TO the model: points sit at p + Δ, so the fitted
        // Δ is applied directly to the staged rays.
        const auto d = fitCylinderAnchorShift(
            xy, Eigen::Vector2f(cyl.cx, cyl.cy), cyl.radius,
            fine_anchor_params_);
        if (d) {
          shift.x() = d->x();
          shift.y() = d->y();
          fine_last_shift_ = std::max(fine_last_shift_, d->norm());
        } else {
          ++fine_anchor_fallbacks_;
        }
      }
      for (const auto& hh : hits)
        fine_tsdf_->integrateRay(hh.origin + shift, hh.endpoint + shift);
      fine_last_rays_ += hits.size();
      hits.clear();
    }
    return fine_last_rays_;
  }

  /// Per-voxel semantic carve dispatch (SPLIT substrate). `prof` carries the
  /// per-source w_free (null => global params_).
  bool semCarve(const CoordT& c, const HitWeights* prof = nullptr) {
    return semsplit_.applyCarveUpdate(c, prof);
  }
  /// Per-voxel semantic hit dispatch (SPLIT substrate). `is_dynamic` routes the
  /// endpoint to the transient grids (see SemSplitMap::applyHitUpdate). `prof`
  /// carries the per-source w_occ/kappa0/min_p_occ (null => global params_).
  void semHit(const CoordT& c, const SemObs& obs,
              bool is_dynamic, const HitWeights* prof = nullptr) {
    semsplit_.applyHitUpdate(c, obs, is_dynamic, prof);
  }
  void semBand(const CoordT& c, const SemObs& obs,
               const HitWeights* prof = nullptr) {
    semsplit_.applyBandSemantic(c, obs, prof);
  }

  TsdfMap     tsdf_;       ///< TSDF surface (band-only)
  SemSplitMap semsplit_;   ///< Split Beta/Dir semantic substrate
  double      resolution_;
  bool        fused_walker_;
  bool        tsdf_enabled_;
  bool        far_voxel_fast_paths_;
  /// Cached from semsplit_.params() AFTER sanitise(), so a config that sets
  /// both band and spread reads 0 here and the walker's band branch stays cold.
  /// Declared after semsplit_ so the ctor's member-init order is valid.
  float       sem_band_;

  // Fine TSDF band state (null / empty when fine_ratio_log2 == 0).
  std::unique_ptr<TsdfMap>    fine_tsdf_;
  RefinementRegions           fine_regions_;
  std::vector<std::vector<FineStagedHit>> fine_staged_;  ///< per region slot
  uint8_t         fine_ratio_log2_;
  float           fine_region_margin_;
  bool            fine_anchor_enable_;
  AnchorFitParams fine_anchor_params_;
  bool            fine_frame_open_       = false;
  std::size_t     fine_last_rays_        = 0;
  float           fine_last_shift_       = 0.f;
  std::size_t     fine_anchor_fallbacks_ = 0;

  std::int64_t tsdf_ns_ = 0;
  std::int64_t sem_ns_  = 0;

  /// Voxels each far-voxel fast path has actually removed from the exact float
  /// body, cumulative since construction. They exist because bit identity is
  /// the ABSENCE of a difference: with far_thr mis-sized so that no voxel ever
  /// qualified, every differential test would still pass green while the
  /// shortcuts did nothing at all. Plain counters, like tsdf_ns_ above — one
  /// integrating thread per map.
  std::uint64_t far_skipped_voxels_ = 0;
  std::uint64_t far_carved_voxels_  = 0;
  std::uint64_t exact_body_voxels_  = 0;
};

}  // namespace scovox
