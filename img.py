import json
from dataclasses import dataclass, field

import cv2
import numpy as np

image_path = "Lane_Image.jpg"


# ---------------------------------------------------------------------------
# Data structures (per improvements.md "Suggested Data Structures")
# ---------------------------------------------------------------------------

@dataclass
class Feature:
    """A single observation. Perception stops here -- it never decides
    what the vehicle should do with a feature (improvements.md #9)."""
    id: str
    type: str
    geometry: dict
    confidence: float


@dataclass
class Trajectory:
    """One candidate path the vehicle could follow. `confidence` is this
    frame's evidence; `belief` is the persistent, cross-frame accumulated
    belief that competing trajectories are actually compared on."""
    id: str
    source_features: list
    polyline: list                       # [(x, y), (x, y)] from near (vehicle) to far
    confidence: float = 0.0
    belief: float = 0.0
    log_score: float = 0.0
    belief_history: list = field(default_factory=list)


@dataclass
class PlannerState:
    """Persists across frames. Pass the object returned by `run_frame` back
    into the next call to get real temporal behavior; a fresh PlannerState()
    starts every belief uninformed."""
    trajectories: dict = field(default_factory=dict)   # id -> Trajectory
    active_trajectory_id: str = None
    previous_heading_deg: float = None
    previous_offset_m: float = None
    tracked_features: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Perception: feature detection only. No path decisions happen here.
# ---------------------------------------------------------------------------

def _adaptive_white_mask(img, calib_row_frac=0.5, percentile=98.5, v_floor=60, v_ceiling=200, s_max=60):
    """
    HSV threshold for white lane paint, with the brightness floor calibrated
    from THIS image's own histogram instead of a fixed value (a fixed cutoff
    like V>=170 can match zero pixels on a genuinely dark frame). Calibration
    is measured over the bottom `calib_row_frac` of the frame -- a generic
    "road is roughly in the lower part of a forward dashcam frame" fact that
    holds regardless of where the lane lines themselves sit left-to-right.
    """
    h = img.shape[0]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    calib_top = int((1 - calib_row_frac) * h)
    v_calib = hsv[calib_top:, :, 2]
    v_thresh = int(np.clip(np.percentile(v_calib, percentile), v_floor, v_ceiling))
    lower = np.array([0, 0, v_thresh], dtype=np.uint8)
    upper = np.array([180, s_max, 255], dtype=np.uint8)
    return cv2.inRange(hsv, lower, upper)


def _estimate_road_top(mask, min_row_frac=0.02, sustained_frac=0.05):
    """
    Finds where the plausible road region ends, purely from this mask's own
    row-density profile -- no fixed ROI fraction of image height. Scans
    upward from the bottom of the frame and stops at the first sustained
    run of near-empty rows (transition into sky/treeline/background).
    """
    h, w = mask.shape
    row_counts = (mask > 0).sum(axis=1)
    if row_counts.max() == 0:
        return h // 2
    threshold = max(1, int(min_row_frac * w))
    sustained = max(1, int(sustained_frac * h))
    run = 0
    for y in range(h - 1, -1, -1):
        if row_counts[y] < threshold:
            run += 1
            if run >= sustained:
                return min(y + run, h - 1)
        else:
            run = 0
    return 0


def _classify_segments(lines, w, flat_slope_floor=0.08):
    """
    Buckets raw Hough segments into left/right point clouds by POSITION
    (which half of the frame the segment sits in), not slope sign -- a real
    lane segment can be shallow enough to fall on the wrong side of an
    arbitrary slope cutoff. Only genuinely flat segments are dropped as
    noise (distant horizon/curb edges).
    """
    left_pts, right_pts, segments = [], [], []
    if lines is None:
        return left_pts, right_pts, segments
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        dx, dy = x2 - x1, y2 - y1
        if dy == 0:
            continue
        if dx != 0 and abs(dy / dx) < flat_slope_floor:
            continue
        side = left_pts if (x1 + x2) / 2 < w / 2 else right_pts
        side.extend([(x1, y1), (x2, y2)])
        segments.append((int(x1), int(y1), int(x2), int(y2)))
    return left_pts, right_pts, segments


def _fit_line(pts, y_bottom, zone_height, w, min_span_frac=0.25):
    """
    Fits x = f(y) using only the points found for this side, reporting the
    line over its own supported y-range, extended toward y_bottom but
    clipped to wherever it exits [0, w] -- a shallow line can legitimately
    leave the frame sideways before reaching the bottom row. Returns None
    if the points don't cover enough of the candidate zone to be trustworthy
    (guards against extrapolating a short sliver a long way).
    """
    if len(pts) < 2:
        return None
    pts = np.array(pts, dtype=np.float64)
    y_min, y_max = pts[:, 1].min(), pts[:, 1].max()
    coverage = (y_max - y_min) / zone_height
    if coverage < min_span_frac:
        return None
    poly = np.polyfit(pts[:, 1], pts[:, 0], 1)
    m, b = poly
    y_bottom_clipped = y_bottom
    if m != 0:
        exit_ys = [(0 - b) / m, (w - b) / m]
        exit_ys = [y for y in exit_ys if y_min < y <= y_bottom]
        if exit_ys:
            y_bottom_clipped = min(exit_ys)
    density = min(len(pts) / 20.0, 1.0)
    confidence = float(np.clip(0.7 * coverage + 0.3 * density, 0.0, 1.0))
    return {
        "poly": poly,
        "y_top": float(y_min),
        "x_top": float(np.polyval(poly, y_min)),
        "y_bottom": float(y_bottom_clipped),
        "x_bottom": float(np.clip(np.polyval(poly, y_bottom_clipped), 0, w)),
        "confidence": confidence,
    }


def _cluster_by_value(values, gap):
    """Splits sorted 1D values into groups wherever a consecutive gap exceeds `gap`."""
    order = np.argsort(values)
    clusters = [[order[0]]]
    for idx in order[1:]:
        if values[idx] - values[clusters[-1][-1]] > gap:
            clusters.append([idx])
        else:
            clusters[-1].append(idx)
    return clusters


def _detect_fork(segments, zone_top, zone_bottom, anchor_xy, slope_gap=0.5):
    """
    Beyond the point where both lane lines still have direct support, looks
    at whichever Hough segments remain in that band and checks whether they
    split into distinct slope groups -- each group is a candidate road
    continuation, projected from the anchor point, with a confidence equal
    to its share of segment length ("votes") in that band.
    """
    zone_segs = [s for s in segments if zone_top <= (s[1] + s[3]) / 2 <= zone_bottom]
    if not zone_segs:
        return []

    dxdy, weights = [], []
    for x1, y1, x2, y2 in zone_segs:
        dy = y2 - y1
        slope = (x2 - x1) / dy if dy != 0 else 0.0
        dxdy.append(np.clip(slope, -10, 10))
        weights.append(np.hypot(x2 - x1, y2 - y1))
    dxdy = np.array(dxdy)
    weights = np.array(weights)

    clusters = _cluster_by_value(dxdy, slope_gap)
    total_weight = weights.sum()
    ax, ay = anchor_xy
    candidates = []
    for cluster in clusters:
        w_sum = weights[cluster].sum()
        mean_slope = np.average(dxdy[cluster], weights=weights[cluster])
        x_at_zone_top = ax + mean_slope * (zone_top - ay)
        candidates.append({
            "confidence": float(w_sum / total_weight),
            "slope": float(mean_slope),
            "point": (float(x_at_zone_top), float(zone_top)),
        })
    candidates.sort(key=lambda c: -c["confidence"])
    return candidates


def _detect_orange_candidate(img, min_area=40, min_aspect=2.5, hue_lo=25, hue_hi=160, s_floor=25, v_floor=30):
    """
    Looks for a non-white (orange/red) painted marking anywhere in frame --
    e.g. a curb stripe. Hue alone isn't enough: sodium-vapor streetlights
    cast the same orange tint over tree foliage as over real paint, so
    connected components are filtered by SHAPE (elongated stripes vs. round
    canopy blobs) rather than by a hand-picked region.

    This function only reports what it sees (a line-like colored feature and
    a detection confidence) -- it does NOT classify it as boundary or path.
    That decision has been removed entirely per improvements.md #2: instead
    of asking "is this a path", the planner asks "if I generated a
    trajectory from this, would the evidence support following it".
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    H, S, V = cv2.split(hsv)
    hue_mask = (H <= hue_lo) | (H >= hue_hi)
    color_mask = (hue_mask & (S > s_floor) & (V > v_floor)).astype(np.uint8) * 255

    n, labels, stats, _ = cv2.connectedComponentsWithStats(color_mask, connectivity=8)
    keep = np.zeros_like(color_mask)
    for i in range(1, n):
        x, y, ww, hh, area = stats[i]
        if area >= min_area and ww / max(hh, 1) >= min_aspect:
            keep[labels == i] = 255

    ys, xs = np.where(keep > 0)
    if len(xs) < 2 or (xs.max() - xs.min()) < 20:
        return None
    poly = np.polyfit(xs, ys, 1)  # y = f(x): this kind of feature runs closer to horizontal
    x_min, x_max = int(xs.min()), int(xs.max())

    w = img.shape[1]
    coverage = (x_max - x_min) / w
    density = min(len(xs) / 300.0, 1.0)
    confidence = float(np.clip(0.6 * coverage + 0.4 * density, 0.0, 1.0))
    return {
        "poly": poly,
        "point_left": (float(x_min), float(np.polyval(poly, x_min))),
        "point_right": (float(x_max), float(np.polyval(poly, x_max))),
        "num_points": int(len(xs)),
        "confidence": confidence,
    }


def perceive(img):
    """
    Perception layer (improvements.md #9): produces Feature observations
    only. Every feature is reported on equal footing -- nothing here is
    tagged "primary" or "secondary", and nothing here decides a path.
    """
    h, w = img.shape[:2]
    features = []
    debug = img.copy()

    white_mask = _adaptive_white_mask(img)
    road_top = _estimate_road_top(white_mask)
    band_mask = np.zeros_like(white_mask)
    band_mask[road_top:h, :] = 255
    masked = cv2.bitwise_and(white_mask, band_mask)
    blurred = cv2.GaussianBlur(masked, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    lines = cv2.HoughLinesP(edges, rho=2, theta=np.pi / 180, threshold=40,
                             minLineLength=40, maxLineGap=100)
    left_pts, right_pts, segments = _classify_segments(lines, w)

    zone_height = h - road_top
    left_line = _fit_line(left_pts, h, zone_height, w)
    right_line = _fit_line(right_pts, h, zone_height, w)

    for line, side in ((left_line, "left"), (right_line, "right")):
        if line:
            features.append(Feature(id=f"white_lane_{side}", type="white_lane",
                                     geometry=line, confidence=line["confidence"]))
            cv2.line(debug, (int(line["x_top"]), int(line["y_top"])),
                      (int(line["x_bottom"]), int(line["y_bottom"])), (0, 255, 0), 4)

    mid_top = mid_bottom = None
    meters_per_px = None
    if left_line and right_line:
        y_common_top = max(left_line["y_top"], right_line["y_top"])
        y_common_bottom = min(left_line["y_bottom"], right_line["y_bottom"])
        mid_bottom = (
            float(np.clip((np.polyval(left_line["poly"], y_common_bottom) +
                            np.polyval(right_line["poly"], y_common_bottom)) / 2, 0, w)),
            y_common_bottom,
        )
        mid_top = (
            float((np.polyval(left_line["poly"], y_common_top) +
                   np.polyval(right_line["poly"], y_common_top)) / 2),
            y_common_top,
        )
        lane_width_px = (np.polyval(right_line["poly"], y_common_bottom) -
                          np.polyval(left_line["poly"], y_common_bottom))
        if lane_width_px > 0:
            meters_per_px = 1.5 / lane_width_px  # known real-world lane width, the scale reference

        fork = _detect_fork(segments, road_top, y_common_top, mid_top)
        for i, cand in enumerate(fork):
            features.append(Feature(id=f"fork_{i}", type="fork_segment",
                                     geometry={"anchor": mid_top, **cand}, confidence=cand["confidence"]))

    orange = _detect_orange_candidate(img)
    if orange is not None:
        features.append(Feature(id="orange_marking", type="orange_marking",
                                 geometry=orange, confidence=orange["confidence"]))
        cv2.line(debug, (int(orange["point_left"][0]), int(orange["point_left"][1])),
                  (int(orange["point_right"][0]), int(orange["point_right"][1])), (0, 140, 255), 2)

    ctx = {"w": w, "h": h, "mid_top": mid_top, "mid_bottom": mid_bottom, "meters_per_px": meters_per_px}
    return features, debug, ctx


# ---------------------------------------------------------------------------
# Planning: trajectory generation, scoring, temporal belief, selection.
# Perception never appears again below this line except as read-only input.
# ---------------------------------------------------------------------------

def _polyline_heading_deg(polyline):
    """Angle from vertical of a 2-point polyline: + = bends right, - = bends left."""
    (x0, y0), (x1, y1) = polyline[0], polyline[-1]
    dx, dy = x1 - x0, y0 - y1
    return float(np.degrees(np.arctan2(dx, dy))) if dy > 0 else 0.0


def _feature_angle_from_vertical_deg(feature):
    """
    Common geometric yardstick across feature types, independent of which
    axis each one was fit against: degrees from vertical, where 0 deg means
    "recedes straight into the distance like a real lane line" and 90 deg
    means "flat/perpendicular to the direction of travel, like a static
    curb". Returns None for features with no fitted line (e.g. none yet).
    """
    if feature.type == "white_lane":
        return float(np.degrees(np.arctan(feature.geometry["poly"][0])))  # x = f(y): dx/dy slope
    if feature.type == "orange_marking":
        return 90.0 - float(np.degrees(np.arctan(feature.geometry["poly"][0])))  # y = f(x): dy/dx slope
    if feature.type == "fork_segment":
        return float(np.degrees(np.arctan(feature.geometry["slope"])))
    return None


def _geometry_score(traj, by_id, reference_angle_deg, sigma_deg=25.0):
    """
    Geometry-plausibility component of trajectory confidence
    (improvements.md #4): does this trajectory's SOURCE FEATURE look like a
    real receding path (its own angle from vertical close to the empirical
    angle measured from this frame's actual white lane lines), or does it
    look like a static object oriented across the direction of travel? This
    is independent of the feature's raw detection confidence -- a feature
    can be detected with high confidence (lots of clean pixels) while still
    being a poor candidate to steer toward, which is exactly what a wide,
    nearly-flat curb stripe is.

    Falls back to a neutral 1.0 when there's no reference (no white lines
    detected this frame) or the trajectory isn't derived from an angled
    feature (e.g. the synthetic "continue previous heading" hypothesis) --
    nothing here should penalize a trajectory for a check that can't be run.
    """
    if reference_angle_deg is None or not traj.source_features:
        return 1.0
    angles = [abs(_feature_angle_from_vertical_deg(by_id[fid])) for fid in traj.source_features
              if fid in by_id and _feature_angle_from_vertical_deg(by_id[fid]) is not None]
    if not angles:
        return 1.0
    mean_angle = float(np.mean(angles))
    return float(np.exp(-0.5 * ((mean_angle - reference_angle_deg) / sigma_deg) ** 2))


def _make_trajectory(tid, source_features, polyline, confidence):
    return Trajectory(id=tid, source_features=source_features,
                       polyline=[(float(p[0]), float(p[1])) for p in polyline],
                       confidence=float(confidence))


def generate_trajectories(features, ctx, state):
    """
    Trajectory hypothesis generation (improvements.md #2/#3): every feature
    proposes a candidate trajectory instead of being classified as "the"
    path. No feature is automatically dominant -- a white-lane pair and a
    single orange marking both just produce a proposal to be scored.
    """
    w, h = ctx["w"], ctx["h"]
    vehicle_point = (w / 2.0, float(h))
    by_id = {f.id: f for f in features}
    proposals = {}

    left, right = by_id.get("white_lane_left"), by_id.get("white_lane_right")
    if left and right and ctx["mid_top"] and ctx["mid_bottom"]:
        proposals["white_center"] = _make_trajectory(
            "white_center", ["white_lane_left", "white_lane_right"],
            [ctx["mid_bottom"], ctx["mid_top"]], min(left.confidence, right.confidence))

    orange = by_id.get("orange_marking")
    if orange:
        # Aim toward the marking's own location rather than first deciding
        # whether it "is" a path -- the resulting trajectory's plausibility
        # is judged by its score, not by a pre-classification.
        gx = (orange.geometry["point_left"][0] + orange.geometry["point_right"][0]) / 2
        gy = (orange.geometry["point_left"][1] + orange.geometry["point_right"][1]) / 2
        proposals["orange_guided"] = _make_trajectory(
            "orange_guided", ["orange_marking"], [vehicle_point, (gx, gy)], orange.confidence)

    for f in features:
        if f.type == "fork_segment":
            proposals[f.id] = _make_trajectory(
                f.id, [f.id], [f.geometry["anchor"], f.geometry["point"]], f.confidence)

    # Temporal inertia hypothesis: continue the previously-selected
    # trajectory's heading even with no fresh geometry this frame
    # (improvements.md #7). Always available once something has been
    # selected once, so the vehicle has a plausible fallback the moment
    # every other detector goes quiet.
    prev_id = state.active_trajectory_id
    if prev_id and prev_id in state.trajectories:
        prev_heading = _polyline_heading_deg(state.trajectories[prev_id].polyline)
        lookahead = 0.3 * h
        far_point = (vehicle_point[0] + np.tan(np.radians(prev_heading)) * lookahead,
                     vehicle_point[1] - lookahead)
        proposals["continue_previous"] = _make_trajectory(
            "continue_previous", [prev_id], [vehicle_point, far_point], 0.5)

    return proposals


def score_trajectories(proposals, features, state, heading_sigma_deg=20.0):
    """
    Trajectory confidence (improvements.md #4) combines three independent
    factors -- detection confidence, a geometry score, and temporal
    (heading) consistency -- rather than trusting raw feature-detection
    confidence alone. That last point matters concretely: a wide, clearly-
    visible curb stripe can score very high on pixel coverage/density (it's
    "detected" with high confidence) while still being a bad trajectory to
    steer toward, because it doesn't recede into the distance the way an
    actual lane line does. The geometry score is what catches that case.
    """
    by_id = {f.id: f for f in features}
    white_angles = [abs(_feature_angle_from_vertical_deg(f)) for f in features if f.type == "white_lane"]
    reference_angle_deg = float(np.mean(white_angles)) if white_angles else None

    for traj in proposals.values():
        heading = _polyline_heading_deg(traj.polyline)
        if state.previous_heading_deg is None:
            consistency = 1.0  # no history yet: no penalty
        else:
            consistency = float(np.exp(-0.5 * ((heading - state.previous_heading_deg) / heading_sigma_deg) ** 2))
        geometry = _geometry_score(traj, by_id, reference_angle_deg)
        traj.confidence = float(np.clip(traj.confidence * consistency * geometry, 1e-3, 1.0))
    return proposals


def update_beliefs(proposals, state, decay=0.85, evidence_floor=1e-3, history_len=50):
    """
    Temporal belief update (improvements.md #5/#6): every proposed
    trajectory's belief persists and evolves across frames rather than
    being replaced from scratch each frame, via an exponentially decayed
    log-score accumulator renormalized by softmax:

        log_score_i(t) = decay * log_score_i(t-1) + log(evidence_i(t))
        belief_i(t)    = softmax(log_score)_i over all currently proposed i

    Pure (undecayed) accumulation would make an early lead nearly
    impossible to overturn; `decay` lets recent evidence actually shift the
    outcome over ~10-20 frames -- matching the worked example in
    improvements.md (Path A 0.92 -> 0.28 as Path B's support accumulates) --
    while still smoothing out single-frame noise so one fluky detection
    doesn't cause an instant switch.
    """
    for tid, traj in proposals.items():
        prior_log_score = state.trajectories[tid].log_score if tid in state.trajectories else 0.0
        traj.log_score = decay * prior_log_score + float(np.log(max(traj.confidence, evidence_floor)))

    if proposals:
        ids = list(proposals.keys())
        scores = np.array([proposals[i].log_score for i in ids])
        weights = np.exp(scores - scores.max())
        weights /= weights.sum()
        for tid, belief in zip(ids, weights):
            traj = proposals[tid]
            traj.belief = float(belief)
            prior_history = state.trajectories[tid].belief_history if tid in state.trajectories else []
            traj.belief_history = (prior_history + [traj.belief])[-history_len:]

    state.trajectories = proposals
    return state


def select_trajectory(state):
    """
    Trajectory selection (improvements.md #8): pick whichever trajectory
    currently has the strongest accumulated belief. No hard switching
    threshold -- smoothness comes from the decay+softmax belief update
    above, not from a rule at this step.
    """
    if not state.trajectories:
        state.active_trajectory_id = None
        return state
    best_id = max(state.trajectories, key=lambda k: state.trajectories[k].belief)
    state.active_trajectory_id = best_id
    state.previous_heading_deg = _polyline_heading_deg(state.trajectories[best_id].polyline)
    return state


def _draw_trajectories(img, state):
    """Every candidate is drawn (thickness scaled by belief); the active
    one is highlighted in blue. No text -- see build_payload for numbers."""
    for tid, traj in state.trajectories.items():
        p0 = (int(traj.polyline[0][0]), int(traj.polyline[0][1]))
        p1 = (int(traj.polyline[-1][0]), int(traj.polyline[-1][1]))
        if tid == state.active_trajectory_id:
            cv2.line(img, p0, p1, (255, 0, 0), 3)
        else:
            thickness = 1 + int(round(traj.belief * 4))
            cv2.line(img, p0, p1, (180, 180, 180), thickness)


def build_payload(features, state, ctx):
    """
    Structured, JSON-serializable output. Perception (`features`) and
    planning (`trajectories`/`active_trajectory_id`) are reported as
    distinct sections (improvements.md #9) -- a downstream controller only
    needs `active_trajectory_id` + its offset/heading, but every competing
    hypothesis and its belief is available for debugging/tuning.
    """
    active = state.trajectories.get(state.active_trajectory_id) if state.active_trajectory_id else None
    offset_m = None
    if active is not None and ctx.get("meters_per_px") is not None:
        offset_px = ctx["w"] / 2.0 - active.polyline[0][0]
        offset_m = offset_px * ctx["meters_per_px"]

    return {
        "features": [
            {"id": f.id, "type": f.type, "confidence": f.confidence} for f in features
        ],
        "trajectories": [
            {
                "id": t.id,
                "source_features": t.source_features,
                "polyline": [list(p) for p in t.polyline],
                "confidence": t.confidence,
                "belief": t.belief,
                "heading_deg": _polyline_heading_deg(t.polyline),
            }
            for t in state.trajectories.values()
        ],
        "active_trajectory_id": state.active_trajectory_id,
        "active_trajectory_offset_m": offset_m,
        "active_trajectory_heading_deg": _polyline_heading_deg(active.polyline) if active else None,
    }


def publish(payload, out_path="output.json"):
    """
    Emits the planning result. A local JSON file for now; swap this
    function's body for an MQTT/ZMQ publish call later without touching any
    perception/planning logic above -- callers only ever hand it `payload`,
    a plain JSON-serializable dict.
    """
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)


def run_frame(image_path, state=None, lane_width_m=1.5):
    """
    One full cycle: perceive -> generate trajectories -> score -> update
    beliefs -> select. Pass the returned `state` into the next call to get
    real temporal behavior across a video stream; `state=None` starts a
    fresh, uninformed PlannerState. This repo only has one static reference
    frame, so `__main__` below only ever makes one such call -- the
    mechanism is written to be called repeatedly by a caller with an actual
    frame sequence.
    """
    if state is None:
        state = PlannerState()
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    features, debug_img, ctx = perceive(img)
    state.tracked_features = {f.id: f for f in features}

    proposals = generate_trajectories(features, ctx, state)
    proposals = score_trajectories(proposals, features, state)
    state = update_beliefs(proposals, state)
    state = select_trajectory(state)

    _draw_trajectories(debug_img, state)
    payload = build_payload(features, state, ctx)
    return debug_img, state, payload


if __name__ == "__main__":
    result, planner_state, payload = run_frame(image_path)
    cv2.imwrite("output.jpg", result)  # reference/debug image only

    publish(payload, "output.json")
    print(json.dumps(payload, indent=2))
