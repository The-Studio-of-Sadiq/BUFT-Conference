"""Discrete-event simulator, exogenous CRN streams, and dispatching policies (Section 7 & Appendices A-B)."""

from __future__ import annotations

import heapq
import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

from config import (
    AMR_SPEED_MPS,
    BUNDLE_SIZE,
    COST_INV_WEIGHT,
    DELAY_EXP_MEAN_S,
    DISPATCH_POLL_INTERVAL_S,
    ELIGIBILITY_MAX_INV,
    INITIAL_STOCK_MAX,
    INITIAL_STOCK_MIN,
    LOAD_TIME_S,
    MIX_LEVELS,
    NUM_WORKSTATIONS,
    PRECISION_THRESHOLD_INV,
    REACTIVE_TRIGGER_INV,
    RECENT_CT_WINDOW,
    ROLLOUT_WAIT_CV,
    SHIFT_LENGTH_S,
    STATE_LOG_INTERVAL_S,
    STATE_LOG_MAX_INV,
    STYLE_CV,
    STYLE_MEAN_CT_S,
    TRAVEL_NOISE_CV,
    TRIP_RATIO_ALPHA,
    UNLOAD_TIME_S,
    WORKSTATION_DISTANCES_M,
)


def lognormal_mu_sigma(mean: float, cv: float) -> Tuple[float, float]:
    """Convert positive mean and CV to underlying normal (mu, sigma) parameters."""
    if mean <= 0.0:
        raise ValueError(f"mean must be positive, got {mean}")
    if cv <= 0.0:
        return math.log(mean), 0.0
    sigma2 = math.log(1.0 + cv * cv)
    sigma = math.sqrt(sigma2)
    mu = math.log(mean) - 0.5 * sigma2
    return mu, sigma


def draw_lognormal(rng: np.random.Generator, mean: float, cv: float) -> float:
    """Draw a log-normal variate with exact specified mean and coefficient of variation."""
    if cv <= 0.0:
        return float(mean)
    mu, sigma = lognormal_mu_sigma(mean, cv)
    return float(math.exp(mu + sigma * rng.standard_normal()))


@dataclass(frozen=True)
class PolicyConfig:
    """Configuration for a dispatching policy."""

    policy_type: str  # "null", "M1", "M2", "M3", "M4a", "M4b", "M4c"
    reorder_point: int = 8  # M1 Kanban R
    slack_margin_s: float = 300.0  # M3 TTS m
    tau: float = 0.05  # M4 risk threshold
    lookahead_s: float = 180.0  # M4 look-ahead Lambda
    kappa: float = 0.0  # M4c epistemic uncertainty weight


@dataclass
class ExogenousStreams:
    """Pre-generated common random numbers for one (mix_level, p_d, seed) replication."""

    seed: int
    mix_level: str
    p_d: float
    initial_stocks: Tuple[int, ...]
    style_timelines: Tuple[List[Tuple[float, int]], ...]
    piece_std_normals: Tuple[np.ndarray, ...]
    outbound_factors: np.ndarray
    return_factors: np.ndarray
    delay_flags: np.ndarray
    delay_durations_s: np.ndarray


def generate_exogenous_streams(
    seed: int,
    mix_level: str,
    p_d: float,
    max_pieces_per_station: int = 2000,
    max_trips: int = 1200,
) -> ExogenousStreams:
    """Generate deterministic common random numbers independent of policy and fleet size."""
    if mix_level not in MIX_LEVELS:
        raise ValueError(f"Unknown mix_level={mix_level!r}")
    mix = MIX_LEVELS[mix_level]
    rng = np.random.default_rng(seed)

    initial_stocks = tuple(
        int(x) for x in rng.integers(INITIAL_STOCK_MIN, INITIAL_STOCK_MAX + 1, size=NUM_WORKSTATIONS)
    )

    style_timelines: List[List[Tuple[float, int]]] = []
    for _ in range(NUM_WORKSTATIONS):
        init_style = int(rng.choice(mix.allowed_styles))
        timeline: List[Tuple[float, int]] = [(0.0, init_style)]
        if mix.mean_change_interval_s is not None and len(mix.allowed_styles) > 1:
            t_cur = 0.0
            horizon = SHIFT_LENGTH_S + 7200.0
            while t_cur < horizon:
                dt = float(rng.exponential(mix.mean_change_interval_s))
                t_cur += dt
                if t_cur >= horizon:
                    break
                new_style = int(rng.choice(mix.allowed_styles))
                timeline.append((t_cur, new_style))
        style_timelines.append(timeline)

    piece_std_normals = tuple(
        rng.standard_normal(max_pieces_per_station) for _ in range(NUM_WORKSTATIONS)
    )

    mu_t, sig_t = lognormal_mu_sigma(1.0, TRAVEL_NOISE_CV)
    outbound_factors = np.exp(mu_t + sig_t * rng.standard_normal(max_trips))
    return_factors = np.exp(mu_t + sig_t * rng.standard_normal(max_trips))
    delay_flags = rng.random(max_trips) < p_d
    delay_durations_s = np.where(
        delay_flags,
        rng.exponential(DELAY_EXP_MEAN_S, size=max_trips),
        0.0,
    )

    return ExogenousStreams(
        seed=seed,
        mix_level=mix_level,
        p_d=p_d,
        initial_stocks=initial_stocks,
        style_timelines=tuple(style_timelines),
        piece_std_normals=piece_std_normals,
        outbound_factors=outbound_factors,
        return_factors=return_factors,
        delay_flags=delay_flags,
        delay_durations_s=delay_durations_s,
    )


def style_at_time(timeline: Sequence[Tuple[float, int]], t: float) -> int:
    """Return active garment style index at time t from a station's timeline."""
    active = timeline[0][1]
    for change_t, st in timeline[1:]:
        if change_t <= t:
            active = st
        else:
            break
    return active


@dataclass
class WorkstationState:
    station_id: int
    distance_m: float
    stock: int
    in_process: bool = False
    piece_start_time: float = 0.0
    piece_end_time: float = math.inf
    starved_since: Optional[float] = None
    total_starvation_s: float = 0.0
    pieces_started: int = 0
    pieces_completed: int = 0
    pending_delivery: bool = False
    recent_cts: Deque[float] = field(default_factory=lambda: deque(maxlen=RECENT_CT_WINDOW))
    inv_area_piece_s: float = 0.0
    last_inv_update_t: float = 0.0

    def integrate_stock(self, now: float) -> None:
        if now > self.last_inv_update_t:
            self.inv_area_piece_s += self.stock * (now - self.last_inv_update_t)
            self.last_inv_update_t = now


@dataclass
class RobotState:
    robot_id: int
    free_time: float = 0.0
    busy_time_s: float = 0.0
    distance_m: float = 0.0


@dataclass
class LoggedDecisionState:
    """Logged workstation snapshot with roll-out binary shortage label."""

    seed: int
    mix_level: str
    p_d: float
    n_amrs: int
    time_s: float
    station_id: int
    features: Tuple[float, ...]
    label: int
    inv: int
    slack_s: float


class ModelPredictor:
    """Lightweight wrapper around trained RF + isotonic calibrator."""

    def __init__(self, rf_model: Any, calibrator: Any = None):
        self.rf_model = rf_model
        self.calibrator = calibrator
        # Extract individual tree class-1 probabilities rapidly via estimators_
        self._estimators = getattr(rf_model, "estimators_", None)

    def predict_batch(self, x_mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (raw_prob, cal_prob, tree_std) for shape (n, 14)."""
        x_arr = np.asarray(x_mat, dtype=np.float64)
        if self._estimators:
            tree_probs = np.vstack(
                [est.predict_proba(x_arr)[:, 1] for est in self._estimators]
            )
            raw_prob = tree_probs.mean(axis=0)
            tree_std = tree_probs.std(axis=0)
        else:
            raw_prob = self.rf_model.predict_proba(x_arr)[:, 1]
            tree_std = np.zeros_like(raw_prob)

        if self.calibrator is not None:
            cal_prob = np.clip(self.calibrator.predict(raw_prob), 0.0, 1.0)
        else:
            cal_prob = raw_prob
        return raw_prob, cal_prob, tree_std


@dataclass
class SimulationMetrics:
    seed: int
    mix_level: str
    p_d: float
    n_amrs: int
    policy_type: str
    starvation_min_per_station_h: float
    starvation_pct_shift: float
    throughput_pieces: int
    amr_utilization_pct: float
    robot_distance_km: float
    avg_inventory_pieces: float
    deliveries: int
    precision_pct: float
    false_dispatch_pct: float
    late_arrival_pct: float
    cost_index_j: float
    initial_total_stock: int
    final_total_stock: int
    total_pieces_started: int
    conservation_error: int


def extract_features(
    station: WorkstationState,
    current_style: int,
    n_idle: int,
    pending_count: int,
    trip_ratio: float,
    wait_estimate_s: float,
    cv_multiplier: float,
) -> Tuple[float, ...]:
    """Compute the 14 model features defined in Table 10."""
    inv = float(station.stock)
    if len(station.recent_cts) > 0:
        cts = np.asarray(station.recent_cts, dtype=np.float64)
        obs_ct = float(cts.mean())
        cv_obs = float(cts.std(ddof=1) / obs_ct) if len(cts) >= 2 and obs_ct > 0.0 else float(
            STYLE_CV[current_style] * cv_multiplier
        )
    else:
        obs_ct = float(STYLE_MEAN_CT_S[current_style])
        cv_obs = float(STYLE_CV[current_style] * cv_multiplier)

    style_onehot = [1.0 if k == current_style else 0.0 for k in range(5)]
    nominal_travel_s = station.distance_m / AMR_SPEED_MPS
    eta_nom = float(wait_estimate_s + LOAD_TIME_S + nominal_travel_s * trip_ratio)
    tts_obs = float(inv * obs_ct)
    slack = float(tts_obs - eta_nom)

    return (
        inv,
        obs_ct,
        cv_obs,
        style_onehot[0],
        style_onehot[1],
        style_onehot[2],
        style_onehot[3],
        style_onehot[4],
        float(n_idle),
        eta_nom,
        float(pending_count),
        float(trip_ratio),
        tts_obs,
        slack,
    )


def rollout_label(
    rng: np.random.Generator,
    station: WorkstationState,
    now: float,
    timeline: Sequence[Tuple[float, int]],
    mix_level: str,
    p_d: float,
    wait_estimate_s: float,
) -> int:
    """Algorithm 2: one Monte-Carlo roll-out from the current state to determine T_out < D."""
    mix = MIX_LEVELS[mix_level]
    t_rem = max(0.0, station.piece_end_time - now) if station.in_process else 0.0
    t_out = t_rem
    sim_t = now + t_rem
    cur_style = style_at_time(timeline, sim_t)

    # Advance through the remaining pieces in stock
    for _ in range(station.stock):
        cur_style = style_at_time(timeline, sim_t)
        mean_ct = STYLE_MEAN_CT_S[cur_style]
        cv_ct = STYLE_CV[cur_style] * mix.cv_multiplier
        dt_piece = draw_lognormal(rng, mean_ct, cv_ct)
        if mix.mean_change_interval_s is not None and len(mix.allowed_styles) > 1:
            # Also simulate fresh style transitions during roll-out beyond shift horizon
            p_change = 1.0 - math.exp(-dt_piece / mix.mean_change_interval_s)
            if rng.random() < p_change:
                cur_style = int(rng.choice(mix.allowed_styles))
        t_out += dt_piece
        sim_t += dt_piece

    nominal_travel_s = station.distance_m / AMR_SPEED_MPS
    wait_term = wait_estimate_s * draw_lognormal(rng, 1.0, ROLLOUT_WAIT_CV) if wait_estimate_s > 0.0 else 0.0
    outbound_term = nominal_travel_s * draw_lognormal(rng, 1.0, TRAVEL_NOISE_CV)
    delay_term = float(rng.exponential(DELAY_EXP_MEAN_S)) if rng.random() < p_d else 0.0
    delivery_time = wait_term + LOAD_TIME_S + outbound_term + delay_term

    return 1 if t_out < delivery_time else 0


def run_simulation(
    streams: ExogenousStreams,
    n_amrs: int,
    policy: PolicyConfig,
    predictor: Optional[ModelPredictor] = None,
    log_states: bool = False,
    rollout_seed: Optional[int] = None,
) -> Tuple[SimulationMetrics, List[LoggedDecisionState]]:
    """Run one 8-hour shift discrete-event simulation under common random numbers."""
    mix = MIX_LEVELS[streams.mix_level]
    stations = [
        WorkstationState(
            station_id=i,
            distance_m=WORKSTATION_DISTANCES_M[i],
            stock=streams.initial_stocks[i],
        )
        for i in range(NUM_WORKSTATIONS)
    ]
    robots = [RobotState(robot_id=r) for r in range(n_amrs)]
    trip_ratio = 1.0

    # Event priority queue: (time, seq_id, event_type, payload)
    # Event ordering priority at equal timestamps:
    # 0 = arrival, 1 = piece_done, 2 = robot_free, 3 = poll, 4 = log
    event_heap: List[Tuple[float, int, int, Any]] = []
    seq = 0

    def push_event(t: float, etype: int, payload: Any) -> None:
        nonlocal seq
        seq += 1
        heapq.heappush(event_heap, (t, seq, etype, payload))

    def start_piece(st: WorkstationState, now: float) -> None:
        if st.stock <= 0 or st.in_process:
            return
        piece_idx = st.pieces_started
        st.stock -= 1
        st.pieces_started += 1
        st.in_process = True
        st.piece_start_time = now
        cur_style = style_at_time(streams.style_timelines[st.station_id], now)
        mean_ct = STYLE_MEAN_CT_S[cur_style]
        cv_ct = STYLE_CV[cur_style] * mix.cv_multiplier
        mu_p, sig_p = lognormal_mu_sigma(mean_ct, cv_ct)
        z = float(streams.piece_std_normals[st.station_id][piece_idx])
        ct = math.exp(mu_p + sig_p * z)
        st.piece_end_time = now + ct
        if st.piece_end_time <= SHIFT_LENGTH_S:
            push_event(st.piece_end_time, 1, st.station_id)

    # Start initial pieces at t = 0
    for st in stations:
        start_piece(st, 0.0)

    # Schedule periodic dispatcher polls
    t_poll = 0.0
    while t_poll <= SHIFT_LENGTH_S:
        push_event(t_poll, 3, None)
        t_poll += DISPATCH_POLL_INTERVAL_S

    # Schedule state logging snapshots if requested
    if log_states:
        t_log = STATE_LOG_INTERVAL_S
        while t_log < SHIFT_LENGTH_S:
            push_event(t_log, 4, None)
            t_log += STATE_LOG_INTERVAL_S

    trip_counter = 0
    deliveries = 0
    justified_deliveries = 0
    late_deliveries = 0
    pending_count = 0

    rollout_rng = np.random.default_rng(rollout_seed if rollout_seed is not None else streams.seed + 90_000)
    logged_records: List[LoggedDecisionState] = []

    def do_dispatch(now: float) -> None:
        nonlocal trip_counter, pending_count
        if policy.policy_type == "null" or n_amrs <= 0:
            return
        idle_robots = [r for r in robots if r.free_time <= now + 1e-12]
        if not idle_robots:
            return
        elig = [st for st in stations if (not st.pending_delivery) and st.stock <= ELIGIBILITY_MAX_INV]
        if not elig:
            return

        cand: List[WorkstationState] = []
        ptype = policy.policy_type
        if ptype == "M1":
            cand = [st for st in elig if st.stock <= policy.reorder_point]
            cand.sort(key=lambda s: (s.stock, s.station_id))
        elif ptype == "M2":
            cand = [st for st in elig if st.stock <= REACTIVE_TRIGGER_INV]
            cand.sort(key=lambda s: (s.stock, s.station_id))
        elif ptype == "M3":
            scored: List[Tuple[float, WorkstationState]] = []
            for st in elig:
                cur_style = style_at_time(streams.style_timelines[st.station_id], now)
                obs_ct = (
                    float(np.mean(st.recent_cts))
                    if len(st.recent_cts) > 0
                    else STYLE_MEAN_CT_S[cur_style]
                )
                eta = LOAD_TIME_S + (st.distance_m / AMR_SPEED_MPS) * trip_ratio
                slack = st.stock * obs_ct - eta
                if slack <= policy.slack_margin_s:
                    scored.append((slack, st))
            scored.sort(key=lambda item: (item[0], item[1].station_id))
            cand = [item[1] for item in scored]
        elif ptype in ("M4a", "M4b", "M4c"):
            if predictor is None:
                raise ValueError(f"Policy {ptype} requires a ModelPredictor instance")
            n_idle = len(idle_robots)
            feat_rows = [
                extract_features(
                    station=st,
                    current_style=style_at_time(streams.style_timelines[st.station_id], now),
                    n_idle=n_idle,
                    pending_count=pending_count,
                    trip_ratio=trip_ratio,
                    wait_estimate_s=policy.lookahead_s,
                    cv_multiplier=mix.cv_multiplier,
                )
                for st in elig
            ]
            raw_p, cal_p, tree_sd = predictor.predict_batch(np.asarray(feat_rows, dtype=np.float64))
            if ptype == "M4a":
                adj_risk = raw_p
            elif ptype == "M4b":
                adj_risk = cal_p
            else:
                adj_risk = np.minimum(1.0, cal_p + policy.kappa * tree_sd)

            scored_ml: List[Tuple[float, WorkstationState]] = []
            for idx, st in enumerate(elig):
                if adj_risk[idx] >= policy.tau:
                    scored_ml.append((float(adj_risk[idx]), st))
            scored_ml.sort(key=lambda item: (-item[0], item[1].station_id))
            cand = [item[1] for item in scored_ml]
        else:
            raise ValueError(f"Unknown policy_type={ptype!r}")

        for st, robot in zip(cand, idle_robots):
            idx = trip_counter
            trip_counter += 1
            nominal_leg = st.distance_m / AMR_SPEED_MPS
            out_factor = float(streams.outbound_factors[idx])
            ret_factor = float(streams.return_factors[idx])
            delay_s = float(streams.delay_durations_s[idx])
            outbound_travel_s = nominal_leg * out_factor + delay_s
            arrival_t = now + LOAD_TIME_S + outbound_travel_s
            return_travel_s = nominal_leg * ret_factor
            free_t = arrival_t + UNLOAD_TIME_S + return_travel_s

            st.pending_delivery = True
            pending_count += 1
            robot.free_time = free_t
            robot.busy_time_s += max(0.0, min(free_t, SHIFT_LENGTH_S) - now)
            robot.distance_m += 2.0 * st.distance_m

            if arrival_t <= SHIFT_LENGTH_S:
                push_event(arrival_t, 0, (st.station_id, outbound_travel_s / nominal_leg))
            if free_t <= SHIFT_LENGTH_S:
                push_event(free_t, 2, robot.robot_id)

    while event_heap:
        now, _, etype, payload = heapq.heappop(event_heap)
        if now > SHIFT_LENGTH_S + 1e-12:
            break

        if etype == 0:
            # Bundle arrival at station
            sid, actual_ratio = payload
            st = stations[sid]
            st.integrate_stock(now)
            if st.stock <= PRECISION_THRESHOLD_INV:
                justified_deliveries += 1
            if not st.in_process:
                late_deliveries += 1
                if st.starved_since is not None:
                    st.total_starvation_s += now - st.starved_since
                    st.starved_since = None

            trip_ratio = (1.0 - TRIP_RATIO_ALPHA) * trip_ratio + TRIP_RATIO_ALPHA * actual_ratio
            st.stock += BUNDLE_SIZE
            st.pending_delivery = False
            pending_count -= 1
            deliveries += 1
            if not st.in_process:
                start_piece(st, now)

        elif etype == 1:
            # Piece completed at station
            sid = payload
            st = stations[sid]
            st.integrate_stock(now)
            ct = now - st.piece_start_time
            st.recent_cts.append(ct)
            st.pieces_completed += 1
            st.in_process = False
            st.piece_end_time = math.inf
            if st.stock > 0:
                start_piece(st, now)
            else:
                st.starved_since = now

        elif etype == 2:
            # Robot becomes free
            do_dispatch(now)

        elif etype == 3:
            # Periodic dispatcher poll
            do_dispatch(now)

        elif etype == 4:
            # Log state for ML training/evaluation
            n_idle = sum(1 for r in robots if r.free_time <= now + 1e-12)
            wait_est = 0.0 if n_idle > 0 else max(0.0, min(r.free_time for r in robots) - now)
            for st in stations:
                if (not st.pending_delivery) and st.stock <= STATE_LOG_MAX_INV:
                    cur_style = style_at_time(streams.style_timelines[st.station_id], now)
                    feats = extract_features(
                        station=st,
                        current_style=cur_style,
                        n_idle=n_idle,
                        pending_count=pending_count,
                        trip_ratio=trip_ratio,
                        wait_estimate_s=wait_est,
                        cv_multiplier=mix.cv_multiplier,
                    )
                    lbl = rollout_label(
                        rng=rollout_rng,
                        station=st,
                        now=now,
                        timeline=streams.style_timelines[st.station_id],
                        mix_level=streams.mix_level,
                        p_d=streams.p_d,
                        wait_estimate_s=wait_est,
                    )
                    logged_records.append(
                        LoggedDecisionState(
                            seed=streams.seed,
                            mix_level=streams.mix_level,
                            p_d=streams.p_d,
                            n_amrs=n_amrs,
                            time_s=now,
                            station_id=st.station_id,
                            features=feats,
                            label=lbl,
                            inv=st.stock,
                            slack_s=feats[-1],
                        )
                    )

    # Finalize end-of-shift accounting at T = SHIFT_LENGTH_S
    total_starv_s = 0.0
    total_inv_area = 0.0
    total_completed = 0
    total_started = 0
    final_stock = 0

    for st in stations:
        st.integrate_stock(SHIFT_LENGTH_S)
        if (not st.in_process) and (st.starved_since is not None):
            st.total_starvation_s += SHIFT_LENGTH_S - st.starved_since
        total_starv_s += st.total_starvation_s
        total_inv_area += st.inv_area_piece_s
        total_completed += st.pieces_completed
        total_started += st.pieces_started
        final_stock += st.stock

    total_station_hours = NUM_WORKSTATIONS * (SHIFT_LENGTH_S / 3600.0)
    starvation_min_per_station_h = (total_starv_s / 60.0) / total_station_hours
    starvation_pct_shift = 100.0 * total_starv_s / (NUM_WORKSTATIONS * SHIFT_LENGTH_S)
    avg_inventory_pieces = total_inv_area / (NUM_WORKSTATIONS * SHIFT_LENGTH_S)

    total_busy_s = sum(r.busy_time_s for r in robots)
    amr_utilization_pct = (100.0 * total_busy_s / (n_amrs * SHIFT_LENGTH_S)) if n_amrs > 0 else 0.0
    robot_distance_km = sum(r.distance_m for r in robots) / 1000.0

    precision_pct = (100.0 * justified_deliveries / deliveries) if deliveries > 0 else 100.0
    false_dispatch_pct = 100.0 - precision_pct
    late_arrival_pct = (100.0 * late_deliveries / deliveries) if deliveries > 0 else 0.0
    cost_index_j = starvation_min_per_station_h + COST_INV_WEIGHT * avg_inventory_pieces

    init_total = sum(streams.initial_stocks)
    conservation_err = (init_total + BUNDLE_SIZE * deliveries) - (final_stock + total_started)

    metrics = SimulationMetrics(
        seed=streams.seed,
        mix_level=streams.mix_level,
        p_d=streams.p_d,
        n_amrs=n_amrs,
        policy_type=policy.policy_type,
        starvation_min_per_station_h=starvation_min_per_station_h,
        starvation_pct_shift=starvation_pct_shift,
        throughput_pieces=total_completed,
        amr_utilization_pct=amr_utilization_pct,
        robot_distance_km=robot_distance_km,
        avg_inventory_pieces=avg_inventory_pieces,
        deliveries=deliveries,
        precision_pct=precision_pct,
        false_dispatch_pct=false_dispatch_pct,
        late_arrival_pct=late_arrival_pct,
        cost_index_j=cost_index_j,
        initial_total_stock=init_total,
        final_total_stock=final_stock,
        total_pieces_started=total_started,
        conservation_error=conservation_err,
    )
    return metrics, logged_records
