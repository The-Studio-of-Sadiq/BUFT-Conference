"""Centralized simulation, ML, and experimental configuration (Appendix A & Section 7)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Directory paths
PACKAGE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PACKAGE_DIR / "results"
FIGURES_DIR = PACKAGE_DIR / "figures"
MODELS_DIR = PACKAGE_DIR / "models"

# Fixed simulation parameters (Table 22, Appendix A)
NUM_WORKSTATIONS: int = 8
WORKSTATION_DISTANCES_M: Tuple[float, ...] = (20.0, 28.0, 36.0, 44.0, 52.0, 60.0, 68.0, 76.0)
SHIFT_LENGTH_S: float = 28_800.0  # 8 hours
INITIAL_STOCK_MIN: int = 6
INITIAL_STOCK_MAX: int = 24  # inclusive: U{6,...,24}
BUNDLE_SIZE: int = 24
AMR_SPEED_MPS: float = 0.6
LOAD_TIME_S: float = 15.0
UNLOAD_TIME_S: float = 10.0
TRAVEL_NOISE_CV: float = 0.15
DELAY_EXP_MEAN_S: float = 90.0
ELIGIBILITY_MAX_INV: int = 12
DISPATCH_POLL_INTERVAL_S: float = 15.0
PRECISION_THRESHOLD_INV: int = 8
REACTIVE_TRIGGER_INV: int = 3
RECENT_CT_WINDOW: int = 5
TRIP_RATIO_ALPHA: float = 0.25
COST_INV_WEIGHT: float = 0.1

# Garment style parameters (Table 7)
STYLE_NAMES: Tuple[str, ...] = ("S1", "S2", "S3", "S4", "S5")
STYLE_MEAN_CT_S: Tuple[float, ...] = (35.0, 50.0, 28.0, 65.0, 42.0)
STYLE_CV: Tuple[float, ...] = (0.15, 0.20, 0.25, 0.30, 0.40)

# Product-mix variability levels (Table 8)
@dataclass(frozen=True)
class MixLevelSpec:
    name: str
    allowed_styles: Tuple[int, ...]
    mean_change_interval_s: Optional[float]
    cv_multiplier: float


MIX_LEVELS: Dict[str, MixLevelSpec] = {
    "low": MixLevelSpec(
        name="low",
        allowed_styles=(1,),  # S2 only
        mean_change_interval_s=None,
        cv_multiplier=1.00,
    ),
    "medium": MixLevelSpec(
        name="medium",
        allowed_styles=(0, 1, 2, 4),  # S1, S2, S3, S5
        mean_change_interval_s=90.0 * 60.0,  # 90 min
        cv_multiplier=1.00,
    ),
    "high": MixLevelSpec(
        name="high",
        allowed_styles=(0, 1, 2, 3, 4),  # S1-S5
        mean_change_interval_s=30.0 * 60.0,  # 30 min
        cv_multiplier=1.25,
    ),
}

# Predictive model & feature specification (Section 7.5 & Table 10)
FEATURE_NAMES: Tuple[str, ...] = (
    "inv",
    "obs_ct",
    "cv_obs",
    "style0",
    "style1",
    "style2",
    "style3",
    "style4",
    "n_idle",
    "eta_nom",
    "pending",
    "trip_ratio",
    "tts_obs",
    "slack",
)
STATE_LOG_INTERVAL_S: float = 60.0
STATE_LOG_MAX_INV: int = 14
ROLLOUT_WAIT_CV: float = 0.30

RF_N_ESTIMATORS: int = 100
RF_MIN_SAMPLES_LEAF: int = 30
RF_MAX_FEATURES: float = 0.5

# Disjoint seed allocations (Section 7.6 & Section 7.5)
TRAIN_SEEDS: Tuple[int, ...] = (5000, 5001, 5002, 5003)
CALIB_SEEDS: Tuple[int, ...] = (6000, 6001)
HELDOUT_SEEDS: Tuple[int, ...] = (7000, 7001)
OOR_STRESS_SEEDS: Tuple[int, ...] = (7100, 7101)
TUNING_SEEDS: Tuple[int, ...] = (1000, 1001, 1002, 1003)
EVAL_SEEDS: Tuple[int, ...] = tuple(range(0, 30))
TRADEOFF_SEEDS: Tuple[int, ...] = tuple(range(100, 120))
VV_SEEDS: Tuple[int, ...] = tuple(range(2000, 2030))

# Experimental scenarios (Table 11)
@dataclass(frozen=True)
class ScenarioSpec:
    scenario_id: str
    label: str
    mix_level: str
    p_d: float
    n_amrs: int
    is_primary: bool = False
    is_oor_stress: bool = False


SCENARIOS: Tuple[ScenarioSpec, ...] = (
    ScenarioSpec("low_pd00_2amr", "Low, p_d=0.00, 2 AMRs", "low", 0.00, 2),
    ScenarioSpec("low_pd10_2amr", "Low, p_d=0.10, 2 AMRs", "low", 0.10, 2),
    ScenarioSpec("low_pd25_2amr", "Low, p_d=0.25, 2 AMRs", "low", 0.25, 2),
    ScenarioSpec("med_pd00_2amr", "Medium, p_d=0.00, 2 AMRs", "medium", 0.00, 2),
    ScenarioSpec("med_pd10_2amr", "Medium, p_d=0.10, 2 AMRs", "medium", 0.10, 2),
    ScenarioSpec("med_pd25_2amr", "Medium, p_d=0.25, 2 AMRs", "medium", 0.25, 2),
    ScenarioSpec("high_pd00_2amr", "High, p_d=0.00, 2 AMRs", "high", 0.00, 2),
    ScenarioSpec("high_pd10_2amr", "High, p_d=0.10, 2 AMRs", "high", 0.10, 2, is_primary=True),
    ScenarioSpec("high_pd25_2amr", "High, p_d=0.25, 2 AMRs", "high", 0.25, 2),
    ScenarioSpec("high_pd10_1amr", "High, p_d=0.10, 1 AMR", "high", 0.10, 1),
    ScenarioSpec("high_pd10_3amr", "High, p_d=0.10, 3 AMRs", "high", 0.10, 3),
    ScenarioSpec("high_pd40_2amr", "High, p_d=0.40, 2 AMRs", "high", 0.40, 2, is_oor_stress=True),
)

TUNING_SCENARIOS: Tuple[Tuple[str, float, int], ...] = (
    ("low", 0.10, 2),
    ("medium", 0.10, 2),
    ("high", 0.10, 2),
    ("high", 0.25, 2),
)

POLICY_ORDER: Tuple[str, ...] = ("M1", "M2", "M3", "M4a", "M4b", "M4c")
POLICY_LABELS: Dict[str, str] = {
    "M1": "M1 Kanban",
    "M2": "M2 Reactive",
    "M3": "M3 Time-to-stock-out",
    "M4a": "M4a RF raw",
    "M4b": "M4b RF calibrated",
    "M4c": "M4c RF cal.+unc.",
}
