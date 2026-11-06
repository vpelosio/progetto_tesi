from dataclasses import dataclass
from typing import Dict, Tuple
import optuna
from experiment_common import ControllerSpec


DEFAULT_STL_PARAMS = {"J": 100.0, "K": 1.0, "Ke": 5.0}

# Improvements lists
STL2_IMPROVEMENTS = [2]
STL12_CAND_IMPROVEMENTS = [1, 2]


@dataclass(frozen=True)
class AlgoSpec:
    name: str
    baseline: ControllerSpec
    candidate: ControllerSpec
    baseline_module_defaults: Dict[str, float]
    candidate_module_defaults: Dict[str, float]

    def suggest_params(self, trial: optuna.Trial) -> Dict[str, float]:
        raise NotImplementedError


@dataclass(frozen=True)
class STL2Spec(AlgoSpec):
    def suggest_params(self, trial: optuna.Trial) -> Dict[str, float]:
        return {
            "J": float(trial.suggest_float("J", 10.0, 500.0, log=True)),
            "K": float(trial.suggest_float("K", 0.2, 5.0, log=True)),
        }


@dataclass(frozen=True)
class STL12Spec(AlgoSpec):
    def suggest_params(self, trial: optuna.Trial) -> Dict[str, float]:
        return {
            "J": float(trial.suggest_float("J", 10.0, 500.0, log=True)),
            "K": float(trial.suggest_float("K", 0.2, 5.0, log=True)),
            "Ke": float(trial.suggest_float("Ke", 1.0, 12.0, log=True)),
        }


# intervalli di ricerca dei parametri di Improved STL, tarati tutti insieme in un'unica ottimizzazione
IMPROVED_STL_RANGES: Dict[str, Tuple[float, float]] = {
    "W_IDLE": (80.0, 180.0),
    "W_BRAKE": (0.8, 5.0),
    "W_DRAG": (0.015, 0.06),
    "RED_PRESSURE_GAIN": (4.0, 18.0),
    "W_PLATOON_APPROACH": (20.0, 70.0),
    "PLATOON_BONUS_DECAY": (2.0, 8.0),
    "PLATOON_TTI": (5.0, 9.0),
    "PLATOON_LOOKAHEAD_DIST": (100.0, 150.0),
    "PLATOON_BONUS_FLOOR": (0.2, 0.5),
}


@dataclass(frozen=True)
class ImprovedSTLSpec(AlgoSpec):
    def suggest_params(self, trial: optuna.Trial) -> Dict[str, float]:
        return {key: float(trial.suggest_float(key, lo, hi)) for key, (lo, hi) in IMPROVED_STL_RANGES.items()}


def build_stl2_spec() -> STL2Spec:
    baseline = ControllerSpec(module="smart_traffic_light", cls="SmartTrafficLight", improvements=list(STL2_IMPROVEMENTS))
    candidate = ControllerSpec(module="smart_traffic_light", cls="SmartTrafficLight", improvements=list(STL2_IMPROVEMENTS))
    return STL2Spec(
        name="stl2",
        baseline=baseline,
        candidate=candidate,
        baseline_module_defaults=dict(DEFAULT_STL_PARAMS),
        candidate_module_defaults=dict(DEFAULT_STL_PARAMS),
    )


def build_stl12_spec() -> STL12Spec:
    baseline = ControllerSpec(module="smart_traffic_light", cls="SmartTrafficLight", improvements=list(STL2_IMPROVEMENTS))
    candidate = ControllerSpec(module="smart_traffic_light", cls="SmartTrafficLight", improvements=list(STL12_CAND_IMPROVEMENTS))
    return STL12Spec(
        name="stl12",
        baseline=baseline,
        candidate=candidate,
        baseline_module_defaults=dict(DEFAULT_STL_PARAMS),
        candidate_module_defaults=dict(DEFAULT_STL_PARAMS),
    )


def _explicit_improved_stl_defaults() -> Dict[str, float]:
    from improved_smart_traffic_light import (
        W_IDLE,
        W_BRAKE,
        W_DRAG,
        RED_PRESSURE_GAIN,
        W_PLATOON_APPROACH,
        PLATOON_BONUS_DECAY,
        PLATOON_TTI,
        PLATOON_LOOKAHEAD_DIST,
        PLATOON_BONUS_FLOOR,
    )

    return {
        "W_IDLE": float(W_IDLE),
        "W_BRAKE": float(W_BRAKE),
        "W_DRAG": float(W_DRAG),
        "RED_PRESSURE_GAIN": float(RED_PRESSURE_GAIN),
        "W_PLATOON_APPROACH": float(W_PLATOON_APPROACH),
        "PLATOON_BONUS_DECAY": float(PLATOON_BONUS_DECAY),
        "PLATOON_TTI": float(PLATOON_TTI),
        "PLATOON_LOOKAHEAD_DIST": float(PLATOON_LOOKAHEAD_DIST),
        "PLATOON_BONUS_FLOOR": float(PLATOON_BONUS_FLOOR),
    }


def build_improved_stl_spec() -> ImprovedSTLSpec:
    baseline = ControllerSpec(module="smart_traffic_light", cls="SmartTrafficLight", improvements=list(STL2_IMPROVEMENTS))
    candidate = ControllerSpec(module="improved_smart_traffic_light", cls="ImprovedSmartTrafficLight", improvements=list(STL2_IMPROVEMENTS))
    return ImprovedSTLSpec(
        name="improved_stl",
        baseline=baseline,
        candidate=candidate,
        baseline_module_defaults=dict(DEFAULT_STL_PARAMS),
        candidate_module_defaults=_explicit_improved_stl_defaults(),
    )
