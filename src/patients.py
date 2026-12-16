"""Virtual-patient sampling from configured parameter ranges."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from .model import PatientParams

DEFAULT_RANGES = Path(__file__).resolve().parents[1] / "configs" / "patient_ranges.yaml"


def load_ranges(path: str | Path = DEFAULT_RANGES) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def sample_patient(rng: np.random.Generator, ranges: dict) -> PatientParams:
    K = float(np.exp(rng.uniform(np.log(ranges["K"]["low"]), np.log(ranges["K"]["high"]))))
    rho = float(rng.uniform(ranges["rho"]["low"], ranges["rho"]["high"]))
    V = float(rng.uniform(ranges["V_B0"]["low"], ranges["V_B0"]["high"]))
    return PatientParams(K=K, rho=rho, V_B0=V)


def generate_cohort(n: int, seed: int, ranges: dict | None = None) -> list[PatientParams]:
    """n i.i.d. patients. Use different seeds for train / held-out cohorts."""
    ranges = load_ranges() if ranges is None else ranges
    rng = np.random.default_rng(seed)
    return [sample_patient(rng, ranges) for _ in range(n)]


# Fixed seeds so that train and held-out cohorts are reproducible and disjoint
# in construction (independent streams).
TRAIN_SEED, TEST_SEED = 1001, 2002
