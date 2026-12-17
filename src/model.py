"""Blood-volume response to IV fluid infusion, with infusion delay.

Base model: Bighamian, Reisner & Hahn (2016), Front. Physiol. 7:390, Eqs. 1-3
(https://doi.org/10.3389/fphys.2016.00390). Notation here: alpha -> rho.

Our extensions (NOT in the original paper): infusion delay tau and
measurement noise eta.

Continuous time (x = [dV_B, r_B], units: mL and min)
    d(dV_B)/dt = u(t - tau) - v(t) - K (dV_B - r_B)
    d(r_B)/dt  = (u(t - tau) - v(t)) / (1 + rho)
    y          = dV_B / V_B0 + eta

Sampled (step T, delay d = tau / T an integer):
    x_{k+1} = Ad x_k + Bd (u_{k-d} - v_k)
with v_k held constant over each step and u applied through a zero-order hold.
Two discretizations are provided: exact ZOH (matrix exponential) and forward
Euler (the form used in the handoff notes; stable only for 0 < K T < 2).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm


@dataclass(frozen=True)
class PatientParams:
    """Patient-specific parameters."""
    K: float      # fluid-shift gain [1/min]
    rho: float    # target volume ratio [-]  (alpha in Bighamian et al.)
    V_B0: float   # initial blood volume [mL]

    def __post_init__(self):
        if not (self.K > 0 and self.rho > -1 and self.V_B0 > 0):
            raise ValueError(f"invalid patient parameters: {self}")


@dataclass(frozen=True)
class SamplingConfig:
    """Sampling period and infusion delay (both in minutes)."""
    T: float = 0.5
    tau: float = 1.0

    @property
    def d(self) -> int:
        d = round(self.tau / self.T)
        if abs(self.tau - d * self.T) > 1e-9:
            raise ValueError("tau must be an integer multiple of T")
        return int(d)


def continuous_matrices(p: PatientParams) -> tuple[np.ndarray, np.ndarray]:
    """A, B for  x' = A x + B (u_delayed - v)."""
    A = np.array([[-p.K, p.K], [0.0, 0.0]])
    B = np.array([[1.0], [1.0 / (1.0 + p.rho)]])
    return A, B


def discretize_zoh(p: PatientParams, T: float) -> tuple[np.ndarray, np.ndarray]:
    """Exact discretization for piecewise-constant input (u - v)."""
    A, B = continuous_matrices(p)
    M = np.zeros((3, 3))
    M[:2, :2] = A * T
    M[:2, 2:] = B * T
    E = expm(M)
    return E[:2, :2], E[:2, 2:]


def discretize_euler(p: PatientParams, T: float) -> tuple[np.ndarray, np.ndarray]:
    """Forward Euler: A = [[1-KT, KT],[0,1]], B = T [1, 1/(1+rho)]^T."""
    if not (0 < p.K * T < 2):
        raise ValueError(f"forward Euler unstable/invalid: K*T = {p.K * T:.3f} not in (0, 2)")
    A, B = continuous_matrices(p)
    return np.eye(2) + T * A, T * B


@dataclass(frozen=True)
class PlantResidual:
    """SYNTHETIC unmodeled dynamics g(x) added to the true plant (not in the controllers' model).

    Two terms, both chosen only to create structural model mismatch (no physiological claim):
      shift saturation: the fluid shift K*e (e = dV_B - r_B) saturates,
                        true shift = K*e_s*tanh(e/e_s), e_s = shift_sat * V_B0
      urine-like loss:  rate urine_gain * max(dV_B, 0) [mL/min] leaves the blood
                        and the target volume (so r_B loses it / (1+rho))
    Two further terms with a different shape (second mismatch family, also synthetic):
      superlinear shift: extra restoring shift -K * shift_super * e*|e| / V_B0  (the shift stiffens with |e|, the
                         opposite curvature of the saturating shift)
      quadratic leak:    rate leak_quad * max(dV_B, 0)^2 / V_B0 [mL/min] leaves the blood and the target
                         volume (/(1+rho)), in addition to the linear loss
    Setting all four to 0 disables the residual.
    """
    shift_sat: float = 0.0      # e_s / V_B0 ; 0 = off
    urine_gain: float = 0.0     # 1/min ; 0 = off
    shift_super: float = 0.0    # dimensionless ; 0 = off
    leak_quad: float = 0.0      # dimensionless ; 0 = off

    def rate(self, p: PatientParams, x: np.ndarray) -> np.ndarray:
        """g(x) [mL/min]: extra d/dt of (dV_B, r_B) beyond the linear model."""
        e = x[0] - x[1]
        g1 = 0.0
        if self.shift_sat > 0:
            es = self.shift_sat * p.V_B0
            g1 += p.K * (e - es * np.tanh(e / es))   # linear shift K*e replaced by saturating one
        if self.shift_super > 0:
            g1 -= p.K * self.shift_super * e * abs(e) / p.V_B0
        loss = self.urine_gain * max(x[0], 0.0) + self.leak_quad * max(x[0], 0.0) ** 2 / p.V_B0
        return np.array([g1 - loss, -loss / (1.0 + p.rho)])


    # --- volume-normalized versions (x_n = x / V_B0, rates in 1/min), used by model-based controllers
    def rate_n(self, p: PatientParams, xn: np.ndarray) -> np.ndarray:
        return self.rate(p, np.asarray(xn) * p.V_B0) / p.V_B0

    def rate_n_ca(self, p: PatientParams, xn):
        """Same as rate_n with CasADi expressions (max(.,0) smoothed, error < 1e-5)."""
        import casadi as ca
        e = xn[0] - xn[1]
        g1 = 0.0
        if self.shift_sat > 0:
            es = self.shift_sat
            g1 = p.K * (e - es * ca.tanh(e / es))
        if self.shift_super > 0:
            g1 = g1 - p.K * self.shift_super * e * ca.sqrt(e ** 2 + 1e-10)
        pos = 0.5 * (xn[0] + ca.sqrt(xn[0] ** 2 + 1e-10))
        loss = self.urine_gain * pos + self.leak_quad * pos ** 2
        return ca.vertcat(g1 - loss, -loss / (1.0 + p.rho))


class BoundResidual:
    """A PlantResidual bound to one patient's (K, rho): one-argument normalized interface
    rate_n(xn) / rate_n_ca(xn), the same interface a learned residual exposes."""
    def __init__(self, residual: "PlantResidual", p: PatientParams):
        self.residual, self.p = residual, p

    def rate_n(self, xn):
        return self.residual.rate_n(self.p, xn)

    def rate_n_ca(self, xn):
        return self.residual.rate_n_ca(self.p, xn)


class FluidPlant:
    """Simulated patient. Call step(u_cmd, v) once per sample.

    u_cmd is the infusion command issued at step k; it reaches the patient at
    step k + d (d = tau / T). Infusion before t = 0 is zero.
    State starts at x0 (default: pre-hemorrhage equilibrium, x = 0).
    """

    def __init__(self, p: PatientParams, cfg: SamplingConfig,
                 noise_std: float = 0.0, rng: np.random.Generator | None = None,
                 x0: np.ndarray | None = None, discretization: str = "zoh",
                 residual: PlantResidual | None = None, delay_fn=None):
        """delay_fn: optional k -> delay in samples, for a time-varying delay. When the delay grows, the
        commands in transit are pushed back (nothing arrives for the extra steps); when it shrinks, the
        commands that would overtake are delivered together as one step (total infused volume is conserved)."""
        self.p, self.cfg = p, cfg
        self.delay_fn = delay_fn
        disc = {"zoh": discretize_zoh, "euler": discretize_euler}[discretization]
        self.Ad, self.Bd = disc(p, cfg.T)
        self.x = np.zeros(2) if x0 is None else np.asarray(x0, float).copy()
        self.noise_std = noise_std
        self.residual = residual
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self._pipe = [0.0] * cfg.d   # infusions in transit (oldest first)
        self.k = 0

    def measure(self) -> float:
        """Noisy normalized measurement y = dV_B / V_B0 + eta."""
        eta = self.noise_std * self.rng.standard_normal() if self.noise_std > 0 else 0.0
        return float(self.x[0] / self.p.V_B0 + eta)

    def step(self, u_cmd: float, v: float) -> None:
        """Advance one sample. u_cmd, v in mL/min."""
        self._pipe.append(float(u_cmd))
        if self.delay_fn is None:
            u_applied = self._pipe.pop(0)
        else:
            d_k = max(int(self.delay_fn(self.k)), 0)
            while len(self._pipe) < d_k + 1:
                self._pipe.insert(0, 0.0)
            n_pop = len(self._pipe) - d_k
            u_applied = float(sum(self._pipe[:n_pop]))
            del self._pipe[:n_pop]
        x_new = self.Ad @ self.x + (self.Bd * (u_applied - v)).ravel()
        if self.residual is not None:
            x_new = x_new + self.cfg.T * self.residual.rate(self.p, self.x)   # explicit Euler on g
        self.x = x_new
        self.k += 1
        return u_applied

    @property
    def u_in_transit(self) -> list[float]:
        return list(self._pipe)
