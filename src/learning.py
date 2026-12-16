"""Learned residual g_hat(x) for the sampled model.

Definition (volume-normalized, T = sampling step, nominal = population-typical K, rho):
    x_{k+1} = A_nom x_k + B_nom (u_{k-d} - v_k) + T * g(x_k)
so g(x_k) = (x_{k+1} - A_nom x_k - B_nom (u_{k-d} - v_k)) / T  collects everything the
nominal linear model misses: the synthetic nonlinearity AND the patient-to-nominal
parameter error. g_hat is a small tanh MLP of the normalized state only (shared across
patients; it never sees K, rho, V_B0).

Data come from the SIMULATOR with full state access (virtual patients). A real
deployment would need state estimates instead; that limitation is stated in the paper.
The model is exported as plain numpy weights so the same function can run in the EKF
(numpy) and inside the MPC (CasADi expression).
"""
from __future__ import annotations

import numpy as np

from .model import FluidPlant, PatientParams, PlantResidual, SamplingConfig, discretize_zoh

X_SCALE = 20.0     # inputs ~ +-0.05 -> O(1)
Y_SCALE = 1e3      # targets ~ 1e-3 1/min -> O(1)


# ---------------------------------------------------------------- data
def _random_episode(rng, p, cfg, residual, u_max, horizon_min):
    """Random open-loop excitation: piecewise-constant infusion + 1-2 hemorrhage episodes."""
    n = int(round(horizon_min / cfg.T))
    u = np.zeros(n)
    k = 0
    while k < n:
        hold = int(rng.integers(int(3 / cfg.T), int(15 / cfg.T) + 1))
        u[k:k + hold] = 0.0 if rng.random() < 0.3 else rng.uniform(0.0, 0.5 * u_max)
        k += hold
    v = np.zeros(n)
    for _ in range(int(rng.integers(1, 3))):
        s = int(rng.integers(0, int(60 / cfg.T)))
        dur = int(rng.uniform(5, 30) / cfg.T)
        v[s:s + dur] += rng.uniform(0.03, 0.15) * p.V_B0 / (dur * cfg.T)
    plant = FluidPlant(p, cfg, residual=residual)
    X, U, Vv, Xn = [], [], [], []
    for k in range(n):
        x = plant.x.copy()
        ua = plant.step(u[k], v[k])
        X.append(x); U.append(ua); Vv.append(v[k]); Xn.append(plant.x.copy())
    return np.array(X), np.array(U), np.array(Vv), np.array(Xn)


def make_dataset(patients: list[PatientParams], nominal: tuple[float, float], cfg: SamplingConfig,
                 residual: PlantResidual | None, episodes_per_patient: int, seed: int,
                 u_max: float = 150.0, horizon_min: float = 120.0):
    """Returns (Xn_state [N,2] normalized, G_target [N,2] [1/min], patient_index [N])."""
    rng = np.random.default_rng(seed)
    Xs, Gs, Ids = [], [], []
    for pi, p in enumerate(patients):
        nom = PatientParams(nominal[0], nominal[1], p.V_B0)
        Ad, Bd = discretize_zoh(nom, cfg.T)
        for _ in range(episodes_per_patient):
            X, U, V, Xnext = _random_episode(rng, p, cfg, residual, u_max, horizon_min)
            xn, xn1 = X / p.V_B0, Xnext / p.V_B0
            pred = xn @ Ad.T + ((U - V) / p.V_B0)[:, None] * Bd.ravel()[None, :]
            Xs.append(xn); Gs.append((xn1 - pred) / cfg.T); Ids.append(np.full(len(xn), pi))
    return np.vstack(Xs), np.vstack(Gs), np.concatenate(Ids)


def states_from_runs(runs: list[dict], V_list: list[float]) -> np.ndarray:
    """Normalized (dV, r) states visited in closed-loop runs (for the operating-region check)."""
    return np.vstack([np.stack([r["dV"] / V, r["r"] / V], axis=1) for r, V in zip(runs, V_list)])


# ---------------------------------------------------------------- model
class ResidualNet:
    """tanh MLP  2 -> h -> h -> 2  on scaled inputs/outputs; numpy + CasADi evaluation."""

    def __init__(self, params: list[np.ndarray] | None = None):
        self.params = params       # [W1, b1, W2, b2, W3, b3]

    def rate_n(self, xn) -> np.ndarray:
        W1, b1, W2, b2, W3, b3 = self.params
        a = np.atleast_2d(np.asarray(xn, float)) * X_SCALE
        a = np.tanh(a @ W1 + b1)
        a = np.tanh(a @ W2 + b2)
        out = (a @ W3 + b3) / Y_SCALE
        return out[0] if np.ndim(xn) == 1 else out

    def rate_n_ca(self, xn):
        import casadi as ca
        W1, W2, W3 = (ca.DM(self.params[k]) for k in (0, 2, 4))
        b1, b2, b3 = (ca.DM(self.params[k]).reshape((-1, 1)) for k in (1, 3, 5))
        a = ca.vertcat(xn[0], xn[1]) * X_SCALE
        a = ca.tanh(W1.T @ a + b1)
        a = ca.tanh(W2.T @ a + b2)
        return (W3.T @ a + b3) / Y_SCALE

    def save(self, path):
        np.savez(path, *self.params)

    @classmethod
    def load(cls, path):
        d = np.load(path)
        return cls([d[f"arr_{i}"] for i in range(6)])


def fit_residual_net(X, G, val_mask, hidden=32, epochs=400, lr=3e-3, weight_decay=1e-5, seed=0):
    """Train on X[~val_mask], early-stop on X[val_mask]. Returns (ResidualNet, history)."""
    import torch
    torch.manual_seed(seed)
    Xt = torch.tensor(X * X_SCALE, dtype=torch.float32)
    Yt = torch.tensor(G * Y_SCALE, dtype=torch.float32)
    tr, va = torch.tensor(~val_mask), torch.tensor(val_mask)
    net = torch.nn.Sequential(torch.nn.Linear(2, hidden), torch.nn.Tanh(),
                              torch.nn.Linear(hidden, hidden), torch.nn.Tanh(),
                              torch.nn.Linear(hidden, 2))
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best, best_state, hist = np.inf, None, []
    Xtr, Ytr = Xt[tr], Yt[tr]
    for ep in range(epochs):
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(perm), 512):
            idx = perm[i:i + 512]
            opt.zero_grad()
            loss = torch.mean((net(Xtr[idx]) - Ytr[idx]) ** 2)
            loss.backward(); opt.step()
        sched.step()
        with torch.no_grad():
            v = float(torch.mean((net(Xt[va]) - Yt[va]) ** 2))
        hist.append(v)
        if v < best:
            best, best_state = v, {k: x.clone() for k, x in net.state_dict().items()}
    net.load_state_dict(best_state)
    W = [net[0].weight.detach().numpy().T.copy(), net[0].bias.detach().numpy().copy(),
         net[2].weight.detach().numpy().T.copy(), net[2].bias.detach().numpy().copy(),
         net[4].weight.detach().numpy().T.copy(), net[4].bias.detach().numpy().copy()]
    return ResidualNet([w.astype(float) for w in W]), hist
