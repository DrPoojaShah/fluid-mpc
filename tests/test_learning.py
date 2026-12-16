import numpy as np

from src.learning import ResidualNet, make_dataset
from src.model import PatientParams, PlantResidual, SamplingConfig, discretize_zoh


def _random_net(seed=0, h=8):
    r = np.random.default_rng(seed)
    return ResidualNet([r.normal(size=(2, h)), r.normal(size=h), r.normal(size=(h, h)),
                        r.normal(size=h), r.normal(size=(h, 2)), r.normal(size=2)])


def test_numpy_and_casadi_forward_agree():
    import casadi as ca
    net = _random_net()
    xs = ca.MX.sym("x", 2)
    f = ca.Function("g", [xs], [net.rate_n_ca(xs)])
    for x in (np.array([0.0, 0.0]), np.array([-0.04, -0.02]), np.array([0.01, 0.005])):
        assert np.allclose(np.array(f(x)).ravel(), net.rate_n(x), atol=1e-12)


def test_dataset_target_is_zero_for_exact_nominal_linear_plant():
    """No residual + nominal == true parameters => the learning target is ~0."""
    cfg = SamplingConfig()
    p = PatientParams(0.087, 3.4, 4200.0)
    X, G, _ = make_dataset([p], (0.087, 3.4), cfg, None, 2, seed=0)
    assert np.abs(G).max() < 1e-9


def test_dataset_target_recovers_known_residual():
    """With the nominal params == true params, the target equals the plant's own residual."""
    cfg = SamplingConfig()
    p = PatientParams(0.087, 3.4, 4200.0)
    res = PlantResidual(shift_sat=0.005, urine_gain=0.02)
    X, G, _ = make_dataset([p], (0.087, 3.4), cfg, res, 2, seed=1)
    true = np.array([res.rate_n(p, x) for x in X])
    assert np.allclose(G, true, atol=1e-9)
