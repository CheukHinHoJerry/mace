"""Product-basis radial variants of the non-SOC envelope block.

ProductRadial: r and m TP weights each linear in R_n(r) M_k(|m_j|); JointRadial: r weights
linear in R_n M_k, m weights one learned vector; LowRankRadial: rank-Q factorisation of
the product head. All keep the parent's single envelope on the r weights."""
import numpy as np
import pytest
import torch

from mace.modules.blocks import LowRankProductRadial, ProductRadial
from mace.modules.extensions import MagneticNonSOCScaleShiftMACE
from mace.tools.torch_tools import default_dtype

from .test_nonsoc_cutoff_continuity import (
    _MAG,
    _POS01,
    _RMAX,
    _batch,
    _build_kwargs,
    _energy,
    _step,
)

_VARIANTS = [
    "MagneticRealAgnosticNonSpinOrbitCoupledDensityEnvelopeProductRadialInteractionBlock",
    "MagneticRealAgnosticNonSpinOrbitCoupledDensityEnvelopeJointRadialInteractionBlock",
    "MagneticRealAgnosticNonSpinOrbitCoupledDensityEnvelopeLowRankRadialInteractionBlock",
]
_POS4 = np.array([[0, 0, 0], [-2.0, 0.3, 0.1], [1.5, 0.4, -0.2], [0.3, 1.7, 0.5]])
_MAG4 = np.vstack([_MAG, [[0.3, -0.2, 1.9]]])


def _build(name, seed=1):
    from mace.modules import interaction_classes

    torch.manual_seed(seed)
    kw = _build_kwargs(name)
    kw["interaction_cls"] = interaction_classes[name]
    return MagneticNonSOCScaleShiftMACE(**kw)


def _rotation(seed):
    q, r = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    return q if np.linalg.det(q) > 0 else -q


def _e(model, pos, mag):
    out = model(_batch(pos, mag), training=False, compute_force=False, compute_stress=False)
    return float(out["energy"])


@pytest.mark.parametrize("name", _VARIANTS)
@pytest.mark.parametrize("seed", [1, 2])
def test_continuous_at_cutoff(name, seed):
    with default_dtype(torch.float64):
        model = _build(name, seed)
        assert abs(_step(model)) < 1e-10
        assert abs(_step(model, _MAG * 0.0)) < 1e-10
        mag = _MAG.copy()
        mag[2] *= -1
        assert abs(_step(model, mag)) < 1e-10


@pytest.mark.parametrize("name", _VARIANTS)
def test_force_continuous_at_cutoff(name):
    with default_dtype(torch.float64):
        model = _build(name)
        f = [model(_batch(np.vstack([_POS01, [[d, 0.0, 0.0]]]), _MAG), training=False,
                   compute_force=True)["forces"] for d in (_RMAX - 1e-6, _RMAX + 1e-6)]
    assert torch.allclose(f[0], f[1], atol=1e-8), (f[0] - f[1]).abs().max()


@pytest.mark.parametrize("name", _VARIANTS)
def test_independent_space_and_spin_rotations_and_time_reversal(name):
    """Non-SOC: E(Q r, m) = E(r, S m) = E(r, -m) = E(r, m), Q in O(3), S in SO(3)."""
    with default_dtype(torch.float64):
        model = _build(name)
        e = _e(model, _POS4, _MAG4)
        q = _rotation(3) * -1.0  # an improper rotation of space
        s = _rotation(4)
        assert _e(model, _POS4 @ q.T, _MAG4) == pytest.approx(e, abs=1e-10, rel=0)
        assert _e(model, _POS4, _MAG4 @ s.T) == pytest.approx(e, abs=1e-10, rel=0)
        assert _e(model, _POS4 @ q.T, _MAG4 @ s.T) == pytest.approx(e, abs=1e-10, rel=0)
        assert _e(model, _POS4, -_MAG4) == pytest.approx(e, abs=1e-10, rel=0)


@pytest.mark.parametrize("name", _VARIANTS)
def test_energy_depends_on_moment_size_and_relative_angle(name):
    with default_dtype(torch.float64):
        model = _build(name)
        e = _e(model, _POS4, _MAG4)
        assert abs(_e(model, _POS4, _MAG4 * 0.8) - e) > 1e-8
        tilted = _MAG4.copy()
        tilted[0] = _rotation(5) @ tilted[0]
        assert abs(_e(model, _POS4, tilted) - e) > 1e-8


@pytest.mark.parametrize("name", _VARIANTS)
def test_magnetic_forces_and_receiver_pooling(name, monkeypatch):
    from mace.modules.blocks import (
        MagneticRealAgnosticNonSpinOrbitCoupledDensityEnvelopeInteractionBlock as B,
    )

    out = {}
    with default_dtype(torch.float64):
        model = _build(name)
        for flag in (False, True):
            monkeypatch.setattr(B, "pool_by_receiver", flag)
            o = model(_batch(_POS4, _MAG4), training=True, compute_magforces=True)
            out[flag] = [o[k].detach() for k in ("energy", "forces", "magforces")]
    for a, b in zip(out[False], out[True]):
        assert torch.isfinite(a).all()
        torch.testing.assert_close(a, b, atol=1e-12, rtol=0)


def test_product_radial_is_the_explicit_contraction():
    torch.manual_seed(0)
    with default_dtype(torch.float64):
        head = ProductRadial(10, 8, 7)
        r, m = torch.randn(5, 10), torch.randn(5, 8)
        w = head.weight.reshape(7, 10, 8)
        assert torch.allclose(head(torch.cat([r, m], -1)), torch.einsum("pnk,en,ek->ep", w, r, m), atol=1e-13)


def test_heads_accept_no_edges():
    with default_dtype(torch.float64):
        for head in (ProductRadial(10, 8, 7), LowRankProductRadial(10, 8, 7, rank=4)):
            assert head(torch.zeros(0, 18)).shape == (0, 7)


def test_low_rank_equals_its_dense_reconstruction():
    torch.manual_seed(0)
    with default_dtype(torch.float64):
        head = LowRankProductRadial(10, 8, 7, rank=4)
        dense = torch.einsum("pa,an,ak->pnk", head.output_proj, head.radial_proj, head.moment_proj)
        r, m = torch.randn(5, 10), torch.randn(5, 8)
        assert torch.allclose(head(torch.cat([r, m], -1)), torch.einsum("pnk,en,ek->ep", dense, r, m), atol=1e-13)


def test_joint_radial_spin_weights_do_not_depend_on_the_edge():
    with default_dtype(torch.float64):
        block = _build(_VARIANTS[1]).interactions[1]
        n = block.edge_feats_irreps.dim + block.magmom_node_inv_feats_irreps.dim
        w_m = block.conv_tp_m_weights(torch.randn(6, n))
        assert torch.equal(w_m, w_m[:1].expand_as(w_m))


@pytest.mark.parametrize("name", _VARIANTS)
def test_parameter_count_is_reported(name):
    """Not a constraint: records how the product heads change the parameter count."""
    with default_dtype(torch.float64):
        base = _build("MagneticRealAgnosticNonSpinOrbitCoupledDensityEnvelopeInteractionBlock")
        new = _build(name)
        n_base = sum(p.numel() for p in base.interactions[1].parameters())
        n_new = sum(p.numel() for p in new.interactions[1].parameters())
    print(f"{name}: interaction parameters {n_new} (concatenation MLP block: {n_base})")
    assert n_new > 0
