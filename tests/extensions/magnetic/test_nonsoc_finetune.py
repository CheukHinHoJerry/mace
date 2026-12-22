"""Fine-tuning from a MagneticNonSOCScaleShiftMACE foundation.

Covers the three pieces run_train relies on when --foundation_model is a non-SOC
checkpoint: extract_config_mace_model reports the magnetic hyperparameters, the
inherited --m_max is keyed by atomic number so it survives any element table, and
load_foundations_elements transfers every weight so that each head of the new
(multihead) model reproduces the foundation energies and forces exactly.
"""

import argparse

import numpy as np
import pytest
import torch
from e3nn import o3

from mace.modules import (
    MagneticNonSOCScaleShiftMACE,
    MagneticScaleShiftMACE,
    interaction_classes,
)
from mace.tools.finetuning_utils import load_foundations_elements
from mace.tools.multihead_tools import inherit_magnetic_hyperparameters_from_foundation
from mace.tools.scripts_utils import (
    extract_config_mace_model,
    remove_pt_head,
    resolve_m_max,
)
from mace.tools.torch_tools import default_dtype
from mace.tools.utils import AtomicNumberTable

_RMAX = 3.0
_ZS = [26, 28]


def _build(heads=None, atomic_numbers=None, seed=1, use_one_body=True, **extra_kwargs):
    torch.manual_seed(seed)
    zs = list(atomic_numbers or _ZS)
    heads = list(heads or ["Default"])
    return MagneticNonSOCScaleShiftMACE(
        r_max=_RMAX,
        num_bessel=4,
        num_polynomial_cutoff=4,
        max_ell=2,
        interaction_cls=interaction_classes[
            "MagneticRealAgnosticNonSpinOrbitCoupledDensityInteractionBlock"
        ],
        interaction_cls_first=interaction_classes[
            "RealAgnosticDensityInteractionBlock"
        ],
        contraction_cls_first="SymmetricContraction",
        contraction_cls="NonSOCSymmetricContraction",
        num_interactions=2,
        num_elements=len(zs),
        hidden_irreps=o3.Irreps("8x0e"),
        MLP_irreps=o3.Irreps("4x0e"),
        atomic_energies=np.zeros((len(heads), len(zs))),
        avg_num_neighbors=2.0,
        atomic_numbers=zs,
        correlation=2,
        gate=torch.nn.functional.silu,
        atomic_inter_shift=[0.0] * len(heads),
        atomic_inter_scale=[1.0] * len(heads),
        m_max=[2.5, 1.5][: len(zs)],
        num_mag_radial_basis=4,
        num_mag_radial_basis_one_body=3,
        max_m_ell=1,
        use_magmom_one_body=use_one_body,
        heads=heads,
        **extra_kwargs,
    )


def _randomize_(model, seed):
    """Foundation weights must not be at their init (the one-body head starts at
    zero, for example), otherwise a broadcast that silently skips a tensor passes."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn(p.shape, generator=g, dtype=p.dtype))


def _batch(head, n_heads, seed=0, n=6):
    g = torch.Generator().manual_seed(seed)
    pos = torch.randn(n, 3, dtype=torch.float64, generator=g) * 1.2
    mag = torch.randn(n, 3, dtype=torch.float64, generator=g)
    species = torch.arange(n) % len(_ZS)
    s, d = [], []
    for i in range(n):
        for j in range(n):
            if i != j and torch.linalg.norm(pos[i] - pos[j]) < _RMAX:
                s.append(j)
                d.append(i)
    ei = torch.tensor([s, d])
    return {
        "positions": pos.clone().requires_grad_(True),
        "cell": torch.zeros(1, 3, 3),
        "batch": torch.zeros(n, dtype=torch.long),
        "ptr": torch.tensor([0, n]),
        "node_attrs": torch.nn.functional.one_hot(species, len(_ZS)).to(torch.float64),
        "edge_index": ei,
        "magmom": mag,
        "unit_shifts": torch.zeros(ei.shape[1], 3),
        "shifts": torch.zeros(ei.shape[1], 3),
        "head": torch.full((1,), head, dtype=torch.long),
        "node_heads": torch.full((n,), head, dtype=torch.long),
    }


def _eval(model, batch):
    out = model(batch, training=False, compute_force=True, compute_stress=False)
    return out["energy"].detach(), out["forces"].detach()


def test_extract_config_reports_nonsoc_magnetic_hyperparameters():
    with default_dtype(torch.float64):
        foundation = _build()
        config = extract_config_mace_model(foundation)
    assert "error" not in config
    assert config["m_max"] == [2.5, 1.5]
    assert config["max_m_ell"] == 1
    assert config["num_mag_radial_basis"] == 4
    assert config["use_magmom_one_body"] is True
    assert config["num_mag_radial_basis_one_body"] == 3
    assert config["one_body_spectral_degree"] == 0.0
    assert config["magmom_sat_scale"] == 1.0


def test_inherited_m_max_is_keyed_by_atomic_number():
    with default_dtype(torch.float64):
        foundation = _build()
    args = argparse.Namespace(m_max=None, max_m_ell=None, num_mag_radial_basis=None)
    inherited = inherit_magnetic_hyperparameters_from_foundation(args, foundation)
    assert inherited["max_m_ell"] == 1
    assert inherited["num_mag_radial_basis"] == 4
    assert inherited["num_mag_radial_basis_one_body"] == 3
    assert args.use_magmom_one_body is True
    assert args.magmom_sat_scale == 1.0
    # same table, subset, and re-ordered/larger tables all resolve without a length error
    assert resolve_m_max(args.m_max, [26, 28]) == [2.5, 1.5]
    assert resolve_m_max(args.m_max, [28]) == [1.5]
    assert resolve_m_max(args.m_max, [1, 26, 28]) == [1.0, 2.5, 1.5]


@pytest.mark.parametrize("heads", [["Default"], ["Default", "pt_head"]])
def test_every_head_reproduces_the_foundation(heads):
    with default_dtype(torch.float64):
        foundation = _build()
        _randomize_(foundation, seed=7)
        model = _build(heads=heads, seed=2)
        model = load_foundations_elements(
            model,
            foundation,
            AtomicNumberTable(_ZS),
            load_readout=True,
            default_dtype=torch.float64,
        )
        e_ref, f_ref = _eval(foundation, _batch(head=0, n_heads=1))
        for h in range(len(heads)):
            e, f = _eval(model, _batch(head=h, n_heads=len(heads)))
            assert torch.allclose(e, e_ref, atol=1e-10, rtol=0), (heads, h, e, e_ref)
            assert torch.allclose(f, f_ref, atol=1e-10, rtol=0), (heads, h)


def test_element_subset_is_refused():
    with default_dtype(torch.float64):
        foundation = _build()
        model = _build(atomic_numbers=[26])
        with pytest.raises(ValueError, match="foundation_model_elements"):
            load_foundations_elements(
                model, foundation, AtomicNumberTable([26]), load_readout=True
            )


def test_architecture_mismatch_is_reported_not_skipped():
    with default_dtype(torch.float64):
        foundation = _build()
        model = _build(use_one_body=False)  # one-body tensors absent in the new model
        with pytest.raises(ValueError, match="onebody_magmombasis_coeffs"):
            load_foundations_elements(
                model, foundation, AtomicNumberTable(_ZS), load_readout=True
            )


@pytest.mark.parametrize("keep", ["Default", "pt_head"])
def test_remove_pt_head_keeps_the_selected_head(keep):
    """A multi-head non-SOC checkpoint is cut down to one head before it is used as a
    foundation; the one-body magmom tensors carry a head axis and must be sliced too."""
    with default_dtype(torch.float64):
        heads = ["Default", "pt_head"]
        multihead = _build(heads=heads)
        _randomize_(multihead, seed=11)
        with torch.no_grad():  # distinct per-head one-body curves and E0s
            multihead.onebody_magmombasis_coeffs[..., 1] *= 3.0
            multihead.one_body_magmom_const_correction[:, 1] += 0.5
            multihead.atomic_energies_fn.atomic_energies[1] += 1.0
        single = remove_pt_head(multihead, keep)
        assert single.heads == [keep]
        assert single.onebody_magmombasis_coeffs.shape[-1] == 1
        h = heads.index(keep)
        e_ref, f_ref = _eval(multihead, _batch(head=h, n_heads=2))
        e, f = _eval(single, _batch(head=0, n_heads=1))
        assert torch.allclose(e, e_ref, atol=1e-10, rtol=0), (keep, e, e_ref)
        assert torch.allclose(f, f_ref, atol=1e-10, rtol=0)


def test_embedding_readout_is_broadcast_over_heads():
    specs = {"x": {"type": "continuous", "per": "atom", "in_dim": 1, "emb_dim": 4}}
    with default_dtype(torch.float64):
        foundation = _build(embedding_specs=specs, use_embedding_readout=True)
        _randomize_(foundation, seed=5)
        model = _build(
            heads=["Default", "pt_head"],
            seed=2,
            embedding_specs=specs,
            use_embedding_readout=True,
        )
        load_foundations_elements(
            model, foundation, AtomicNumberTable(_ZS), load_readout=True
        )
        got = model.embedding_readout.linear.weight.detach().reshape(-1, 2)
        want = foundation.embedding_readout.linear.weight.detach()
        for h in range(2):
            assert torch.equal(got[:, h], want)
        for (name, p_new), (_, p_old) in zip(
            model.joint_embedding.named_parameters(),
            foundation.joint_embedding.named_parameters(),
        ):
            assert torch.equal(p_new, p_old), name


def test_embedding_readout_adds_selected_head_energy_in_forward():
    """E(readout) - E(readout zeroed) = sum over atoms of the active head's readout."""
    specs = {"x": {"type": "continuous", "per": "atom", "in_dim": 1, "emb_dim": 4}}
    with default_dtype(torch.float64):
        model = _build(
            heads=["Default", "pt_head"], embedding_specs=specs, use_embedding_readout=True
        )
        _randomize_(model, seed=3)
        for h in range(2):
            batch = _batch(head=h, n_heads=2)
            batch["x"] = torch.linspace(-1.0, 1.0, 6).unsqueeze(-1)
            e = model(batch, training=False, compute_force=False)["energy"].detach()
            feats = model.node_embedding(batch["node_attrs"]) + model.joint_embedding(
                batch["batch"], {"x": batch["x"]}, 1
            )
            term = model.embedding_readout(feats, batch["node_heads"])[:, h].sum()
            w = model.embedding_readout.linear.weight
            saved = w.detach().clone()
            with torch.no_grad():
                w.zero_()
            e0 = model(batch, training=False, compute_force=False)["energy"].detach()
            with torch.no_grad():
                w.copy_(saved)
            assert abs(float(term)) > 1e-6
            assert torch.allclose(e - e0, term.detach().reshape(1), atol=1e-10)


def test_foundation_embedding_readout_is_not_dropped_silently():
    specs = {"x": {"type": "continuous", "per": "atom", "in_dim": 1, "emb_dim": 4}}
    with default_dtype(torch.float64):
        foundation = _build(embedding_specs=specs, use_embedding_readout=True)
        model = _build(embedding_specs=specs, use_embedding_readout=False)
        with pytest.raises(ValueError, match="embedding_readout"):
            load_foundations_elements(
                model, foundation, AtomicNumberTable(_ZS), load_readout=True
            )


def _build_soc(heads, atomic_numbers, seed):
    torch.manual_seed(seed)
    cls = interaction_classes[
        "MagneticRealAgnosticSpinOrbitCoupledDensityInteractionBlock"
    ]
    return MagneticScaleShiftMACE(
        r_max=_RMAX,
        num_bessel=4,
        num_polynomial_cutoff=4,
        max_ell=2,
        interaction_cls=cls,
        interaction_cls_first=cls,
        num_interactions=2,
        num_elements=len(atomic_numbers),
        hidden_irreps=o3.Irreps("8x0e"),
        MLP_irreps=o3.Irreps("4x0e"),
        atomic_energies=np.zeros((len(heads), len(atomic_numbers))),
        avg_num_neighbors=2.0,
        atomic_numbers=list(atomic_numbers),
        correlation=3,  # the SOC loader assumes the correlation-3 contraction layout
        gate=torch.nn.functional.silu,
        atomic_inter_shift=[0.0] * len(heads),
        atomic_inter_scale=[1.0] * len(heads),
        m_max=[2.5, 1.5][: len(atomic_numbers)],
        num_mag_radial_basis=4,
        num_mag_radial_basis_one_body=3,
        max_m_ell=1,
        use_magmom_one_body=True,
        heads=list(heads),
    )


def test_soc_loader_transfers_the_one_body_term():
    """The SOC loader rebuilds the model layer by layer and used to leave the one-body
    magmom tensors at their zero init; with use_magmom_one_body now inherited from the
    foundation they must be element-remapped and broadcast over heads like the rest."""
    with default_dtype(torch.float64):
        foundation = _build_soc(["Default"], _ZS, seed=3)
        _randomize_(foundation, seed=9)
        model = _build_soc(["Default", "pt_head"], [28], seed=4)
        load_foundations_elements(
            model, foundation, AtomicNumberTable([28]), load_readout=True
        )
        src = foundation.onebody_magmombasis_coeffs.detach()[1]  # Ni row, (basis, 1)
        got = model.onebody_magmombasis_coeffs.detach()[0]  # (basis, 2)
        for h in range(2):
            assert torch.equal(got[:, h], src[:, 0])
        corr = foundation.one_body_magmom_const_correction[1, 0]
        assert torch.equal(model.one_body_magmom_const_correction[0], corr.expand(2))
