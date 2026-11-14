"""The fused CUDA kernel for the nu=3 term of the non-SOC contraction (mace.modules.nonsoc_cuda).

CPU tests (always run): the sparse tables reproduce the einsum exactly, and the switch never
changes results where the kernel does not apply. GPU tests (skipped without CUDA and nvcc):
layer and whole-model parity with the einsum in fp64, gradients, double backward refused,
the calculator option."""
import numpy as np
import pytest
import torch
from e3nn import o3

from mace.modules import nonsoc_cuda
from mace.modules.symmetric_contraction_nonsoc import NonSOCContraction
from mace.tools.torch_tools import default_dtype

needs_cuda = pytest.mark.skipif(not nonsoc_cuda.is_available(), reason="needs a CUDA GPU and nvcc")

_TOL = 1e-11  # relative; the kernel only reorders an exact fp64 sum


def _contraction(max_ell=3, max_m_ell=3, nf=8, num_elements=2):
    irreps = "+".join(f"{nf}x{l}{'e' if l % 2 == 0 else 'o'}" for l in range(max_ell + 1))
    magmom = "+".join(f"1x{l}{'e' if l % 2 == 0 else 'o'}" for l in range(max_m_ell + 1))
    with default_dtype(torch.float64):
        torch.manual_seed(0)
        c = NonSOCContraction(
            irreps_in=o3.Irreps(irreps), irrep_out=o3.Irreps("0e"), correlation=3,
            num_elements=num_elements, magmom_irreps=o3.Irreps(magmom),
        )
        for p in c.parameters():  # random, not the near-zero initialisation
            p.data.normal_()
    return c.eval()


def _inputs(c, nodes, device="cpu", seed=1):
    gen = torch.Generator().manual_seed(seed)
    s, m = c.U_tensors(1).shape[0], c.U_magmom_tensors(1).shape[0]
    n_elem = c.merged_weights["nu3"].shape[0]
    n_c = int(dict(c.named_buffers())["center_index_3"].max())
    x = torch.randn(nodes, c.num_features, s, m, generator=gen, dtype=torch.float64)
    y = torch.nn.functional.one_hot(torch.randint(0, n_elem, (nodes,), generator=gen), n_elem).double()
    m_center = torch.randn(nodes, n_c, generator=gen, dtype=torch.float64)
    return x.to(device), y.to(device), m_center.to(device)


def _rel(a, b):
    return float((a - b).abs().max() / b.abs().max().clamp_min(1e-300))


def _nu3_reference(c, x, y, m_center):
    return c.forward_reference(x, y, m_center) - c.forward_reference(x, y, m_center, max_nu=2)


def _nu3_from_tables(c, x, y, m_center):
    """The kernel's algorithm in plain PyTorch, reading only build_tables(): spatial-first
    (A = U x, B = A x, C = B x), then the spin projection and the weighted sum."""
    t = nonsoc_cuda.build_tables(c)
    x = torch.nn.functional.pad(x, (0, 16 - x.shape[-1], 0, 16 - x.shape[-2]))
    B, A = x.shape[:2]
    species = torch.argmax(y, dim=-1)
    v = torch.cat([torch.ones(B, 1, dtype=x.dtype), m_center], 1)[:, t["c_index"]]
    wq = c.merged_weights["nu3"][species][:, :, t["w_index"], :]
    out = torch.zeros(B, A, dtype=x.dtype)
    for k in range(t["n_k"]):
        sel = t["u_k"] == k
        if not sel.any():
            continue
        i, j, f, val = t["u_i"][sel], t["u_j"][sel], t["u_f"][sel], t["u_val"][sel]
        prod = (val[None, None, :, None] * x[:, :, i, :])[..., :, None] * x[:, :, j, None, :]
        C = torch.einsum("banlm,bang->balmg", prod, x[:, :, f, :]).reshape(B, A, -1)
        H = torch.zeros(B, A, t["n_q"], dtype=x.dtype).index_add_(2, t["um_q"], C[:, :, t["um_t"]] * t["um_val"])
        out = out + torch.einsum("baq,bqa,bq->ba", H, wq[:, k], v)
    return out


# ----------------------------------------------------------------------------------------
# CPU: tables and fallbacks
# ----------------------------------------------------------------------------------------
@pytest.mark.parametrize("max_ell,max_m_ell", [(3, 3), (2, 2), (2, 3)])
def test_tables_reproduce_the_einsum(max_ell, max_m_ell):
    """build_tables keeps every coefficient: the kernel's algorithm on the tables equals the
    einsum, including when l < 3 sizes are zero-padded to 16."""
    c = _contraction(max_ell, max_m_ell)
    x, y, m_center = _inputs(c, nodes=4)
    with torch.no_grad():
        assert _rel(_nu3_from_tables(c, x, y, m_center), _nu3_reference(c, x, y, m_center)) < _TOL


def test_switch_off_by_default_and_ignored_on_cpu():
    c = _contraction(2, 2)
    assert c.use_cuda_kernel is False
    x, y, m_center = _inputs(c, nodes=3)
    ref = c(x, y, m_center)
    c.use_cuda_kernel = True
    assert not c.cuda_kernel_applies(x, m_center)
    assert torch.equal(c(x, y, m_center), ref)


def test_kernel_never_applies_in_training_or_without_centre_spin():
    c = _contraction(2, 2)
    x, _, m_center = _inputs(c, nodes=2)
    c.use_cuda_kernel = True
    c.train()
    assert not c.cuda_kernel_applies(x, m_center)
    c.eval()
    assert not c.cuda_kernel_applies(x, None)


def test_old_pickles_without_the_attribute_still_run():
    c = _contraction(2, 2)
    x, y, m_center = _inputs(c, nodes=2)
    ref = c(x, y, m_center)
    del c.use_cuda_kernel
    assert torch.equal(c(x, y, m_center), ref)


def test_calculator_rejects_incompatible_options():
    from mace.calculators import MagneticMACECalculator

    with pytest.raises(ValueError, match="enable_nonsoc_cuda_kernel"):
        MagneticMACECalculator(models=torch.nn.Linear(1, 1), enable_nonsoc_cuda_kernel=True, enable_cueq=True)


# ----------------------------------------------------------------------------------------
# GPU: parity, gradients, model, calculator
# ----------------------------------------------------------------------------------------
@needs_cuda
@pytest.mark.parametrize("max_ell,max_m_ell", [(3, 3), (2, 2)])
@pytest.mark.parametrize("nodes", [1, 5, 37])
def test_layer_parity_value_and_gradients(max_ell, max_m_ell, nodes):
    c = _contraction(max_ell, max_m_ell).cuda()
    x, y, m_center = _inputs(c, nodes, "cuda")
    x.requires_grad_(True)
    m_center.requires_grad_(True)
    W = c.merged_weights["nu3"]
    g = torch.randn(nodes, c.num_features, dtype=torch.float64, device="cuda")

    c.use_cuda_kernel = False
    ref = c(x, y, m_center)
    rx, rc, rw = torch.autograd.grad((ref * g).sum(), (x, m_center, W))
    c.use_cuda_kernel = True
    assert c.cuda_kernel_applies(x, m_center)
    new = c(x, y, m_center)
    nx, nc, nw = torch.autograd.grad((new * g).sum(), (x, m_center, W))

    for name, a, b in (("out", new, ref), ("dx", nx, rx), ("dcentre", nc, rc), ("dW", nw, rw)):
        assert _rel(a, b) < _TOL, f"{name}: {_rel(a, b):.2e}"


@needs_cuda
def test_gradcheck():
    c = _contraction(2, 2, nf=2).cuda()
    c.use_cuda_kernel = True
    x, y, m_center = _inputs(c, 2, "cuda")
    # nondet_tol: the backward sums with atomics in shared memory, so repeated backward
    # passes differ in the last bits (summation order); the values themselves are checked.
    assert torch.autograd.gradcheck(lambda a, b: c(a, y, b), (x.requires_grad_(), m_center.requires_grad_()),
                                    nondet_tol=1e-12)


@needs_cuda
def test_double_backward_is_refused():
    """Training differentiates the forces; the kernel has no second derivative and must say so
    rather than return a wrong one."""
    c = _contraction(2, 2).cuda()
    c.use_cuda_kernel = True
    x, y, m_center = _inputs(c, 3, "cuda")
    x.requires_grad_(True)
    (gx,) = torch.autograd.grad(c(x, y, m_center).sum(), x, create_graph=True)
    with pytest.raises(RuntimeError, match="no second derivative"):
        torch.autograd.grad(gx.sum(), x)
    # without create_graph the first derivative works as usual
    (gx,) = torch.autograd.grad(c(x, y, m_center).sum(), x)
    assert torch.isfinite(gx).all()


@needs_cuda
def test_self_check_and_switch():
    c = _contraction(3, 3).cuda()
    model = torch.nn.Sequential(c)
    assert nonsoc_cuda.set_nonsoc_cuda_kernel(model) == 1
    assert c.use_cuda_kernel
    assert nonsoc_cuda.self_check(c) < _TOL
    assert nonsoc_cuda.set_nonsoc_cuda_kernel(model, enabled=False) == 1
    assert not c.use_cuda_kernel


@needs_cuda
def test_fp32_falls_back_to_the_einsum():
    c = _contraction(2, 2).cuda().float()
    x, y, m_center = _inputs(c, 3, "cuda")
    x, y, m_center = x.float(), y.float(), m_center.float()
    c.use_cuda_kernel = True
    assert not c.cuda_kernel_applies(x, m_center)
    c.use_cuda_kernel = False
    ref = c(x, y, m_center)
    c.use_cuda_kernel = True
    assert torch.equal(c(x, y, m_center), ref)


def _model(max_ell=3, max_m_ell=3):
    from mace.modules import interaction_classes
    from mace.modules.extensions import MagneticNonSOCScaleShiftMACE

    torch.manual_seed(1)
    with default_dtype(torch.float64):
        return MagneticNonSOCScaleShiftMACE(
            r_max=4.0, num_bessel=4, num_polynomial_cutoff=4, max_ell=max_ell,
            interaction_cls=interaction_classes[
                "MagneticRealAgnosticNonSpinOrbitCoupledDensityInteractionBlock"],
            interaction_cls_first=interaction_classes["RealAgnosticDensityInteractionBlock"],
            contraction_cls_first="SymmetricContraction", contraction_cls="NonSOCSymmetricContraction",
            num_interactions=2, num_elements=1, hidden_irreps=o3.Irreps("8x0e"),
            MLP_irreps=o3.Irreps("4x0e"), atomic_energies=np.zeros(1), avg_num_neighbors=2.0,
            atomic_numbers=[26], correlation=3, gate=torch.nn.functional.silu,
            atomic_inter_shift=0.0, atomic_inter_scale=1.0, m_max=[3.0], num_mag_radial_basis=4,
            num_mag_radial_basis_one_body=4, max_m_ell=max_m_ell, use_magmom_one_body=False,
        ).double().cuda().eval()


def _fe_cell():
    from ase.build import bulk

    atoms = bulk("Fe", "bcc", a=2.85, cubic=True) * (2, 2, 2)
    rng = np.random.default_rng(0)
    atoms.rattle(0.05, seed=1)
    atoms.arrays["REF_magmom"] = rng.normal(size=(len(atoms), 3)) + np.array([0, 0, 2.2])
    return atoms


def _calculator(model, scf, flag):
    from mace.calculators import MagneticMACECalculator
    from mace.modules import MagneticSCFMACE

    wrapped = MagneticSCFMACE(model, use_scf=scf, n_scf_step=20, scf_step_size=0.05, scf_tol=1e-8)
    return MagneticMACECalculator(models=wrapped, device="cuda", default_dtype="float64",
                                  enable_nonsoc_cuda_kernel=flag)


@needs_cuda
def test_model_energy_forces_stress_magforces_match():
    """Whole model (16 x 16 per channel: max_ell = max_m_ell = 3), 16-atom bcc Fe cell."""
    model = _model()
    calc = _calculator(model, scf=False, flag=False)
    graph = calc._atoms_to_batch(_fe_cell()).to_dict()  # pylint: disable=protected-access
    out = {}
    for flag in (False, True):
        nonsoc_cuda.set_nonsoc_cuda_kernel(model, enabled=flag)
        inputs = {k: v.clone() if torch.is_tensor(v) else v for k, v in graph.items()}
        res = model(inputs, compute_force=True, compute_stress=True, compute_magforces=True)
        out[flag] = {k: res[k].detach() for k in ("energy", "node_energy", "forces", "stress", "magforces")}
    nonsoc_cuda.set_nonsoc_cuda_kernel(model, enabled=False)
    for key, ref in out[False].items():
        assert _rel(out[True][key], ref) < 1e-10, f"{key}: {_rel(out[True][key], ref):.2e}"


@needs_cuda
@pytest.mark.parametrize("scf", [False, True])
def test_calculator_option(scf):
    """MagneticMACECalculator(enable_nonsoc_cuda_kernel=True): same energy, forces, stress and
    (with the moment SCF) the same relaxed moments."""
    model = _model()
    results = {}
    for flag in (False, True):
        atoms = _fe_cell()
        atoms.calc = _calculator(model, scf, flag)
        results[flag] = {"energy": np.atleast_1d(atoms.get_potential_energy()), "forces": atoms.get_forces(),
                         "stress": atoms.get_stress()}
        if scf:
            results[flag]["moments"] = atoms.calc.results["MACE_magmoms"]
        nonsoc_cuda.set_nonsoc_cuda_kernel(model, enabled=False, check=False)
    # With the SCF, last-bit differences are carried through an L-BFGS that stops at a
    # gradient of 1e-8, so the relaxed moments, and with them the forces, agree to ~1e-8.
    tolerance = 1e-6 if scf else 1e-9
    for key, ref in results[False].items():
        new, ref = torch.as_tensor(results[True][key]), torch.as_tensor(ref)
        assert _rel(new, ref) < tolerance, f"{key}: {_rel(new, ref):.2e}"
