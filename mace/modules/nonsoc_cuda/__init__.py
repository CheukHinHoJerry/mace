"""Optional fused CUDA kernel for the correlation-3 term of the non-SOC magnetic contraction.

The nu=3 term of NonSOCContraction (``forward_reference``) is about 97 % of the cost of a
non-SOC magnetic MACE model. This kernel evaluates it, and its first derivative, without
materialising the (spatial)^3 x (spin)^3 einsum intermediates: same numbers to ~1e-15
relative in fp64, ~2.8x faster forward, ~2x faster forward + backward, and a few hundred MB
instead of >100 GB at 1000 atoms on one H200.

Use it for evaluation (energies, forces, stresses, magnetic forces)::

    from mace.modules.nonsoc_cuda import set_nonsoc_cuda_kernel
    set_nonsoc_cuda_kernel(model)            # or MagneticMACECalculator(..., enable_nonsoc_cuda_kernel=True)

Each NonSOCContraction then uses the kernel whenever it applies and falls back to the einsum
otherwise; see ``NonSOCContraction.cuda_kernel_applies``. It never applies in training mode,
because training differentiates the forces again and the kernel has no second derivative.

The extension is compiled on first use (needs nvcc; ninja is not needed) into
``$MACE_NONSOC_CUDA_CACHE`` (default ``~/.cache/mace/nonsoc_cuda``), one folder per source,
torch, CUDA and GPU-architecture combination, and reused afterwards.
"""
import fcntl
import hashlib
import importlib.util
import os
import subprocess
import sys
import textwrap
import weakref
from pathlib import Path
from typing import Dict, List, Optional

import torch

__all__ = ["is_available", "load_extension", "set_nonsoc_cuda_kernel", "nu3", "build_tables"]

_CSRC = Path(__file__).resolve().parent / "csrc"
_SOURCES = ["nonsoc_contraction.cu", "nonsoc_contraction_binding.cpp", "nonsoc_tables.h"]
_MODULE = "mace_nonsoc_cuda_ext"
_NS = 16  # spatial and spin (l, m) components the kernel is compiled for: l <= 3 on both sides
_EXT = None
_TABLES: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


# ---------------------------------------------------------------------------------------
# Building and loading the extension
# ---------------------------------------------------------------------------------------
def is_available() -> bool:
    """True if CUDA is usable here and nvcc can be found (the extension can be built)."""
    if not torch.cuda.is_available():
        return False
    try:
        from torch.utils.cpp_extension import CUDA_HOME
    except ImportError:
        return False
    return CUDA_HOME is not None


def _arch_list() -> str:
    if os.environ.get("TORCH_CUDA_ARCH_LIST"):
        return os.environ["TORCH_CUDA_ARCH_LIST"]
    major, minor = torch.cuda.get_device_capability()
    return f"{major}.{minor}"


def _build_dir() -> Path:
    key = hashlib.sha256()
    for name in _SOURCES:
        key.update((_CSRC / name).read_bytes())
    key.update(f"{torch.__version__}|{torch.version.cuda}|{_arch_list()}|{sys.version_info[:2]}".encode())
    root = Path(os.environ.get("MACE_NONSOC_CUDA_CACHE", Path.home() / ".cache" / "mace" / "nonsoc_cuda"))
    return root / key.hexdigest()[:16]


def _import_from(directory: Path):
    for so in sorted(directory.glob(f"{_MODULE}*.so")):
        spec = importlib.util.spec_from_file_location(_MODULE, so)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    return None


def load_extension(verbose: bool = False):
    """Return the compiled extension, building it first if this combination has none yet.

    Builds with setuptools (ninja not required) in a subprocess, under a file lock so that
    several processes starting together build it once."""
    global _EXT
    if _EXT is not None:
        return _EXT
    if not is_available():
        raise RuntimeError("the non-SOC CUDA kernel needs a CUDA GPU and nvcc (CUDA_HOME); neither "
                           "torch.cuda.is_available() nor CUDA_HOME may be missing")
    directory = _build_dir()
    directory.mkdir(parents=True, exist_ok=True)
    with open(directory / ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        module = _import_from(directory)
        if module is None:
            setup = textwrap.dedent(f"""
                from setuptools import setup
                from torch.utils.cpp_extension import BuildExtension, CUDAExtension
                setup(name="{_MODULE}", ext_modules=[CUDAExtension("{_MODULE}",
                      [{str(_CSRC / _SOURCES[0])!r}, {str(_CSRC / _SOURCES[1])!r}],
                      include_dirs=[{str(_CSRC)!r}],
                      extra_compile_args={{"cxx": ["-O3", "-std=c++17"],
                                          "nvcc": ["-O3", "-std=c++17", "-lineinfo"]}})],
                      cmdclass={{"build_ext": BuildExtension.with_options(use_ninja=False)}})
            """)
            (directory / "setup.py").write_text(setup)
            env = dict(os.environ, TORCH_CUDA_ARCH_LIST=_arch_list())
            result = subprocess.run(
                [sys.executable, "setup.py", "build_ext", "--inplace"], cwd=directory, env=env,
                capture_output=not verbose, text=True)
            if result.returncode != 0:
                log = directory / "build.log"
                log.write_text((result.stdout or "") + (result.stderr or ""))
                raise RuntimeError(f"building the non-SOC CUDA kernel failed; see {log}")
            module = _import_from(directory)
        if module is None:
            raise RuntimeError(f"the non-SOC CUDA kernel built but no {_MODULE}*.so found in {directory}")
    _EXT = module
    return _EXT


# ---------------------------------------------------------------------------------------
# Sparse tables
# ---------------------------------------------------------------------------------------
class Tables(list):
    """The 27 device tables the kernel reads, with the limits they were validated against."""

    n_k = min_p = min_nc = 0


def _padded(t: torch.Tensor, n_axes: int) -> torch.Tensor:
    """Zero-pad the first n_axes axes to 16: a model with l <= 2 runs on the l <= 3 kernel
    unchanged, because the padded components only meet zero coefficients."""
    if any(size > _NS for size in t.shape[:n_axes]):
        raise ValueError(f"the non-SOC CUDA kernel supports up to 16 (l <= 3) components, got {tuple(t.shape)}")
    pad = [0, 0] * (t.dim() - n_axes)                    # F.pad lists (before, after) from the last axis
    for size in reversed(t.shape[:n_axes]):
        pad += [0, _NS - size]
    return torch.nn.functional.pad(t, pad)


def build_tables(contraction) -> Dict[str, torch.Tensor]:
    """Host-side sparse structure of the nu=3 term: the nonzeros of U (spatial) sorted by
    (k, f, j, i), the nonzeros of the merged spin tensor Um as CSR by Q, and the Q -> weight
    and Q -> centre-column maps. Exact: no coefficient is dropped."""
    b = dict(contraction.named_buffers())
    U = _padded(contraction.U_tensors(3).detach().double().cpu(), 3)            # [i, j, f, k]
    Um = _padded(b["U_magmom_merged_3"].detach().double().cpu(), 3)             # [l, m, g, Q]
    nz = U.nonzero(as_tuple=False)
    nz = nz[torch.argsort(((nz[:, 3] * _NS + nz[:, 2]) * _NS + nz[:, 1]) * _NS + nz[:, 0])]
    um = Um.reshape(_NS**3, -1).T                                               # [Q, lmg]
    q_nz = um.nonzero(as_tuple=False)
    return {
        "u_i": nz[:, 0], "u_j": nz[:, 1], "u_f": nz[:, 2], "u_k": nz[:, 3], "u_val": U[tuple(nz.T)],
        "n_k": U.shape[-1], "um_q": q_nz[:, 0], "um_t": q_nz[:, 1], "um_val": um[q_nz[:, 0], q_nz[:, 1]],
        "n_q": um.shape[0], "w_index": b["weight_index_3"].cpu(), "c_index": b["center_index_3"].cpu(),
    }


def device_tables(contraction, device) -> Tables:
    """The 27 int32/float64 tables in the order the binding expects (nonsoc_tables.h),
    validated once, cached per contraction and device."""
    per_device = _TABLES.setdefault(contraction, {})
    key = str(device)
    if key in per_device:
        return per_device[key]
    t = build_tables(contraction)
    K = t["n_k"]
    rows = list(zip(t["u_k"].tolist(), t["u_f"].tolist(), t["u_j"].tolist()))
    kf, kfj, kf_ptr, kfj_ptr, kfji_ptr = [], [], [0], [0], [0]
    counts: Dict[tuple, int] = {}
    for r in rows:
        counts[r] = counts.get(r, 0) + 1
    by_k: Dict[int, Dict[int, List[int]]] = {}
    for (k, f, j) in counts:
        by_k.setdefault(k, {}).setdefault(f, []).append(j)
    for k in range(K):
        for f in sorted(by_k.get(k, {})):
            kf.append(f)
            for j in sorted(by_k[k][f]):
                kfj.append(j)
                kfji_ptr.append(kfji_ptr[-1] + counts[(k, f, j)])
            kfj_ptr.append(len(kfj))
        kf_ptr.append(len(kf))
    q_ptr = torch.zeros(t["n_q"] + 1, dtype=torch.long)
    q_ptr[1:] = torch.cumsum(torch.bincount(t["um_q"], minlength=t["n_q"]), 0)
    order = torch.argsort(t["um_t"] * t["n_q"] + t["um_q"])
    t_ptr = torch.zeros(_NS**3 + 1, dtype=torch.long)
    t_ptr[1:] = torch.cumsum(torch.bincount(t["um_t"], minlength=_NS**3), 0)

    n_p = contraction.merged_weights["nu3"].shape[2]
    n_c = int(t["c_index"].max()) + 1

    def require(ok, message):
        if not ok:
            raise ValueError(f"non-SOC CUDA kernel tables: {message}")

    require(all(kfj_ptr[i + 1] - kfj_ptr[i] <= _NS for i in range(len(kf))), "more than 16 j per (k, f)")
    require(int(t["w_index"].max()) < n_p and int(t["w_index"].min()) >= 0, "weight index out of range")
    require(bool((t["um_q"][1:] >= t["um_q"][:-1]).all()), "spin nonzeros not sorted by Q")
    require(max(len(t["um_t"]), len(t["u_i"])) < 2**31, "tables too large for int32")

    i32 = lambda v: torch.as_tensor(v).to(device=device, dtype=torch.int32).contiguous()
    f64 = lambda v: torch.as_tensor(v).to(device=device, dtype=torch.float64).contiguous()
    tables = Tables([
        i32(kf_ptr), i32(kf), i32(kfj_ptr), i32(kfj), i32(kfji_ptr), i32(t["u_i"]), f64(t["u_val"]),
        i32(q_ptr), i32(t["um_t"]), f64(t["um_val"]),
        i32(t_ptr), i32(t["um_q"][order]), f64(t["um_val"][order]),
        i32(t["w_index"]), i32(t["c_index"]),
        *map(i32, _owner_csr(t["c_index"])), *map(i32, _owner_csr(t["w_index"])),
        *_sell_by_q(t, device), *_sell_by_triple(t, order, t_ptr, device),
    ])
    tables.n_k, tables.min_p, tables.min_nc = K, n_p, n_c
    per_device[key] = tables
    return tables


def _owner_csr(owner: torch.Tensor):
    """Q grouped by owner (centre column or weight row), for the backward's destination-owned
    reductions: ptr [n+1] and the Q of each group in ascending order."""
    owner = owner.cpu().long()
    n = int(owner.max()) + 1
    ptr = torch.zeros(n + 1, dtype=torch.long)
    ptr[1:] = torch.cumsum(torch.bincount(owner, minlength=n), 0)
    return ptr, torch.argsort(owner * owner.numel() + torch.arange(owner.numel()))


def _sell(rows, device):
    """Sliced ELL with slices of 32 rows (one warp): entry j of row r is stored at
    ptr[r // 32] + 32 j + r % 32, padded with (index 0, value 0) to the slice's longest row,
    so a warp reads 32 consecutive entries per step. rows: (index, value) per row, in order."""
    ptr, idx, val = [0], [], []
    for s0 in range(0, len(rows), 32):
        block = rows[s0:s0 + 32]
        width = max((len(r[0]) for r in block), default=0)
        ii = torch.zeros(width, 32, dtype=torch.long)
        vv = torch.zeros(width, 32, dtype=torch.float64)
        for lane, (ri, rv) in enumerate(block):
            ii[: len(ri), lane] = ri
            vv[: len(rv), lane] = rv
        idx.append(ii.reshape(-1))
        val.append(vv.reshape(-1))
        ptr.append(ptr[-1] + 32 * width)
    as_i32 = lambda v: torch.as_tensor(v).to(device=device, dtype=torch.int32).contiguous()
    return as_i32(ptr), as_i32(torch.cat(idx)), torch.cat(val).to(device).contiguous()


def _sorted_sell(rows, device):
    """_sell of the rows sorted by length (longest first: little padding), plus the
    permutation (sorted row -> original row)."""
    perm = torch.argsort(-torch.tensor([len(r[0]) for r in rows]), stable=True)
    ptr, idx, val = _sell([rows[int(p)] for p in perm], device)
    return ptr, idx, val, perm.to(device=device, dtype=torch.int32)


def _sell_by_q(t, device):
    """Spin projection by Q for the H gathers; index = padded C address t + t // 16."""
    q, tt, v = t["um_q"].cpu(), t["um_t"].cpu(), t["um_val"].cpu().double()
    rows = [(tt[q == r] + (tt[q == r] >> 4), v[q == r]) for r in range(t["n_q"])]
    return _sorted_sell(rows, device)


def _sell_by_triple(t, order, t_ptr, device):
    """Spin projection by triple for the backward's Cbar gather; index = Q."""
    tq, tv = t["um_q"].cpu()[order], t["um_val"].cpu().double()[order]
    rows = [(tq[int(t_ptr[r]):int(t_ptr[r + 1])], tv[int(t_ptr[r]):int(t_ptr[r + 1])]) for r in range(_NS**3)]
    return _sorted_sell(rows, device)


# ---------------------------------------------------------------------------------------
# The nu=3 term as an autograd Function
# ---------------------------------------------------------------------------------------
class _Nu3(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, W, centre, species, tables):  # pylint: disable=arguments-differ
        ext = load_extension()
        x, W, centre, species = x.contiguous(), W.contiguous(), centre.contiguous(), species.contiguous()
        partial = ext.nu3_forward(x, W, species, centre, tables)
        ctx.save_for_backward(x, W, centre, species)
        ctx.tables = tables
        return partial.sum(-1)

    @staticmethod
    def backward(ctx, grad_out):  # pylint: disable=arguments-differ
        x, W, centre, species = ctx.saved_tensors
        # The first derivative is itself an autograd Function whose own backward raises, so
        # differentiating the forces (create_graph=True, e.g. a force loss) fails loudly
        # instead of silently dropping this term's second derivative.
        gx, gW, gc = _Nu3Backward.apply(x, W, centre, species, grad_out, ctx.tables,
                                        ctx.needs_input_grad[0], ctx.needs_input_grad[1],
                                        ctx.needs_input_grad[2])
        return gx, gW, gc, None, None


class _Nu3Backward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, W, centre, species, grad_out, tables, want_x, want_w, want_c):  # pylint: disable=arguments-differ
        dx, dc, dw = load_extension().nu3_backward(
            x, W, species, centre, grad_out.contiguous(), tables, want_w, 0)
        gx = dx.sum(2).view_as(x) if want_x else None
        gc = dc.sum((1, 2)) if want_c else None
        gW = None
        if want_w:  # dw[b, a, k, P] -> W[species, k, P, a]
            gW = torch.zeros_like(W).index_add_(0, species, dw.permute(0, 2, 3, 1).contiguous())
        return gx, gW, gc

    @staticmethod
    def backward(ctx, *grads):  # pylint: disable=arguments-differ
        raise RuntimeError(
            "the non-SOC CUDA kernel has no second derivative (differentiating forces or "
            "magnetic forces again, e.g. for a force loss); switch it off with "
            "set_nonsoc_cuda_kernel(model, False) or use model.train()")


def nu3(contraction, x: torch.Tensor, centre_cols: torch.Tensor, species: torch.Tensor) -> torch.Tensor:
    """The nu=3 term of ``contraction.forward_reference`` for a scalar output, [nodes, channels].

    x: [nodes, channels, spatial lm, spin lm] (padded to 16 x 16 here if smaller);
    centre_cols: [nodes, 1 + centre attributes] = [1, m_center]; species: [nodes] int64."""
    s, m = x.shape[-2:]
    if s != _NS or m != _NS:
        x = torch.nn.functional.pad(x, (0, _NS - m, 0, _NS - s))
    tables = device_tables(contraction, x.device)
    W = contraction.merged_weights["nu3"]
    if centre_cols.shape[1] < tables.min_nc:
        raise ValueError(f"centre has {centre_cols.shape[1]} columns, the tables need {tables.min_nc}")
    return _Nu3.apply(x, W, centre_cols.to(x.dtype), species.to(torch.int64), tables)


# ---------------------------------------------------------------------------------------
# Switching it on
# ---------------------------------------------------------------------------------------
def set_nonsoc_cuda_kernel(model: torch.nn.Module, enabled: bool = True, check: bool = True) -> int:
    """Use (or stop using) the CUDA kernel in every NonSOCContraction of ``model``.

    Returns the number of contractions switched. With ``enabled``, builds the extension now;
    with ``check`` as well, and the model already on a GPU in float64, compares one
    contraction against the einsum on random inputs, so a broken build fails here rather than
    inside a simulation. Move the model to the GPU and to float64 first to get the check."""
    from mace.modules.symmetric_contraction_nonsoc import NonSOCContraction

    contractions = [m for m in model.modules() if isinstance(m, NonSOCContraction)]
    if enabled:
        load_extension()
    for c in contractions:
        c.use_cuda_kernel = bool(enabled)
    if enabled and check:
        usable = [c for c in contractions if c.correlation == 3 and c.out_lmax == 0
                  and c.merged_weights["nu3"].is_cuda and c.merged_weights["nu3"].dtype == torch.float64]
        if usable:
            self_check(usable[0])
    return len(contractions)


def self_check(contraction, nodes: int = 3, tolerance: float = 1e-10) -> float:
    """Relative difference between the kernel and the einsum on random inputs on the GPU (the
    value and the gradient with respect to x, in fp64). Raises if it exceeds ``tolerance``."""
    c = contraction
    W = c.merged_weights["nu3"]
    if not W.is_cuda or W.dtype != torch.float64:
        raise ValueError("self_check needs the contraction on a CUDA device in float64 "
                         "(the kernel only runs there)")
    gen = torch.Generator().manual_seed(0)
    shape = (nodes, c.num_features, c.U_tensors(1).shape[0], c.U_magmom_tensors(1).shape[0])
    n_c = int(dict(c.named_buffers())["center_index_3"].max())
    x = torch.randn(*shape, generator=gen, dtype=torch.float64).to(W.device).requires_grad_(True)
    m_center = torch.randn(nodes, n_c, generator=gen, dtype=torch.float64).to(W.device)
    y = torch.zeros(nodes, W.shape[0], dtype=torch.float64, device=W.device)
    y[:, 0] = 1
    with torch.enable_grad():
        ref = c.forward_reference(x, y, m_center)
        (gref,) = torch.autograd.grad(ref.sum(), x)
        new = c._forward_cuda_kernel(x, y, m_center)  # pylint: disable=protected-access
        (gnew,) = torch.autograd.grad(new.sum(), x)
    err = max(float((new - ref).abs().max() / ref.abs().max().clamp_min(1e-300)),
              float((gnew - gref).abs().max() / gref.abs().max().clamp_min(1e-300)))
    if err > tolerance:
        raise RuntimeError(f"non-SOC CUDA kernel self-check failed: relative difference {err:.2e}")
    return err


def kernel_options(x: torch.Tensor) -> Optional[str]:
    """Why the kernel cannot run on x, or None if it can (used by NonSOCContraction)."""
    if not x.is_cuda:
        return "input not on a CUDA device"
    if x.dtype != torch.float64:
        return "the kernel is fp64 only"
    if x.shape[-2] > _NS or x.shape[-1] > _NS:
        return "more than 16 (l <= 3) spatial or spin components"
    return None
