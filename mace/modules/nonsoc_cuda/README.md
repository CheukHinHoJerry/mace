# Fused CUDA kernel for the non-SOC magnetic contraction

The correlation-3 term of `NonSOCContraction` (non-SOC magnetic MACE) dominates the cost of
the model. This optional kernel evaluates that term and its first derivative on the GPU in
fp64, with the same result as the einsum to ~1e-15 relative.

One H200, fp64, 64 channels, forward + backward (gradients for x and the centre moments):

| atoms | einsum | kernel | memory, einsum → kernel |
|---|---|---|---|
| 64 | 60 ms | 31 ms | 14.4 GB → 0.10 GB |
| 512 | 489 ms | 240 ms | 115 GB → 0.27 GB |
| 4000 | out of memory | 1.87 s | → 1.6 GB |

## Use

```python
from mace.calculators import MagneticMACECalculator
calc = MagneticMACECalculator(model_paths="Fe.model", device="cuda", default_dtype="float64",
                              enable_nonsoc_cuda_kernel=True)
```

or on a model you already have:

```python
from mace.modules.nonsoc_cuda import set_nonsoc_cuda_kernel
model = model.double().cuda().eval()
set_nonsoc_cuda_kernel(model)          # builds the extension, checks it against the einsum
```

The first call compiles the extension (about a minute; needs `nvcc`, not ninja) into
`$MACE_NONSOC_CUDA_CACHE` (default `~/.cache/mace/nonsoc_cuda/<hash>`); later calls load it.
`TORCH_CUDA_ARCH_LIST` picks the GPU architecture (default: the current GPU).

## When it is used

`NonSOCContraction.cuda_kernel_applies(x, m_center)` decides per call. The kernel runs when:

- the model is in eval mode (training differentiates the forces again; the kernel has no
  second derivative and raises if asked for one),
- the input is fp64 on a GPU,
- correlation is 3 with a scalar output and the centre-spin channel in use,
- spatial and spin features have at most l = 3 (16 components; smaller ones are zero-padded).

Otherwise the einsum runs exactly as before, so switching it on never changes results.
Energies, forces, stresses, magnetic forces and the moment SCF all work through it.

## Tests

`pytest tests/extensions/magnetic/test_nonsoc_cuda_kernel.py` — the CPU tests check the sparse
tables against the einsum and the fallback rules; the GPU tests (skipped without CUDA)
check layer and whole-model parity, gradients, `gradcheck`, the refused double backward and
the calculator option.
