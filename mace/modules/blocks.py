# pylint: disable=too-many-lines
###########################################################################################
# Elementary Block for Building O(3) Equivariant Higher Order Message Passing Neural Network
# Authors: Ilyes Batatia, Gregor Simm
# This program is distributed under the MIT License (see MIT.md)
###########################################################################################
# pylint: disable=too-many-lines

import itertools
from abc import abstractmethod
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import torch.nn.functional
from e3nn import nn, o3
from e3nn.util.jit import compile_mode

from mace.modules.gate import GatedEquivariantBlock
from mace.modules.wrapper_ops import (
    CuEquivarianceConfig,
    FullyConnectedTensorProduct,
    Linear,
    OEQConfig,
    SymmetricContractionWrapper,
    TensorProduct,
    get_layout,
)
from mace.tools.compile import simplify_if_compile
from mace.tools.scatter import scatter_sum
from mace.tools.utils import LAMMPS_MP

from .irreps_tools import (
    inverse_reshape_irreps,
    mask_head,
    reshape_irreps,
    tp_out_irreps_with_instructions,
)
from .radial import (
    AgnesiTransform,
    BesselBasis,
    ChebychevBasis,
    GaussianBasis,
    PolynomialCutoff,
    RadialMLP,
    SoftTransform,
)
from .symmetric_contraction_nonsoc import NonSOCSymmetricContraction


@compile_mode("script")
class LinearNodeEmbeddingBlock(torch.nn.Module):
    def __init__(
        self,
        irreps_in: o3.Irreps,
        irreps_out: o3.Irreps,
        cueq_config: Optional[CuEquivarianceConfig] = None,
    ):
        super().__init__()
        self.linear = Linear(
            irreps_in=irreps_in, irreps_out=irreps_out, cueq_config=cueq_config
        )

    def forward(
        self,
        node_attrs: torch.Tensor,
    ) -> torch.Tensor:  # [n_nodes, irreps]
        return self.linear(node_attrs)


@compile_mode("script")
class LinearReadoutBlock(torch.nn.Module):
    def __init__(
        self,
        irreps_in: o3.Irreps,
        irrep_out: o3.Irreps = o3.Irreps("0e"),
        cueq_config: Optional[CuEquivarianceConfig] = None,
        oeq_config: Optional[OEQConfig] = None,  # pylint: disable=unused-argument
    ):
        super().__init__()
        self.linear = Linear(
            irreps_in=irreps_in, irreps_out=irrep_out, cueq_config=cueq_config
        )

    def forward(
        self,
        x: torch.Tensor,
        heads: Optional[torch.Tensor] = None,  # pylint: disable=unused-argument
    ) -> torch.Tensor:  # [n_nodes, irreps]  # [..., ]
        return self.linear(x)  # [n_nodes, 1]


@compile_mode("script")
class NonLinearReadoutBlock(torch.nn.Module):
    def __init__(
        self,
        irreps_in: o3.Irreps,
        MLP_irreps: o3.Irreps,
        gate: Optional[Callable],
        irrep_out: o3.Irreps = o3.Irreps("0e"),
        num_heads: int = 1,
        cueq_config: Optional[CuEquivarianceConfig] = None,
        oeq_config: Optional[OEQConfig] = None,  # pylint: disable=unused-argument
    ):
        super().__init__()
        self.hidden_irreps = MLP_irreps
        self.num_heads = num_heads
        self.linear_1 = Linear(
            irreps_in=irreps_in, irreps_out=self.hidden_irreps, cueq_config=cueq_config
        )
        self.non_linearity = simplify_if_compile(nn.Activation)(
            irreps_in=self.hidden_irreps, acts=[gate]
        )
        self.linear_2 = Linear(
            irreps_in=self.hidden_irreps, irreps_out=irrep_out, cueq_config=cueq_config
        )

    def forward(
        self, x: torch.Tensor, heads: Optional[torch.Tensor] = None
    ) -> torch.Tensor:  # [n_nodes, irreps]  # [..., ]
        x = self.non_linearity(self.linear_1(x))
        if hasattr(self, "num_heads"):
            if self.num_heads > 1 and heads is not None:
                x = mask_head(x, heads, self.num_heads)
        return self.linear_2(x)  # [n_nodes, len(heads)]


@simplify_if_compile
@compile_mode("script")
class NonLinearBiasReadoutBlock(torch.nn.Module):
    def __init__(
        self,
        irreps_in: o3.Irreps,
        MLP_irreps: o3.Irreps,
        gate: Optional[Callable],
        irrep_out: o3.Irreps = o3.Irreps("0e"),
        num_heads: int = 1,
        cueq_config: Optional[CuEquivarianceConfig] = None,
        oeq_config: Optional[OEQConfig] = None,  # pylint: disable=unused-argument
    ):
        super().__init__()
        self.hidden_irreps = MLP_irreps
        self.num_heads = num_heads
        self.linear_1 = Linear(
            irreps_in=irreps_in, irreps_out=self.hidden_irreps, cueq_config=cueq_config
        )
        self.non_linearity = nn.Activation(irreps_in=self.hidden_irreps, acts=[gate])
        self.linear_mid = o3.Linear(
            irreps_in=self.hidden_irreps, irreps_out=self.hidden_irreps, biases=True
        )
        self.linear_2 = o3.Linear(
            irreps_in=self.hidden_irreps, irreps_out=irrep_out, biases=True
        )

    def forward(
        self, x: torch.Tensor, heads: Optional[torch.Tensor] = None
    ) -> torch.Tensor:  # [n_nodes, irreps]  # [..., ]
        x = self.non_linearity(self.linear_1(x))
        if hasattr(self, "num_heads"):
            if self.num_heads > 1 and heads is not None:
                x = mask_head(x, heads, self.num_heads)
        x = self.non_linearity(self.linear_mid(x))
        if hasattr(self, "num_heads"):
            if self.num_heads > 1 and heads is not None:
                x = mask_head(x, heads, self.num_heads)
        return self.linear_2(x)  # [n_nodes, len(heads)]


@compile_mode("script")
class LinearDipoleReadoutBlock(torch.nn.Module):
    def __init__(
        self,
        irreps_in: o3.Irreps,
        dipole_only: bool = False,
        cueq_config: Optional[CuEquivarianceConfig] = None,
        oeq_config: Optional[OEQConfig] = None,  # pylint: disable=unused-argument
    ):
        super().__init__()
        if dipole_only:
            self.irreps_out = o3.Irreps("1x1o")
        else:
            self.irreps_out = o3.Irreps("1x0e + 1x1o")
        self.linear = Linear(
            irreps_in=irreps_in, irreps_out=self.irreps_out, cueq_config=cueq_config
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [n_nodes, irreps]  # [..., ]
        return self.linear(x)  # [n_nodes, 1]


@compile_mode("script")
class NonLinearDipoleReadoutBlock(torch.nn.Module):
    def __init__(
        self,
        irreps_in: o3.Irreps,
        MLP_irreps: o3.Irreps,
        gate: Callable,
        dipole_only: bool = False,
        cueq_config: Optional[CuEquivarianceConfig] = None,
        oeq_config: Optional[OEQConfig] = None,  # pylint: disable=unused-argument
    ):
        super().__init__()
        self.hidden_irreps = MLP_irreps
        if dipole_only:
            self.irreps_out = o3.Irreps("1x1o")
        else:
            self.irreps_out = o3.Irreps("1x0e + 1x1o")
        irreps_scalars = o3.Irreps(
            [(mul, ir) for mul, ir in MLP_irreps if ir.l == 0 and ir in self.irreps_out]
        )
        irreps_gated = o3.Irreps(
            [(mul, ir) for mul, ir in MLP_irreps if ir.l > 0 and ir in self.irreps_out]
        )
        irreps_gates = o3.Irreps([mul, "0e"] for mul, _ in irreps_gated)
        self.equivariant_nonlin = GatedEquivariantBlock(
            irreps_scalars=irreps_scalars,
            act_scalars=[gate for _, ir in irreps_scalars],
            irreps_gates=irreps_gates,
            act_gates=[gate] * len(irreps_gates),
            irreps_gated=irreps_gated,
            layout=get_layout(cueq_config),
        )
        self.irreps_nonlin = self.equivariant_nonlin.irreps_in.simplify()
        self.linear_1 = Linear(
            irreps_in=irreps_in, irreps_out=self.irreps_nonlin, cueq_config=cueq_config
        )
        self.linear_2 = Linear(
            irreps_in=self.hidden_irreps,
            irreps_out=self.irreps_out,
            cueq_config=cueq_config,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [n_nodes, irreps]  # [..., ]
        x = self.linear_1(x)
        x = self.equivariant_nonlin(x)
        return self.linear_2(x)  # [n_nodes, 1]


@compile_mode("script")
class LinearDipolePolarReadoutBlock(torch.nn.Module):
    def __init__(
        self,
        irreps_in: o3.Irreps,
        use_polarizability: bool = True,
        cueq_config: Optional[CuEquivarianceConfig] = None,
        oeq_config: Optional[OEQConfig] = None,  # pylint: disable=unused-argument
    ):
        super().__init__()
        if use_polarizability:
            print("You will calculate the polarizability and dipole.")
            self.irreps_out = o3.Irreps("2x0e + 1x1o + 1x2e")
        else:
            raise ValueError(
                "Invalid configuration for LinearDipolePolarReadoutBlock: "
                "use_polarizability must be either True."
                "If you want to calculate only the dipole, use AtomicDipolesMACE."
            )

        self.linear = Linear(
            irreps_in=irreps_in, irreps_out=self.irreps_out, cueq_config=cueq_config
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [n_nodes, irreps]  # [..., ]
        y = self.linear(x)  # [n_nodes, 1]
        return y  # [n_nodes, 1]


@compile_mode("script")
class NonLinearDipolePolarReadoutBlock(torch.nn.Module):
    def __init__(
        self,
        irreps_in: o3.Irreps,
        MLP_irreps: o3.Irreps,
        gate: Callable,
        use_polarizability: bool = True,
        cueq_config: Optional[CuEquivarianceConfig] = None,
        oeq_config: Optional[OEQConfig] = None,  # pylint: disable=unused-argument
    ):
        super().__init__()
        self.hidden_irreps = MLP_irreps
        if use_polarizability:
            print("You will calculate the polarizability and dipole.")
            self.irreps_out = o3.Irreps("2x0e + 1x1o + 1x2e")
        else:
            raise ValueError(
                "Invalid configuration for NonLinearDipolePolarReadoutBlock: "
                "use_polarizability must be either True."
                "If you want to calculate only the dipole, use AtomicDipolesMACE."
            )
        irreps_scalars = o3.Irreps(
            [(mul, ir) for mul, ir in MLP_irreps if ir.l == 0 and ir in self.irreps_out]
        )
        irreps_gated = o3.Irreps(
            [(mul, ir) for mul, ir in MLP_irreps if ir.l > 0 and ir in self.irreps_out]
        )
        irreps_gates = o3.Irreps([mul, "0e"] for mul, _ in irreps_gated)
        self.equivariant_nonlin = GatedEquivariantBlock(
            irreps_scalars=irreps_scalars,
            act_scalars=[gate for _, ir in irreps_scalars],
            irreps_gates=irreps_gates,
            act_gates=[gate] * len(irreps_gates),
            irreps_gated=irreps_gated,
            layout=get_layout(cueq_config),
        )
        self.irreps_nonlin = self.equivariant_nonlin.irreps_in.simplify()
        self.linear_1 = Linear(
            irreps_in=irreps_in, irreps_out=self.irreps_nonlin, cueq_config=cueq_config
        )
        self.linear_2 = Linear(
            irreps_in=self.hidden_irreps,
            irreps_out=self.irreps_out,
            cueq_config=cueq_config,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [n_nodes, irreps]  # [..., ]
        x = self.linear_1(x)
        x = self.equivariant_nonlin(x)
        return self.linear_2(x)  # [n_nodes, 1]


class GeneralNonLinearBiasReadoutBlock(torch.nn.Module):
    def __init__(
        self,
        irreps_in: o3.Irreps,
        MLP_irreps: o3.Irreps,
        gate: Optional[Callable],
        irrep_out: o3.Irreps = o3.Irreps("0e"),
        irreps_out: Optional[o3.Irreps] = None,
        cueq_config: Optional[CuEquivarianceConfig] = None,
    ):
        super().__init__()
        self.hidden_irreps = MLP_irreps
        self.irreps_out = irrep_out
        if irreps_out is not None:
            self.irreps_out = irreps_out
        irreps_scalars = o3.Irreps(
            [(mul, ir) for mul, ir in MLP_irreps if ir.l == 0 and ir in self.irreps_out]
        )
        irreps_gated = o3.Irreps(
            [(mul, ir) for mul, ir in MLP_irreps if ir.l > 0 and ir in self.irreps_out]
        )
        irreps_gates = o3.Irreps([mul, "0e"] for mul, _ in irreps_gated)
        activation_fn = gate if gate is not None else torch.nn.functional.silu
        act_gates_fn = torch.nn.functional.sigmoid
        self.equivariant_nonlin = GatedEquivariantBlock(
            irreps_scalars=irreps_scalars,
            act_scalars=[activation_fn for _, ir in irreps_scalars],
            irreps_gates=irreps_gates,
            act_gates=[act_gates_fn] * len(irreps_gates),
            irreps_gated=irreps_gated,
            layout=get_layout(cueq_config),
        )
        self.irreps_nonlin = self.equivariant_nonlin.irreps_in.simplify()
        self.linear_1 = Linear(
            irreps_in=irreps_in, irreps_out=self.irreps_nonlin, cueq_config=cueq_config
        )
        self.linear_mid = o3.Linear(
            irreps_in=self.hidden_irreps, irreps_out=self.irreps_nonlin, biases=True
        )
        self.linear_2 = o3.Linear(
            irreps_in=self.hidden_irreps, irreps_out=self.irreps_out, biases=True
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.equivariant_nonlin(self.linear_1(x))
        x = self.equivariant_nonlin(self.linear_mid(x))
        return self.linear_2(x)


@compile_mode("script")
class AtomicEnergiesBlock(torch.nn.Module):
    atomic_energies: torch.Tensor

    def __init__(self, atomic_energies: Union[np.ndarray, torch.Tensor]):
        super().__init__()
        # assert len(atomic_energies.shape) == 1

        self.register_buffer(
            "atomic_energies",
            torch.tensor(atomic_energies, dtype=torch.get_default_dtype()),
        )  # [n_elements, n_heads]

    def forward(
        self, x: torch.Tensor  # one-hot of elements [..., n_elements]
    ) -> torch.Tensor:  # [..., ]
        energies = torch.atleast_2d(self.atomic_energies).T.to(
            dtype=x.dtype, device=x.device
        )
        return torch.matmul(x, energies)

    def __repr__(self):
        formatted_energies = ", ".join(
            [
                "[" + ", ".join([f"{x:.4f}" for x in group]) + "]"
                for group in torch.atleast_2d(self.atomic_energies)
            ]
        )
        return f"{self.__class__.__name__}(energies=[{formatted_energies}])"


@compile_mode("script")
class RadialEmbeddingBlock(torch.nn.Module):
    def __init__(
        self,
        r_max: float,
        num_bessel: int,
        num_polynomial_cutoff: int,
        radial_type: str = "bessel",
        distance_transform: str = "None",
        apply_cutoff: bool = True,
    ):
        super().__init__()
        if radial_type == "bessel":
            self.bessel_fn = BesselBasis(r_max=r_max, num_basis=num_bessel)
        elif radial_type == "gaussian":
            self.bessel_fn = GaussianBasis(r_max=r_max, num_basis=num_bessel)
        elif radial_type == "chebyshev":
            self.bessel_fn = ChebychevBasis(r_max=r_max, num_basis=num_bessel)
        if distance_transform == "Agnesi":
            self.distance_transform = AgnesiTransform()
        elif distance_transform == "Soft":
            self.distance_transform = SoftTransform()
        self.cutoff_fn = PolynomialCutoff(r_max=r_max, p=num_polynomial_cutoff)
        self.out_dim = num_bessel
        self.apply_cutoff = apply_cutoff

    def forward(
        self,
        edge_lengths: torch.Tensor,  # [n_edges, 1]
        node_attrs: torch.Tensor,
        edge_index: torch.Tensor,
        atomic_numbers: torch.Tensor,
    ):
        cutoff = self.cutoff_fn(edge_lengths)  # [n_edges, 1]
        if hasattr(self, "distance_transform"):
            edge_lengths = self.distance_transform(
                edge_lengths, node_attrs, edge_index, atomic_numbers
            )
        radial = self.bessel_fn(edge_lengths)  # [n_edges, n_basis]
        if hasattr(self, "apply_cutoff"):
            if not self.apply_cutoff:
                return radial, cutoff
        return radial * cutoff, None  # [n_edges, n_basis], [n_edges, 1]


@compile_mode("script")
class EquivariantProductBasisBlock(torch.nn.Module):
    def __init__(
        self,
        node_feats_irreps: o3.Irreps,
        target_irreps: o3.Irreps,
        correlation: int,
        use_sc: bool = True,
        num_elements: Optional[int] = None,
        use_agnostic_product: bool = False,
        use_reduced_cg: Optional[bool] = None,
        cueq_config: Optional[CuEquivarianceConfig] = None,
        oeq_config: Optional[OEQConfig] = None,
    ) -> None:
        super().__init__()

        self.use_sc = use_sc
        self.use_agnostic_product = use_agnostic_product
        if self.use_agnostic_product:
            num_elements = 1
        self.symmetric_contractions = SymmetricContractionWrapper(
            irreps_in=node_feats_irreps,
            irreps_out=target_irreps,
            correlation=correlation,
            num_elements=num_elements,
            use_reduced_cg=use_reduced_cg,
            cueq_config=cueq_config,
            oeq_config=oeq_config,
        )
        # Update linear
        self.linear = Linear(
            target_irreps,
            target_irreps,
            internal_weights=True,
            shared_weights=True,
            cueq_config=cueq_config,
        )
        self.cueq_config = cueq_config

    def forward(
        self,
        node_feats: torch.Tensor,
        sc: Optional[torch.Tensor],
        node_attrs: torch.Tensor,
    ) -> torch.Tensor:
        use_cueq = False
        use_cueq_mul_ir = False
        if hasattr(self, "use_agnostic_product"):
            if self.use_agnostic_product:
                node_attrs = torch.ones(
                    (node_feats.shape[0], 1),
                    dtype=node_feats.dtype,
                    device=node_feats.device,
                )
        if hasattr(self, "cueq_config"):
            if self.cueq_config is not None:
                if self.cueq_config.enabled and (
                    self.cueq_config.optimize_all or self.cueq_config.optimize_symmetric
                ):
                    use_cueq = True
                if self.cueq_config.layout_str == "mul_ir":
                    use_cueq_mul_ir = True
        if use_cueq:
            if use_cueq_mul_ir:
                node_feats = torch.transpose(node_feats, 1, 2)
            index_attrs = node_attrs.argmax(dim=-1).int()
            node_feats = self.symmetric_contractions(
                node_feats.flatten(1),
                index_attrs,
            )
        else:
            node_feats = self.symmetric_contractions(node_feats, node_attrs)
        if self.use_sc and sc is not None:
            return self.linear(node_feats) + sc
        return self.linear(node_feats)


@compile_mode("script")
class EquivariantProductBasisWithSelfMagmomBlock(torch.nn.Module):
    def __init__(
        self,
        node_feats_irreps: o3.Irreps,
        target_irreps: o3.Irreps,
        magmom_node_inv_feats_irreps: o3.Irreps,
        magmom_node_attrs_irreps: o3.Irreps,
        correlation: int,
        use_sc: bool = True,
        num_elements: Optional[int] = None,
        use_agnostic_product: bool = False,
        use_reduced_cg: Optional[bool] = None,
        cueq_config: Optional[CuEquivarianceConfig] = None,
        oeq_config: Optional[OEQConfig] = None,
    ) -> None:
        super().__init__()

        self.use_sc = use_sc
        self.use_agnostic_product = use_agnostic_product
        self.magmom_node_inv_feats_irreps = magmom_node_inv_feats_irreps
        self.magmom_node_attrs_irreps = magmom_node_attrs_irreps
        self.cueq_config = cueq_config

        if self.use_agnostic_product:
            num_elements = 1

        self.symmetric_contractions = SymmetricContractionWrapper(
            irreps_in=node_feats_irreps,
            irreps_out=target_irreps,
            correlation=correlation,
            num_elements=num_elements,
            use_reduced_cg=use_reduced_cg,
            cueq_config=cueq_config,
            oeq_config=oeq_config,
        )

        # interaction with self magnetic moment
        irreps_mid, instructions = tp_out_irreps_with_instructions(
            o3.Irreps(str(target_irreps)),
            self.magmom_node_attrs_irreps,
            o3.Irreps(str(target_irreps)),
        )
        self.conv_tp = TensorProduct(
            o3.Irreps(str(target_irreps)),
            self.magmom_node_attrs_irreps,
            irreps_mid,
            instructions=instructions,
            shared_weights=False,
            internal_weights=False,
            cueq_config=self.cueq_config,
        )
        magmom_input_dim = self.magmom_node_inv_feats_irreps.num_irreps
        self.conv_tp_weights = nn.FullyConnectedNet(
            [magmom_input_dim] + [64, 64, 64] + [self.conv_tp.weight_numel],
            torch.nn.functional.silu,
        )

        # Update linear
        self.linear = Linear(
            self.conv_tp.irreps_out,
            o3.Irreps(str(target_irreps)),
            internal_weights=True,
            shared_weights=True,
            cueq_config=cueq_config,
        )
        self.linear_ori = Linear(
            o3.Irreps(str(target_irreps)),
            o3.Irreps(str(target_irreps)),
            internal_weights=True,
            shared_weights=True,
            cueq_config=cueq_config,
        )

    def forward(
        self,
        node_feats: torch.Tensor,
        sc: Optional[torch.Tensor],
        node_attrs: torch.Tensor,
        magmom_node_inv_feats: torch.Tensor,
        magmom_node_attrs: torch.Tensor,
    ) -> torch.Tensor:
        use_cueq = False
        use_cueq_mul_ir = False
        if hasattr(self, "use_agnostic_product"):
            if self.use_agnostic_product:
                node_attrs = torch.ones(
                    (node_feats.shape[0], 1),
                    dtype=node_feats.dtype,
                    device=node_feats.device,
                )
        if hasattr(self, "cueq_config"):
            if self.cueq_config is not None:
                if self.cueq_config.enabled and (
                    self.cueq_config.optimize_all or self.cueq_config.optimize_symmetric
                ):
                    use_cueq = True
                if self.cueq_config.layout_str == "mul_ir":
                    use_cueq_mul_ir = True
        if use_cueq:
            if use_cueq_mul_ir:
                node_feats = torch.transpose(node_feats, 1, 2)
            index_attrs = torch.nonzero(node_attrs)[:, 1].int()
            node_feats = self.symmetric_contractions(
                node_feats.flatten(1),
                index_attrs,
            )
        else:
            node_feats = self.symmetric_contractions(node_feats, node_attrs)

        # interaction with magnetic moment
        tp_weights = self.conv_tp_weights(magmom_node_inv_feats)
        out = self.conv_tp(node_feats, magmom_node_attrs, tp_weights)

        # combining message
        if self.use_sc and sc is not None:
            out_message = self.linear(out) + self.linear_ori(node_feats) + sc
        else:
            out_message = self.linear(out) + self.linear_ori(node_feats)
        return out_message


class EquivariantProductBasisNonSOCWithSelfMagmomBlock(torch.nn.Module):
    def __init__(
        self,
        node_feats_irreps: o3.Irreps,
        target_irreps: o3.Irreps,
        magmom_node_inv_feats_irreps: o3.Irreps,
        magmom_node_attrs_irreps: o3.Irreps,
        correlation: int,
        use_sc: bool = True,
        num_elements: Optional[int] = None,
        cueq_config: Optional[CuEquivarianceConfig] = None,
        contraction_cls: Optional[str] = "SymmetricContraction",
        radial_MLP: Optional[List[int]] = None,
    ) -> None:
        super().__init__()

        if radial_MLP is None:
            radial_MLP = [64, 64, 64]
        self.use_sc = use_sc
        self.magmom_node_inv_feats_irreps = magmom_node_inv_feats_irreps
        self.magmom_node_attrs_irreps = magmom_node_attrs_irreps
        self.cueq_config = (
            None if contraction_cls == "NonSOCSymmetricContraction" else cueq_config
        )
        self.contraction_cls = contraction_cls

        if contraction_cls == "SymmetricContraction":
            self.symmetric_contractions = SymmetricContractionWrapper(
                irreps_in=node_feats_irreps,
                irreps_out=target_irreps,
                correlation=correlation,
                num_elements=num_elements,
                cueq_config=cueq_config,
            )
        elif contraction_cls == "NonSOCSymmetricContraction":
            self.symmetric_contractions = NonSOCSymmetricContraction(
                irreps_in=node_feats_irreps,
                irreps_out=target_irreps,
                correlation=correlation,
                num_elements=num_elements,
                magmom_irreps=self.magmom_node_attrs_irreps,
            )
            # The contraction slices the centre moment's l=s block itself, which is only
            # valid if the magmom attributes are unit-multiplicity spherical harmonics
            # laid out 0e, 1o, 2e, ... so that l=s starts at s^2.
            expected = o3.Irreps.spherical_harmonics(
                o3.Irreps(self.magmom_node_attrs_irreps).lmax, p=-1
            )
            if o3.Irreps(self.magmom_node_attrs_irreps) != expected:
                raise ValueError(
                    f"magmom_node_attrs_irreps={self.magmom_node_attrs_irreps} is not the "
                    f"spherical-harmonic layout {expected}; the centre-moment slice taken "
                    "in NonSOCContraction would pick up the wrong block."
                )
            if o3.Irreps(self.magmom_node_attrs_irreps).lmax < 1:
                raise ValueError(
                    "max_m_ell >= 1 is required: with only l=0 magmom attributes the "
                    "centre moment has no angular part and J_ij m_i . m_j cannot be "
                    "represented."
                )
        else:
            raise ValueError("Contraction class not supported")

        # The self-magmom gate is a scalar weight per FEATURE CHANNEL, so its width is the
        # channel count of target_irreps, not a fixed number. It must also match the output
        # width of conv_tp_weights below, since that MLP produces exactly these weights.
        num_features = o3.Irreps(target_irreps).count(o3.Irrep(0, 1))
        weight_irreps = o3.Irreps(f"{num_features}x0e")
        magmom_input_dim = self.magmom_node_inv_feats_irreps.num_irreps

        irreps_mid = target_irreps

        self.conv_tp_weights = nn.FullyConnectedNet(
            [magmom_input_dim] + radial_MLP + [num_features],
            torch.nn.functional.silu,
        )

        self.conv_tp = FullyConnectedTensorProduct(
            o3.Irreps(str(target_irreps)),
            weight_irreps,
            irreps_mid,
            cueq_config=self.cueq_config,
        )

        self.linear = Linear(
            self.conv_tp.irreps_out,
            o3.Irreps(str(target_irreps)),
            internal_weights=True,
            shared_weights=True,
            cueq_config=cueq_config,
        )
        self.linear_ori = Linear(
            o3.Irreps(str(target_irreps)),
            o3.Irreps(str(target_irreps)),
            internal_weights=True,
            shared_weights=True,
            cueq_config=cueq_config,
        )

    def forward(
        self,
        node_feats: torch.Tensor,
        sc: Optional[torch.Tensor],
        node_attrs: torch.Tensor,
        magmom_node_inv_feats: torch.Tensor,
        magmom_node_attrs: torch.Tensor,
    ) -> torch.Tensor:
        use_cueq = False
        use_cueq_mul_ir = False
        if hasattr(self, "cueq_config"):
            if self.cueq_config is not None:
                if self.cueq_config.enabled and (
                    self.cueq_config.optimize_all or self.cueq_config.optimize_symmetric
                ):
                    use_cueq = True
                if self.cueq_config.layout_str == "mul_ir":
                    use_cueq_mul_ir = True
        if self.contraction_cls == "NonSOCSymmetricContraction":
            node_feats = self.symmetric_contractions(
                node_feats, node_attrs, magmom_node_attrs
            )
        elif use_cueq:
            if use_cueq_mul_ir:
                node_feats = torch.transpose(node_feats, 1, 2)
            index_attrs = torch.nonzero(node_attrs)[:, 1].int()
            node_feats = self.symmetric_contractions(
                node_feats.flatten(1),
                index_attrs,
            )
        else:
            node_feats = self.symmetric_contractions(node_feats, node_attrs)

        tp_weights = self.conv_tp_weights(magmom_node_inv_feats)

        out = self.conv_tp(node_feats, tp_weights)

        if self.use_sc and sc is not None:
            out_message = self.linear(out) + self.linear_ori(node_feats) + sc
        else:
            out_message = self.linear(out) + self.linear_ori(node_feats)
        return out_message


@compile_mode("script")
class InteractionBlock(torch.nn.Module):
    avg_num_neighbors: torch.Tensor

    def __init__(
        self,
        node_attrs_irreps: o3.Irreps,
        node_feats_irreps: o3.Irreps,
        edge_attrs_irreps: o3.Irreps,
        edge_feats_irreps: o3.Irreps,
        target_irreps: o3.Irreps,
        hidden_irreps: o3.Irreps,
        avg_num_neighbors: float,
        edge_irreps: Optional[o3.Irreps] = None,
        radial_MLP: Optional[List[int]] = None,
        cueq_config: Optional[CuEquivarianceConfig] = None,
        oeq_config: Optional[OEQConfig] = None,
    ) -> None:
        super().__init__()
        self.node_attrs_irreps = node_attrs_irreps
        self.node_feats_irreps = node_feats_irreps
        self.edge_attrs_irreps = edge_attrs_irreps
        self.edge_feats_irreps = edge_feats_irreps
        self.target_irreps = target_irreps
        self.hidden_irreps = hidden_irreps
        self.register_buffer(
            "avg_num_neighbors",
            torch.as_tensor(avg_num_neighbors, dtype=torch.get_default_dtype()),
        )
        if radial_MLP is None:
            radial_MLP = [64, 64, 64]
        if edge_irreps is None:
            edge_irreps = self.node_feats_irreps
        self.radial_MLP = radial_MLP
        self.edge_irreps = edge_irreps
        self.cueq_config = cueq_config
        self.oeq_config = oeq_config
        if self.oeq_config and self.oeq_config.conv_fusion:
            self.conv_fusion = self.oeq_config.conv_fusion
        if self.cueq_config and self.cueq_config.conv_fusion:
            self.conv_fusion = self.cueq_config.conv_fusion
        self._setup()

    def __setstate__(self, state: Dict[str, Any]) -> None:
        super().__setstate__(state)
        self._adopt_unpickled_avg_num_neighbors()

    def _adopt_unpickled_avg_num_neighbors(self) -> None:
        """Make a pickled float into the buffer this attribute now is.

        `avg_num_neighbors` became a registered buffer with a declared
        `torch.Tensor` type, and `_load_from_state_dict` covers checkpoints
        loaded *as state dicts*. It does not cover the other way MACE ships a
        model: `torch.load` of a whole pickled module, which is what the ASE
        calculator, every `mace/cli` tool and the pretrained artifacts under
        `mace/calculators/foundations_models/` all use. Unpickling restores
        `__dict__` directly, so neither `__init__` nor `_load_from_state_dict`
        runs, and the instance keeps the plain Python float it was pickled
        with. Eager forward passes are indifferent -- a float promotes against
        whatever it divides -- so this surfaces only under TorchScript, where
        the declared type is checked:

            Could not cast attribute 'avg_num_neighbors' to type Tensor

        which made `mace_create_lammps_model` fail on every checkpoint written
        before the buffer landed.

        Both the dtype and the device come from the module's own weights, so
        the promoted buffer lands beside them.

        The dtype matters because it preserves the arithmetic. As a Python
        float the value participated at the precision of whatever it was
        divided into, so taking `torch.get_default_dtype()` instead would
        silently round the normalization of a float64 model loaded under a
        float32 default -- a numerical change on load, in a value that scales
        every message.

        The device matters because a float has none. `torch.load(...,
        map_location="cuda")` puts the weights on the accelerator, and a
        promoted buffer built without a device would stay on the CPU, leaving
        the module's tensors split across two devices for any caller that does
        not go on to `.to()` -- the raw-model foundation loaders, and anything
        that hands a freshly loaded model straight to DDP. `avg_num_neighbors`
        is zero-dim, so the division itself would survive under torch's
        cpu-scalar rule; what does not survive is everything that assumes a
        module's tensors are colocated. `set_avg_num_neighbors` above already
        carries both, and this is the same rule.
        """
        legacy = self.__dict__.pop("avg_num_neighbors", None)
        if legacy is None:
            return  # already a buffer: pickled after it became one
        dtype, device = self._weight_dtype_and_device()
        self.register_buffer(
            "avg_num_neighbors", torch.as_tensor(legacy, dtype=dtype, device=device)
        )

    def _weight_dtype_and_device(self) -> Tuple[torch.dtype, torch.device]:
        """Where this block's weights are, or the process defaults.

        The weights live in submodules, and they are in place by the time
        `__setstate__` runs -- pickle builds the whole state mapping, child
        modules included, before handing it over. The fallback is for a block
        that genuinely has no floating tensor yet.
        """
        for tensor in itertools.chain(self.parameters(), self.buffers()):
            if tensor.is_floating_point():
                return tensor.dtype, tensor.device
        return torch.get_default_dtype(), torch.device("cpu")

    def set_avg_num_neighbors(self, value: Union[float, torch.Tensor]) -> None:
        """Copy neighbor normalization from current or legacy models."""
        self.avg_num_neighbors.copy_(
            torch.as_tensor(
                value,
                dtype=self.avg_num_neighbors.dtype,
                device=self.avg_num_neighbors.device,
            )
        )

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        key = prefix + "avg_num_neighbors"
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        # Checkpoints created before this value became a buffer rely on the
        # normalization supplied when reconstructing the model.
        if key not in state_dict and key in missing_keys:
            missing_keys.remove(key)

    @abstractmethod
    def _setup(self) -> None:
        raise NotImplementedError

    def handle_lammps(
        self,
        node_feats: torch.Tensor,
        lammps_class: Optional[Any],
        lammps_natoms: Tuple[int, int],
        first_layer: bool,
    ) -> torch.Tensor:  # noqa: D401 – internal helper
        if lammps_class is None or first_layer or torch.jit.is_scripting():
            return node_feats
        node_feats = node_feats.contiguous()
        n_real, n_ghost = lammps_natoms
        expected_total = n_real + n_ghost
        # If input already includes ghost slots, skip padding but still do exchange.
        if node_feats.shape[0] == expected_total:
            # Input already includes ghost slots, just do exchange
            node_feats = LAMMPS_MP.apply(node_feats, lammps_class)
            return node_feats
        # Normal case: pad with zeros for ghosts, then exchange
        pad = torch.zeros(
            (n_ghost, node_feats.shape[1]),
            dtype=node_feats.dtype,
            device=node_feats.device,
        )
        node_feats = torch.cat((node_feats, pad), dim=0)
        node_feats = LAMMPS_MP.apply(node_feats, lammps_class)
        return node_feats

    def truncate_ghosts(
        self, tensor: torch.Tensor, n_real: Optional[int] = None
    ) -> torch.Tensor:
        """Truncate the tensor to only keep the real atoms in case of presence of ghost atoms during multi-GPU MD simulations."""
        return tensor[:n_real] if n_real is not None else tensor

    @abstractmethod
    def forward(
        self,
        node_attrs: torch.Tensor,
        node_feats: torch.Tensor,
        edge_attrs: torch.Tensor,
        edge_feats: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        raise NotImplementedError


nonlinearities = {1: torch.nn.functional.silu, -1: torch.tanh}


@compile_mode("script")
class RealAgnosticInteractionBlock(InteractionBlock):
    def _setup(self) -> None:
        if not hasattr(self, "cueq_config"):
            self.cueq_config = None
        if not hasattr(self, "oeq_config"):
            self.oeq_config = None

        # First linear
        self.linear_up = Linear(
            self.node_feats_irreps,
            self.edge_irreps,
            internal_weights=True,
            shared_weights=True,
            cueq_config=self.cueq_config,
        )
        # TensorProduct
        irreps_mid, instructions = tp_out_irreps_with_instructions(
            self.edge_irreps,
            self.edge_attrs_irreps,
            self.target_irreps,
        )
        self.conv_tp = TensorProduct(
            self.edge_irreps,
            self.edge_attrs_irreps,
            irreps_mid,
            instructions=instructions,
            shared_weights=False,
            internal_weights=False,
            cueq_config=self.cueq_config,
            oeq_config=self.oeq_config,
        )

        # Convolution weights
        input_dim = self.edge_feats_irreps.num_irreps
        self.conv_tp_weights = nn.FullyConnectedNet(
            [input_dim] + self.radial_MLP + [self.conv_tp.weight_numel],
            torch.nn.functional.silu,
        )

        # Linear
        self.irreps_out = self.target_irreps
        self.linear = Linear(
            irreps_mid,
            self.irreps_out,
            internal_weights=True,
            shared_weights=True,
            cueq_config=self.cueq_config,
        )

        # Selector TensorProduct
        self.skip_tp = FullyConnectedTensorProduct(
            self.irreps_out,
            self.node_attrs_irreps,
            self.irreps_out,
            cueq_config=self.cueq_config,
        )
        self.reshape = reshape_irreps(self.irreps_out, cueq_config=self.cueq_config)

    def forward(
        self,
        node_attrs: torch.Tensor,
        node_feats: torch.Tensor,
        edge_attrs: torch.Tensor,
        edge_feats: torch.Tensor,
        edge_index: torch.Tensor,
        cutoff: Optional[torch.Tensor] = None,
        lammps_natoms: Tuple[int, int] = (0, 0),
        lammps_class: Optional[Any] = None,
        first_layer: bool = False,
    ) -> Tuple[torch.Tensor, None]:
        n_real = lammps_natoms[0] if lammps_class is not None else None
        node_feats = self.linear_up(node_feats)
        node_feats = self.handle_lammps(
            node_feats,
            lammps_class=lammps_class,
            lammps_natoms=lammps_natoms,
            first_layer=first_layer,
        )
        tp_weights = self.conv_tp_weights(edge_feats)
        if cutoff is not None:
            tp_weights = tp_weights * cutoff

        message = None
        if hasattr(self, "conv_fusion"):
            message = self.conv_tp(node_feats, edge_attrs, tp_weights, edge_index)
        else:
            mji = self.conv_tp(
                node_feats[edge_index[0]], edge_attrs, tp_weights
            )  # [n_nodes, irreps]
            message = scatter_sum(
                src=mji, index=edge_index[1], dim=0, dim_size=node_feats.shape[0]
            )
        message = self.truncate_ghosts(message, n_real)
        node_attrs = self.truncate_ghosts(node_attrs, n_real)
        message = self.linear(message) / self.avg_num_neighbors
        message = self.skip_tp(message, node_attrs)
        return (
            self.reshape(message),
            None,
        )  # [n_nodes, channels, (lmax + 1)**2]


@compile_mode("script")
class RealAgnosticResidualInteractionBlock(InteractionBlock):
    def _setup(self) -> None:
        if not hasattr(self, "cueq_config"):
            self.cueq_config = None
        if not hasattr(self, "oeq_config"):
            self.oeq_config = None

        # First linear
        self.linear_up = Linear(
            self.node_feats_irreps,
            self.edge_irreps,
            internal_weights=True,
            shared_weights=True,
            cueq_config=self.cueq_config,
        )
        # TensorProduct
        irreps_mid, instructions = tp_out_irreps_with_instructions(
            self.edge_irreps,
            self.edge_attrs_irreps,
            self.target_irreps,
        )
        self.conv_tp = TensorProduct(
            self.edge_irreps,
            self.edge_attrs_irreps,
            irreps_mid,
            instructions=instructions,
            shared_weights=False,
            internal_weights=False,
            cueq_config=self.cueq_config,
            oeq_config=self.oeq_config,
        )

        # Convolution weights
        input_dim = self.edge_feats_irreps.num_irreps
        self.conv_tp_weights = nn.FullyConnectedNet(
            [input_dim] + self.radial_MLP + [self.conv_tp.weight_numel],
            torch.nn.functional.silu,  # gate
        )

        # Linear
        self.irreps_out = self.target_irreps
        self.linear = Linear(
            irreps_mid,
            self.irreps_out,
            internal_weights=True,
            shared_weights=True,
            cueq_config=self.cueq_config,
        )

        # Selector TensorProduct
        self.skip_tp = FullyConnectedTensorProduct(
            self.node_feats_irreps,
            self.node_attrs_irreps,
            self.hidden_irreps,
            cueq_config=self.cueq_config,
        )
        self.reshape = reshape_irreps(self.irreps_out, cueq_config=self.cueq_config)

    def forward(
        self,
        node_attrs: torch.Tensor,
        node_feats: torch.Tensor,
        edge_attrs: torch.Tensor,
        edge_feats: torch.Tensor,
        edge_index: torch.Tensor,
        cutoff: Optional[torch.Tensor] = None,
        lammps_class: Optional[Any] = None,
        lammps_natoms: Tuple[int, int] = (0, 0),
        first_layer: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        n_real = lammps_natoms[0] if lammps_class is not None else None
        sc = self.skip_tp(node_feats, node_attrs)
        node_feats = self.linear_up(node_feats)
        node_feats = self.handle_lammps(
            node_feats,
            lammps_class=lammps_class,
            lammps_natoms=lammps_natoms,
            first_layer=first_layer,
        )
        tp_weights = self.conv_tp_weights(edge_feats)
        if cutoff is not None:
            tp_weights = tp_weights * cutoff
        message = None
        if hasattr(self, "conv_fusion"):
            message = self.conv_tp(node_feats, edge_attrs, tp_weights, edge_index)
        else:
            mji = self.conv_tp(
                node_feats[edge_index[0]], edge_attrs, tp_weights
            )  # [n_nodes, irreps]
            message = scatter_sum(
                src=mji, index=edge_index[1], dim=0, dim_size=node_feats.shape[0]
            )
        message = self.truncate_ghosts(message, n_real)
        node_attrs = self.truncate_ghosts(node_attrs, n_real)
        sc = self.truncate_ghosts(sc, n_real)
        message = self.linear(message) / self.avg_num_neighbors
        return (
            self.reshape(message),
            sc,
        )  # [n_nodes, channels, (lmax + 1)**2]


@compile_mode("script")
class RealAgnosticDensityInteractionBlock(InteractionBlock):
    def _setup(self) -> None:
        if not hasattr(self, "cueq_config"):
            self.cueq_config = None
        if not hasattr(self, "oeq_config"):
            self.oeq_config = None

        # First linear
        self.linear_up = Linear(
            self.node_feats_irreps,
            self.edge_irreps,
            internal_weights=True,
            shared_weights=True,
            cueq_config=self.cueq_config,
        )
        # TensorProduct
        irreps_mid, instructions = tp_out_irreps_with_instructions(
            self.edge_irreps,
            self.edge_attrs_irreps,
            self.target_irreps,
        )
        self.conv_tp = TensorProduct(
            self.edge_irreps,
            self.edge_attrs_irreps,
            irreps_mid,
            instructions=instructions,
            shared_weights=False,
            internal_weights=False,
            cueq_config=self.cueq_config,
            oeq_config=self.oeq_config,
        )

        # Convolution weights
        input_dim = self.edge_feats_irreps.num_irreps
        self.conv_tp_weights = nn.FullyConnectedNet(
            [input_dim] + self.radial_MLP + [self.conv_tp.weight_numel],
            torch.nn.functional.silu,
        )

        # Linear
        self.irreps_out = self.target_irreps
        self.linear = Linear(
            irreps_mid,
            self.irreps_out,
            internal_weights=True,
            shared_weights=True,
            cueq_config=self.cueq_config,
        )

        # Selector TensorProduct
        self.skip_tp = FullyConnectedTensorProduct(
            self.irreps_out,
            self.node_attrs_irreps,
            self.irreps_out,
            cueq_config=self.cueq_config,
        )

        # Density normalization
        self.density_fn = nn.FullyConnectedNet(
            [input_dim]
            + [
                1,
            ],
            torch.nn.functional.silu,
        )
        # Reshape
        self.reshape = reshape_irreps(self.irreps_out, cueq_config=self.cueq_config)

    def forward(
        self,
        node_attrs: torch.Tensor,
        node_feats: torch.Tensor,
        edge_attrs: torch.Tensor,
        edge_feats: torch.Tensor,
        edge_index: torch.Tensor,
        cutoff: Optional[torch.Tensor] = None,
        lammps_class: Optional[Any] = None,
        lammps_natoms: Tuple[int, int] = (0, 0),
        first_layer: bool = False,
    ) -> Tuple[torch.Tensor, None]:
        receiver = edge_index[1]
        num_nodes = node_feats.shape[0]
        n_real = lammps_natoms[0] if lammps_class is not None else None
        node_feats = self.linear_up(node_feats)
        node_feats = self.handle_lammps(
            node_feats,
            lammps_class=lammps_class,
            lammps_natoms=lammps_natoms,
            first_layer=first_layer,
        )
        tp_weights = self.conv_tp_weights(edge_feats)
        edge_density = torch.tanh(self.density_fn(edge_feats) ** 2)
        if cutoff is not None:
            tp_weights = tp_weights * cutoff
            edge_density = edge_density * cutoff
        density = scatter_sum(
            src=edge_density, index=receiver, dim=0, dim_size=num_nodes
        )  # [n_nodes, 1]
        message = None
        if hasattr(self, "conv_fusion"):
            message = self.conv_tp(node_feats, edge_attrs, tp_weights, edge_index)
        else:
            mji = self.conv_tp(
                node_feats[edge_index[0]], edge_attrs, tp_weights
            )  # [n_nodes, irreps]
            message = scatter_sum(
                src=mji, index=edge_index[1], dim=0, dim_size=node_feats.shape[0]
            )

        message = self.truncate_ghosts(message, n_real)
        node_attrs = self.truncate_ghosts(node_attrs, n_real)
        density = self.truncate_ghosts(density, n_real)
        message = self.linear(message) / (density + 1)
        message = self.skip_tp(message, node_attrs)
        return (
            self.reshape(message),
            None,
        )  # [n_nodes, channels, (lmax + 1)**2]


@compile_mode("script")
class RealAgnosticDensityResidualInteractionBlock(InteractionBlock):
    def _setup(self) -> None:
        if not hasattr(self, "cueq_config"):
            self.cueq_config = None
        if not hasattr(self, "oeq_config"):
            self.oeq_config = None

        # First linear
        self.linear_up = Linear(
            self.node_feats_irreps,
            self.edge_irreps,
            internal_weights=True,
            shared_weights=True,
            cueq_config=self.cueq_config,
        )
        # TensorProduct
        irreps_mid, instructions = tp_out_irreps_with_instructions(
            self.edge_irreps,
            self.edge_attrs_irreps,
            self.target_irreps,
        )
        self.conv_tp = TensorProduct(
            self.edge_irreps,
            self.edge_attrs_irreps,
            irreps_mid,
            instructions=instructions,
            shared_weights=False,
            internal_weights=False,
            cueq_config=self.cueq_config,
            oeq_config=self.oeq_config,
        )

        # Convolution weights
        input_dim = self.edge_feats_irreps.num_irreps
        self.conv_tp_weights = nn.FullyConnectedNet(
            [input_dim] + self.radial_MLP + [self.conv_tp.weight_numel],
            torch.nn.functional.silu,  # gate
        )

        # Linear
        self.irreps_out = self.target_irreps
        self.linear = Linear(
            irreps_mid,
            self.irreps_out,
            internal_weights=True,
            shared_weights=True,
            cueq_config=self.cueq_config,
        )

        # Selector TensorProduct
        self.skip_tp = FullyConnectedTensorProduct(
            self.node_feats_irreps,
            self.node_attrs_irreps,
            self.hidden_irreps,
            cueq_config=self.cueq_config,
        )

        # Density normalization
        self.density_fn = nn.FullyConnectedNet(
            [input_dim]
            + [
                1,
            ],
            torch.nn.functional.silu,
        )

        # Reshape
        self.reshape = reshape_irreps(self.irreps_out, cueq_config=self.cueq_config)

    def forward(
        self,
        node_attrs: torch.Tensor,
        node_feats: torch.Tensor,
        edge_attrs: torch.Tensor,
        edge_feats: torch.Tensor,
        edge_index: torch.Tensor,
        cutoff: Optional[torch.Tensor] = None,
        lammps_class: Optional[Any] = None,
        lammps_natoms: Tuple[int, int] = (0, 0),
        first_layer: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        receiver = edge_index[1]
        num_nodes = node_feats.shape[0]
        n_real = lammps_natoms[0] if lammps_class is not None else None
        sc = self.skip_tp(node_feats, node_attrs)
        node_feats = self.linear_up(node_feats)
        node_feats = self.handle_lammps(
            node_feats,
            lammps_class=lammps_class,
            lammps_natoms=lammps_natoms,
            first_layer=first_layer,
        )
        tp_weights = self.conv_tp_weights(edge_feats)
        edge_density = torch.tanh(self.density_fn(edge_feats) ** 2)
        if cutoff is not None:
            tp_weights = tp_weights * cutoff
            edge_density = edge_density * cutoff
        density = scatter_sum(
            src=edge_density, index=receiver, dim=0, dim_size=num_nodes
        )  # [n_nodes, 1]

        message = None
        if hasattr(self, "conv_fusion"):
            message = self.conv_tp(node_feats, edge_attrs, tp_weights, edge_index)
        else:
            mji = self.conv_tp(
                node_feats[edge_index[0]], edge_attrs, tp_weights
            )  # [n_nodes, irreps]
            message = scatter_sum(
                src=mji, index=edge_index[1], dim=0, dim_size=node_feats.shape[0]
            )

        message = self.truncate_ghosts(message, n_real)
        node_attrs = self.truncate_ghosts(node_attrs, n_real)
        density = self.truncate_ghosts(density, n_real)
        sc = self.truncate_ghosts(sc, n_real)
        message = self.linear(message) / (density + 1)
        return (
            self.reshape(message),
            sc,
        )  # [n_nodes, channels, (lmax + 1)**2]


@compile_mode("script")
class RealAgnosticAttResidualInteractionBlock(InteractionBlock):
    def _setup(self) -> None:
        if not hasattr(self, "cueq_config"):
            self.cueq_config = None
        if not hasattr(self, "oeq_config"):
            self.oeq_config = None

        self.node_feats_down_irreps = o3.Irreps("64x0e")
        # First linear
        self.linear_up = Linear(
            self.node_feats_irreps,
            self.edge_irreps,
            internal_weights=True,
            shared_weights=True,
            cueq_config=self.cueq_config,
        )
        # TensorProduct
        irreps_mid, instructions = tp_out_irreps_with_instructions(
            self.edge_irreps,
            self.edge_attrs_irreps,
            self.target_irreps,
        )
        self.conv_tp = TensorProduct(
            self.edge_irreps,
            self.edge_attrs_irreps,
            irreps_mid,
            instructions=instructions,
            shared_weights=False,
            internal_weights=False,
            cueq_config=self.cueq_config,
            oeq_config=self.oeq_config,
        )

        # Convolution weights
        self.linear_down = Linear(
            self.node_feats_irreps,
            self.node_feats_down_irreps,
            internal_weights=True,
            shared_weights=True,
            cueq_config=self.cueq_config,
        )
        input_dim = (
            self.edge_feats_irreps.num_irreps
            + 2 * self.node_feats_down_irreps.num_irreps
        )
        self.conv_tp_weights = nn.FullyConnectedNet(
            [input_dim] + 3 * [256] + [self.conv_tp.weight_numel],
            torch.nn.functional.silu,
        )

        # Linear
        self.irreps_out = self.target_irreps
        self.linear = Linear(
            irreps_mid,
            self.irreps_out,
            internal_weights=True,
            shared_weights=True,
            cueq_config=self.cueq_config,
        )

        self.reshape = reshape_irreps(self.irreps_out, cueq_config=self.cueq_config)

        # Skip connection.
        self.skip_linear = Linear(
            self.node_feats_irreps, self.hidden_irreps, cueq_config=self.cueq_config
        )

    # pylint: disable=unused-argument
    def forward(
        self,
        node_attrs: torch.Tensor,
        node_feats: torch.Tensor,
        edge_attrs: torch.Tensor,
        edge_feats: torch.Tensor,
        edge_index: torch.Tensor,
        cutoff: Optional[torch.Tensor] = None,
        lammps_class: Optional[Any] = None,
        lammps_natoms: Tuple[int, int] = (0, 0),
        first_layer: bool = False,
    ) -> Tuple[torch.Tensor, None]:
        sender = edge_index[0]
        receiver = edge_index[1]
        n_real = lammps_natoms[0] if lammps_class is not None else None
        sc = self.skip_linear(node_feats)
        node_feats_up = self.linear_up(node_feats)
        node_feats_down = self.linear_down(node_feats)
        node_feats_combined = torch.cat((node_feats_up, node_feats_down), dim=-1)
        node_feats_combined = self.handle_lammps(
            node_feats_combined,
            lammps_class=lammps_class,
            lammps_natoms=lammps_natoms,
            first_layer=first_layer,
        )
        node_feats_up = node_feats_combined[:, : node_feats_up.shape[-1]]
        node_feats_down = node_feats_combined[:, node_feats_up.shape[-1] :]
        augmented_edge_feats = torch.cat(
            [
                edge_feats,
                node_feats_down[sender],
                node_feats_down[receiver],
            ],
            dim=-1,
        )
        tp_weights = self.conv_tp_weights(augmented_edge_feats)
        if cutoff is not None:
            tp_weights = tp_weights * cutoff
        message = None
        if hasattr(self, "conv_fusion"):
            message = self.conv_tp(node_feats_up, edge_attrs, tp_weights, edge_index)
        else:
            mji = self.conv_tp(
                node_feats_up[edge_index[0]], edge_attrs, tp_weights
            )  # [n_edges, irreps]
            message = scatter_sum(
                src=mji, index=edge_index[1], dim=0, dim_size=node_feats_up.shape[0]
            )
        message = self.truncate_ghosts(message, n_real)
        sc = self.truncate_ghosts(sc, n_real)
        message = self.linear(message) / self.avg_num_neighbors
        return (
            self.reshape(message),
            sc,
        )  # [n_nodes, channels, (lmax + 1)**2]


@compile_mode("script")
class RealAgnosticResidualNonLinearInteractionBlock(InteractionBlock):
    def _setup(self) -> None:
        if not hasattr(self, "cueq_config"):
            self.cueq_config = None
        # First linear
        node_scalar_irreps = o3.Irreps(
            [(self.node_feats_irreps.count(o3.Irrep(0, 1)), (0, 1))]
        )
        self.source_embedding = Linear(
            self.node_attrs_irreps,
            node_scalar_irreps,
            internal_weights=True,
            shared_weights=True,
            cueq_config=self.cueq_config,
        )
        self.target_embedding = Linear(
            self.node_attrs_irreps,
            node_scalar_irreps,
            internal_weights=True,
            shared_weights=True,
            cueq_config=self.cueq_config,
        )
        self.linear_up = Linear(
            self.node_feats_irreps,
            self.edge_irreps,
            internal_weights=True,
            shared_weights=True,
            cueq_config=self.cueq_config,
        )
        torch.nn.init.uniform_(self.source_embedding.weight, a=-0.001, b=0.001)
        torch.nn.init.uniform_(self.target_embedding.weight, a=-0.001, b=0.001)

        # TensorProduct
        irreps_mid, instructions = tp_out_irreps_with_instructions(
            self.edge_irreps,
            self.edge_attrs_irreps,
            self.target_irreps,
        )
        self.conv_tp = TensorProduct(
            self.edge_irreps,
            self.edge_attrs_irreps,
            irreps_mid,
            instructions=instructions,
            shared_weights=False,
            internal_weights=False,
            cueq_config=self.cueq_config,
            oeq_config=self.oeq_config,
        )

        # Convolution weights
        input_dim = self.edge_feats_irreps.num_irreps
        self.conv_tp_weights = RadialMLP(
            [input_dim + 2 * node_scalar_irreps.dim]
            + self.radial_MLP
            + [self.conv_tp.weight_numel]
        )
        self.irreps_out = self.target_irreps

        # Selector TensorProduct
        self.skip_tp = Linear(
            self.node_feats_irreps,
            self.hidden_irreps,
            cueq_config=self.cueq_config,
        )
        self.reshape = reshape_irreps(self.irreps_out, cueq_config=self.cueq_config)

        # Non-linearity
        irreps_scalars = o3.Irreps(
            [(mul, ir) for mul, ir in self.irreps_out if ir.l == 0]
        )
        irreps_gated = o3.Irreps([(mul, ir) for mul, ir in self.irreps_out if ir.l > 0])
        irreps_gates = o3.Irreps([mul, "0e"] for mul, _ in irreps_gated)
        activation_fn = torch.nn.functional.silu
        act_gates_fn = torch.nn.functional.sigmoid
        self.equivariant_nonlin = GatedEquivariantBlock(
            irreps_scalars=irreps_scalars,
            act_scalars=[activation_fn for _ in irreps_scalars],
            irreps_gates=irreps_gates,
            act_gates=[act_gates_fn] * len(irreps_gates),
            irreps_gated=irreps_gated,
            layout=get_layout(self.cueq_config),
        )
        self.irreps_nonlin = self.equivariant_nonlin.irreps_in.simplify()

        # Linear residual
        self.linear_res = Linear(
            self.edge_irreps,
            self.irreps_nonlin,
            internal_weights=True,
            shared_weights=True,
            cueq_config=self.cueq_config,
        )

        # Linear
        self.linear_1 = Linear(
            irreps_mid,
            self.irreps_nonlin,
            internal_weights=True,
            shared_weights=True,
            cueq_config=self.cueq_config,
        )
        self.linear_2 = Linear(
            irreps_in=self.irreps_out,
            irreps_out=self.irreps_out,
            internal_weights=True,
            shared_weights=True,
            cueq_config=self.cueq_config,
        )

        # Normalizations
        self.density_fn = RadialMLP(
            [input_dim + 2 * node_scalar_irreps.dim] + [64] + [1],
        )
        self.alpha = torch.nn.Parameter(torch.tensor(20.0), requires_grad=True)
        self.beta = torch.nn.Parameter(torch.tensor(0.0), requires_grad=True)

    def forward(
        self,
        node_attrs: torch.Tensor,
        node_feats: torch.Tensor,
        edge_attrs: torch.Tensor,
        edge_feats: torch.Tensor,
        edge_index: torch.Tensor,
        cutoff: Optional[torch.Tensor] = None,
        lammps_class: Optional[Any] = None,
        lammps_natoms: Tuple[int, int] = (0, 0),
        first_layer: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        num_nodes = node_feats.shape[0]
        n_real = lammps_natoms[0] if lammps_class is not None else None
        sc = self.skip_tp(node_feats)
        node_feats = self.linear_up(node_feats)
        node_feats_res = self.linear_res(node_feats)
        node_feats_attrs = torch.cat(
            [node_feats, node_attrs],
            dim=-1,
        )  # Concatenate features and attributes to do one LAMMPS exchange
        node_feats_attrs = self.handle_lammps(
            node_feats_attrs,
            lammps_class=lammps_class,
            lammps_natoms=lammps_natoms,
            first_layer=first_layer,
        )
        node_feats = node_feats_attrs[:, : node_feats.shape[-1]]
        node_attrs = node_feats_attrs[:, node_feats.shape[-1] :]
        source_embedding = self.source_embedding(node_attrs)
        target_embedding = self.target_embedding(node_attrs)
        edge_feats = torch.cat(
            [
                edge_feats,
                source_embedding[edge_index[0]],
                target_embedding[edge_index[1]],
            ],
            dim=-1,
        )
        tp_weights = self.conv_tp_weights(edge_feats)

        edge_density = torch.tanh(self.density_fn(edge_feats) ** 2)
        if cutoff is not None:
            tp_weights = tp_weights * cutoff
            edge_density = edge_density * cutoff
        density = scatter_sum(
            src=edge_density, index=edge_index[1], dim=0, dim_size=num_nodes
        )

        if hasattr(self, "conv_fusion"):
            message = self.conv_tp(node_feats, edge_attrs, tp_weights, edge_index)
        else:
            mji = self.conv_tp(
                node_feats[edge_index[0]], edge_attrs, tp_weights
            )  # [n_edges, irreps]
            message = scatter_sum(
                src=mji, index=edge_index[1], dim=0, dim_size=num_nodes
            )  # [n_nodes, irreps]

        message = self.truncate_ghosts(message, n_real)
        density = self.truncate_ghosts(density, n_real)
        sc = self.truncate_ghosts(sc, n_real)
        node_feats_res = self.truncate_ghosts(node_feats_res, n_real)
        message = self.linear_1(message) / (density * self.beta + self.alpha)
        message = message + node_feats_res
        message = self.equivariant_nonlin(message)
        message = self.linear_2(message)
        return (
            self.reshape(message),
            sc,
        )


@compile_mode("script")
class MagneticInteractionBlock(InteractionBlock):
    def __init__(
        self,
        magmom_node_inv_feats_irreps: Optional[o3.Irreps] = None,
        magmom_node_attrs_irreps: Optional[o3.Irreps] = None,
        **kwargs,
    ) -> None:
        self.magmom_node_inv_feats_irreps = magmom_node_inv_feats_irreps
        self.magmom_node_attrs_irreps = magmom_node_attrs_irreps
        super().__init__(**kwargs)

    @abstractmethod
    def _setup(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def forward(  # pylint: disable=arguments-differ
        self,
        node_attrs: torch.Tensor,
        node_feats: torch.Tensor,
        edge_attrs: torch.Tensor,
        edge_feats: torch.Tensor,
        edge_index: torch.Tensor,
        magmom_node_inv_feats: torch.Tensor,
        magmom_node_attrs: torch.Tensor,
        cutoff: torch.Tensor,
    ) -> torch.Tensor:
        raise NotImplementedError


@compile_mode("script")
class MagneticRealAgnosticSpinOrbitCoupledDensityInteractionBlock(
    MagneticInteractionBlock
):
    def _setup(self) -> None:
        if not hasattr(self, "cueq_config"):
            self.cueq_config = None

        # First linear
        self.linear_up = Linear(
            self.node_feats_irreps,
            self.node_feats_irreps,
            internal_weights=True,
            shared_weights=True,
            cueq_config=self.cueq_config,
        )

        # TensorProduct for real space
        irreps_mid, instructions = tp_out_irreps_with_instructions(
            self.node_feats_irreps,
            self.edge_attrs_irreps,
            self.target_irreps,
        )
        self.conv_tp = TensorProduct(
            self.node_feats_irreps,
            self.edge_attrs_irreps,
            irreps_mid,
            instructions=instructions,
            shared_weights=False,
            internal_weights=False,
            cueq_config=self.cueq_config,
        )

        # TensorProduct in magnetic moment space
        magmom_irreps_mid, magmom_instructions = tp_out_irreps_with_instructions(
            # self.conv_tp.irreps_out,
            irreps_mid,
            self.magmom_node_attrs_irreps,
            self.target_irreps,
        )
        self.magmom_conv_tp = TensorProduct(
            self.conv_tp.irreps_out,
            self.magmom_node_attrs_irreps,
            magmom_irreps_mid,
            instructions=magmom_instructions,
            shared_weights=False,
            internal_weights=False,
            cueq_config=self.cueq_config,
        )

        # Convolution weights
        input_dim = self.edge_feats_irreps.num_irreps
        magmom_input_dim = self.magmom_node_inv_feats_irreps.num_irreps
        self.conv_tp_weights = nn.FullyConnectedNet(
            [input_dim + magmom_input_dim]
            + self.radial_MLP
            + [self.conv_tp.weight_numel],
            torch.nn.functional.silu,
        )
        # transforming from radial l channels to magnetic l channels
        self.conv_tp_weights_magmom = nn.FullyConnectedNet(
            [
                input_dim + magmom_input_dim,
            ]
            + [
                self.magmom_conv_tp.weight_numel,
            ]
        )

        # Linear
        self.irreps_out = self.target_irreps

        self.magmom_linear = Linear(
            self.magmom_conv_tp.irreps_out,
            self.irreps_out,
            internal_weights=True,
            shared_weights=True,
            cueq_config=self.cueq_config,
        )
        self.magmom_skip_tp = FullyConnectedTensorProduct(
            self.irreps_out,
            self.node_attrs_irreps,
            self.irreps_out,
            cueq_config=self.cueq_config,
        )

        # Density normalization
        self.density_fn = nn.FullyConnectedNet(
            [input_dim]
            + [
                1,
            ],
            torch.nn.functional.silu,
        )
        # Reshape
        self.reshape = reshape_irreps(self.irreps_out, cueq_config=self.cueq_config)

    def forward(
        self,
        node_attrs: torch.Tensor,
        node_feats: torch.Tensor,
        edge_attrs: torch.Tensor,
        edge_feats: torch.Tensor,  # (n_edges, n_basis)
        edge_index: torch.Tensor,
        magmom_node_inv_feats: torch.Tensor,
        magmom_node_attrs: torch.Tensor,
        cutoff: torch.Tensor,
    ) -> Tuple[torch.Tensor, None]:
        sender = edge_index[0]
        receiver = edge_index[1]

        num_nodes = node_feats.shape[0]
        node_feats = self.linear_up(node_feats)

        # broadcast node feats to number of nodes
        magmom_inv_feats_j = magmom_node_inv_feats[sender]

        edge_feats_with_magmom = torch.cat([edge_feats, magmom_inv_feats_j], dim=-1)

        # combined learnable radial
        tp_weights = self.conv_tp_weights(edge_feats_with_magmom)

        # density normalization
        edge_density = torch.tanh(self.density_fn(edge_feats) ** 2)

        tp_weights = tp_weights * cutoff
        edge_density = edge_density * cutoff

        mji = self.conv_tp(
            node_feats[sender], edge_attrs, tp_weights
        )  # [n_edges, irreps]

        # No envelope: magmom_conv_tp is linear in mji, which already carries it
        tp_weights_magmom = self.conv_tp_weights_magmom(edge_feats_with_magmom)

        magmom_mji = self.magmom_conv_tp(
            mji, magmom_node_attrs[sender], tp_weights_magmom
        )  # [n_edges, irreps]

        density = scatter_sum(
            src=edge_density, index=receiver, dim=0, dim_size=num_nodes
        )  # [n_nodes, 1]

        magmom_message = scatter_sum(
            src=magmom_mji,
            index=receiver,
            dim=0,
            dim_size=num_nodes,
        )

        magmom_message = self.magmom_linear(magmom_message) / (density + 1)
        magmom_message = self.magmom_skip_tp(magmom_message, node_attrs)
        return (
            self.reshape(magmom_message),
            None,
        )  # [n_nodes, channels, (lmax + 1)**2]


@compile_mode("script")
class MagneticRealAgnosticResidueSpinOrbitCoupledDensityInteractionBlock(
    MagneticInteractionBlock
):
    def _setup(self) -> None:
        if not hasattr(self, "cueq_config"):
            self.cueq_config = None

        # First linear
        self.linear_up = Linear(
            self.node_feats_irreps,
            self.node_feats_irreps,
            internal_weights=True,
            shared_weights=True,
            cueq_config=self.cueq_config,
        )

        # TensorProduct for real space
        irreps_mid, instructions = tp_out_irreps_with_instructions(
            self.node_feats_irreps,
            self.edge_attrs_irreps,
            self.target_irreps,
        )
        self.conv_tp = TensorProduct(
            self.node_feats_irreps,
            self.edge_attrs_irreps,
            irreps_mid,
            instructions=instructions,
            shared_weights=False,
            internal_weights=False,
            cueq_config=self.cueq_config,
        )

        # TensorProduct in magnetic moment space
        magmom_irreps_mid, magmom_instructions = tp_out_irreps_with_instructions(
            # self.conv_tp.irreps_out,
            irreps_mid,
            self.magmom_node_attrs_irreps,
            self.target_irreps,
        )
        self.magmom_conv_tp = TensorProduct(
            self.conv_tp.irreps_out,
            self.magmom_node_attrs_irreps,
            magmom_irreps_mid,
            instructions=magmom_instructions,
            shared_weights=False,
            internal_weights=False,
            cueq_config=self.cueq_config,
        )

        # Convolution weights
        input_dim = self.edge_feats_irreps.num_irreps
        magmom_input_dim = self.magmom_node_inv_feats_irreps.num_irreps
        self.conv_tp_weights = nn.FullyConnectedNet(
            [input_dim + magmom_input_dim]
            + self.radial_MLP
            + [self.conv_tp.weight_numel],
            torch.nn.functional.silu,
        )
        # transforming from radial l channels to magnetic l channels
        self.conv_tp_weights_magmom = nn.FullyConnectedNet(
            [
                input_dim + magmom_input_dim,
            ]
            + [
                self.magmom_conv_tp.weight_numel,
            ]
        )

        # Linear
        self.irreps_out = self.target_irreps

        self.magmom_linear = Linear(
            self.magmom_conv_tp.irreps_out,
            self.irreps_out,
            internal_weights=True,
            shared_weights=True,
            cueq_config=self.cueq_config,
        )

        # Selector TensorProduct
        self.skip_tp = FullyConnectedTensorProduct(
            self.node_feats_irreps,
            self.node_attrs_irreps,
            self.hidden_irreps,
            cueq_config=self.cueq_config,
        )

        # Density normalization
        self.density_fn = nn.FullyConnectedNet(
            [input_dim]
            + [
                1,
            ],
            torch.nn.functional.silu,
        )
        # Reshape
        self.reshape = reshape_irreps(self.irreps_out, cueq_config=self.cueq_config)

    def forward(
        self,
        node_attrs: torch.Tensor,
        node_feats: torch.Tensor,
        edge_attrs: torch.Tensor,
        edge_feats: torch.Tensor,  # (n_edges, n_basis)
        edge_index: torch.Tensor,
        magmom_node_inv_feats: torch.Tensor,
        magmom_node_attrs: torch.Tensor,
        cutoff: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        sender = edge_index[0]
        receiver = edge_index[1]

        num_nodes = node_feats.shape[0]

        # residue connection
        sc = self.skip_tp(node_feats, node_attrs)
        node_feats = self.linear_up(node_feats)

        # broadcast node feats to number of nodes
        magmom_inv_feats_j = magmom_node_inv_feats[sender]
        edge_feats_with_magmom = torch.cat([edge_feats, magmom_inv_feats_j], dim=-1)

        # combined learnable radial
        tp_weights = self.conv_tp_weights(edge_feats_with_magmom)

        # density normalization
        edge_density = torch.tanh(self.density_fn(edge_feats) ** 2)

        tp_weights = tp_weights * cutoff
        edge_density = edge_density * cutoff

        mji = self.conv_tp(
            node_feats[sender], edge_attrs, tp_weights
        )  # [n_edges, irreps]

        # No envelope: magmom_conv_tp is linear in mji, which already carries it
        tp_weights_magmom = self.conv_tp_weights_magmom(edge_feats_with_magmom)

        magmom_mji = self.magmom_conv_tp(
            mji, magmom_node_attrs[sender], tp_weights_magmom
        )  # [n_edges, irreps]

        density = scatter_sum(
            src=edge_density, index=receiver, dim=0, dim_size=num_nodes
        )  # [n_nodes, 1]

        magmom_message = scatter_sum(
            src=magmom_mji,
            index=receiver,
            dim=0,
            dim_size=num_nodes,
        )

        magmom_message = self.magmom_linear(magmom_message) / (density + 1)

        return (
            self.reshape(magmom_message),
            sc,
        )  # [n_nodes, channels, (lmax + 1)**2]


class MagneticRealAgnosticNonSpinOrbitCoupledDensityInteractionBlock(
    MagneticInteractionBlock
):
    """
    Non-SOC interaction block that constructs A_{k k' l l' m m'} = sum_j φ_{k l m}(r_j) φ'_{k' l' m'}(m_j)
    via pointwise (k,k') contraction (CP decomposition).
    """

    def _setup(self) -> None:
        if not hasattr(self, "cueq_config"):
            self.cueq_config = None
        self._ir_mul_layout = (
            getattr(self.cueq_config, "layout_str", "mul_ir") == "ir_mul"
            if self.cueq_config is not None
            else False
        )

        self.linear_up = Linear(
            self.node_feats_irreps,
            self.node_feats_irreps,
            internal_weights=True,
            shared_weights=True,
            cueq_config=self.cueq_config,
        )

        irreps_r_mid, instr_r = tp_out_irreps_with_instructions(
            self.node_feats_irreps,
            self.edge_attrs_irreps,
            self.target_irreps,
        )
        self.conv_tp_r = TensorProduct(
            self.node_feats_irreps,
            self.edge_attrs_irreps,
            irreps_r_mid,
            instructions=instr_r,
            shared_weights=False,
            internal_weights=False,
            cueq_config=None,
        )

        # The spin factor must stay spin-pure. conv_tp_m's output is consumed as the SPIN
        # axis of A_msg, so any spatial angular content entering here is later reduced
        # against the magmom CG basis -- a spatial index contracted as a spin index. That
        # admits SOC-type invariants (node 1o (x) magmom 1o -> 0e is r.m), which are
        # invariant under a JOINT rotation but not under rotating space alone, breaking
        # E(Rr, m) = E(r, m). Restricting to the l=0 part keeps the product a channel mix
        # of the magmom attributes, which is spin-pure for any hidden_irreps.
        # For scalar node_feats this is a no-op (bit-identical), so existing L=0
        # checkpoints are unaffected. See mace/modules/docs/nonsoc_model_spec.md.
        self.node_feats_scalar_irreps = o3.Irreps(
            [(mul, ir) for mul, ir in self.node_feats_irreps if ir.l == 0]
        )
        # forward() takes the CONTIGUOUS slice node_feats[:, :n_node_feats_scalar] as the
        # spin-pure input to conv_tp_m. That is valid only if every l==0 block forms an
        # EXACT leading prefix. Checking only that the first block is scalar is too weak
        # (e.g. 8x0e+8x1o+8x0e passes, yet the slice spills into the 1o block and leaks a
        # spatial index into the spin factor -- the r.m SOC term the non-SOC model
        # forbids). Verify the full contiguous prefix, and raise (not assert, which `-O`
        # strips). See mace/modules/docs/nonsoc_model_spec.md section 3.1.
        _n_scalar_blocks = len(self.node_feats_scalar_irreps)
        if (
            o3.Irreps(self.node_feats_irreps[:_n_scalar_blocks])
            != self.node_feats_scalar_irreps
        ):
            raise ValueError(
                f"node_feats={self.node_feats_irreps} does not list ALL its l==0 scalars "
                "as a contiguous leading prefix; the slice [:, :n_node_feats_scalar] in "
                "forward() would mix spatial (l>0) components into the spin factor, "
                "breaking the non-SOC spin-purity rule E(Rr,m)=E(r,m). Reorder so every "
                "scalar irrep precedes every l>0 irrep."
            )
        self.n_node_feats_scalar = self.node_feats_scalar_irreps.dim

        # Filter the spin output by the MAGMOM angular range, not by target_irreps.
        # target_irreps carries the SPATIAL max_ell, and space and spin are independent
        # factors of O(3)_space x SO(3)_spin: using it here silently truncated the spin
        # axis at max_ell, so max_m_ell > max_ell produced a magmom CG basis that no
        # longer matched the tensor it contracts (a hard einsum size error). Since in1 is
        # scalar-only, admitting every magmom irrep is exactly the right target.
        # No-op whenever max_m_ell <= max_ell, which covers every model trained so far.
        magmom_target_irreps = o3.Irreps(
            [(1, ir) for _, ir in self.magmom_node_attrs_irreps]
        )
        irreps_m_mid, instr_m = tp_out_irreps_with_instructions(
            self.node_feats_scalar_irreps,
            self.magmom_node_attrs_irreps,
            magmom_target_irreps,
        )
        self.conv_tp_m = TensorProduct(
            self.node_feats_scalar_irreps,
            self.magmom_node_attrs_irreps,
            irreps_m_mid,
            instructions=instr_m,
            shared_weights=False,
            internal_weights=False,
            cueq_config=None,
        )

        input_dim = self.edge_feats_irreps.num_irreps
        magmom_input_dim = self.magmom_node_inv_feats_irreps.num_irreps
        self.conv_tp_r_weights = nn.FullyConnectedNet(
            [input_dim + magmom_input_dim]
            + self.radial_MLP
            + [self.conv_tp_r.weight_numel],
            torch.nn.functional.silu,
        )
        self.conv_tp_m_weights = nn.FullyConnectedNet(
            [input_dim + magmom_input_dim]
            + self.radial_MLP
            + [self.conv_tp_m.weight_numel],
            torch.nn.functional.silu,
        )

        num_features = self.target_irreps.count(o3.Irrep(0, 1))
        self._project_messages = o3.Irreps(self.node_feats_irreps).lmax > 0
        if self._project_messages:
            self._r_msg_irreps = o3.Irreps(self.target_irreps)
            self._m_msg_irreps = o3.Irreps(
                [
                    (num_features, ir.ir)
                    for ir in o3.Irreps(self.magmom_node_attrs_irreps)
                ]
            )
            self.linear_r_proj = Linear(
                self.conv_tp_r.irreps_out,
                self._r_msg_irreps,
                internal_weights=True,
                shared_weights=True,
                cueq_config=self.cueq_config,
            )
            self.linear_m_proj = Linear(
                self.conv_tp_m.irreps_out,
                self._m_msg_irreps,
                internal_weights=True,
                shared_weights=True,
                cueq_config=self.cueq_config,
            )
        else:
            self._r_msg_irreps = self.conv_tp_r.irreps_out
            self._m_msg_irreps = self.conv_tp_m.irreps_out

        self.reshape_tp_m_mji = reshape_irreps(
            self._m_msg_irreps, cueq_config=self.cueq_config
        )
        self.inv_reshape_tp_m_mji = inverse_reshape_irreps(
            self._m_msg_irreps, cueq_config=self.cueq_config
        )

        self.reshape_tp_r_mji = reshape_irreps(
            self._r_msg_irreps, cueq_config=self.cueq_config
        )
        self.inv_reshape_tp_r_mji = inverse_reshape_irreps(
            self._r_msg_irreps, cueq_config=self.cueq_config
        )

        self.irreps_out = self.target_irreps

        # One [k, k] channel-mix per (spatial irrep, magmom irrep) block of pooled_A.
        # All r- and m-message irreps share a single channel count k, asserted below,
        # because the block loop in forward() indexes both with the same k.
        _muls = {mul for mul, _ in self._r_msg_irreps} | {
            mul for mul, _ in self._m_msg_irreps
        }
        assert len(_muls) == 1, (
            "block-weight loop assumes one shared channel count k; got "
            f"r={list(self._r_msg_irreps)} m={list(self._m_msg_irreps)}"
        )
        k_size = _muls.pop()
        self.linear_block_weight_list = torch.nn.ParameterList(
            torch.nn.ParameterList(
                torch.nn.Parameter(torch.randn(k_size, k_size) / np.sqrt(k_size))
                for _ in self._m_msg_irreps
            )
            for _ in self._r_msg_irreps
        )

        self.density_fn = nn.FullyConnectedNet(
            [input_dim] + [1],
            torch.nn.functional.silu,
        )
        self.density_fn_magmom = nn.FullyConnectedNet(
            [magmom_input_dim] + [1],
            torch.nn.functional.silu,
        )
        self.density_gate = nn.FullyConnectedNet(
            [2, 1],
            torch.nn.functional.silu,
        )

        self.reshape = reshape_irreps(self.irreps_out, cueq_config=self.cueq_config)

    def forward(
        self,
        node_attrs: torch.Tensor,
        node_feats: torch.Tensor,
        edge_attrs: torch.Tensor,
        edge_feats: torch.Tensor,
        edge_index: torch.Tensor,
        magmom_node_inv_feats: torch.Tensor,
        magmom_node_attrs: torch.Tensor,
        couple_SO: Optional[bool] = False,
    ) -> Tuple[torch.Tensor, None]:

        sender, receiver = edge_index
        _num_edges = len(sender)
        num_nodes = node_feats.shape[0]

        node_feats = self.linear_up(node_feats)
        magmom_inv_feats_j = magmom_node_inv_feats[sender]

        edge_feats_with_magmom = torch.cat([edge_feats, magmom_inv_feats_j], dim=-1)

        tp_r_weights = self.conv_tp_r_weights(edge_feats_with_magmom)
        tp_m_weights = self.conv_tp_m_weights(edge_feats_with_magmom)

        edge_density = torch.tanh(self.density_fn(edge_feats) ** 2)
        edge_density_magmom = torch.tanh(
            self.density_fn_magmom(magmom_inv_feats_j) ** 2
        )

        r_msg = self.conv_tp_r(node_feats[sender], edge_attrs, tp_r_weights)
        m_msg = self.conv_tp_m(
            node_feats[sender][:, : self.n_node_feats_scalar],
            magmom_node_attrs[sender],
            tp_m_weights,
        )

        if self._project_messages:
            r_msg = self.linear_r_proj(r_msg)
            m_msg = self.linear_m_proj(m_msg)

        r_msg = self.reshape_tp_r_mji(r_msg)
        m_msg = self.reshape_tp_m_mji(m_msg)
        # reshape_irreps emits [batch, channel, angular] in the default mul_ir layout and
        # [batch, angular, channel] under cueq's ir_mul; both are paired into
        # [batch, channel, angular_r, angular_m].
        if self._ir_mul_layout:
            A_msg = torch.einsum("blk,bpk->bklp", r_msg, m_msg)
        else:
            A_msg = torch.einsum("bkl,bkp->bklp", r_msg, m_msg)

        pooled_A = scatter_sum(src=A_msg, index=receiver, dim=0, dim_size=num_nodes)

        density = scatter_sum(
            src=edge_density, index=receiver, dim=0, dim_size=num_nodes
        )
        density_magmom = scatter_sum(
            src=edge_density_magmom, index=receiver, dim=0, dim_size=num_nodes
        )
        gate = torch.sigmoid(
            self.density_gate(torch.cat([density, density_magmom], dim=-1))
        )
        density = gate * density + (1.0 - gate) * density_magmom
        density = density + 1.0

        pooled_A_transformed = torch.zeros_like(pooled_A)

        # reshape_irreps has already factored multiplicity into the channel axis, so the
        # remaining angular axis has length sum(ir.dim) and the offsets stride by ir.dim.
        r_dim_offsets = np.cumsum([0] + [ir.dim for _, ir in self._r_msg_irreps])
        m_dim_offsets = np.cumsum([0] + [ir.dim for _, ir in self._m_msg_irreps])

        for i_l in range(len(self._r_msg_irreps)):
            dim_r_start, dim_r_end = r_dim_offsets[i_l], r_dim_offsets[i_l + 1]

            for j_l in range(len(self._m_msg_irreps)):
                dim_m_start, dim_m_end = m_dim_offsets[j_l], m_dim_offsets[j_l + 1]

                W_block = self.linear_block_weight_list[i_l][j_l]  # [k, k']

                A_block = pooled_A[:, :, dim_r_start:dim_r_end, dim_m_start:dim_m_end]

                A_transformed = torch.einsum("bkdq,km->bmdq", A_block, W_block)

                pooled_A_transformed[
                    :, :, dim_r_start:dim_r_end, dim_m_start:dim_m_end
                ] = A_transformed

        pooled_A = pooled_A_transformed / density.unsqueeze(-1).unsqueeze(-1)

        if couple_SO:
            raise ValueError("SOC coupling not implemented in this non-SOC block.")

        return pooled_A, None


def pooled_outer_product(
    r: torch.Tensor, m: torch.Tensor, receiver: torch.Tensor, num_nodes: int
) -> torch.Tensor:
    """sum_{e: receiver[e]=i} r[e, k, l] * m[e, k, p]  ->  [num_nodes, k, l, p].

    Same result as scatter_sum(einsum("ekl,ekp->eklp", r, m), receiver), but the edges
    are grouped by receiver into zero-padded blocks and summed with a batched matmul, so
    the per-edge outer product is never materialised (in the forward or the backward).
    """
    n_edges, k, n_l = r.shape
    n_p = m.shape[-1]
    if n_edges == 0:
        return r.new_zeros(num_nodes, k, n_l, n_p)
    order = torch.argsort(receiver, stable=True)
    recv = receiver[order]
    counts = torch.bincount(recv, minlength=num_nodes)
    slot = torch.arange(n_edges, device=r.device) - (torch.cumsum(counts, 0) - counts)[recv]
    max_nb = int(counts.max())
    r_pad = r.new_zeros(num_nodes, max_nb, k, n_l).index_put((recv, slot), r[order])
    m_pad = m.new_zeros(num_nodes, max_nb, k, n_p).index_put((recv, slot), m[order])
    return torch.einsum("njkl,njkp->nklp", r_pad, m_pad)


class MagneticRealAgnosticNonSpinOrbitCoupledDensityEnvelopeInteractionBlock(
    MagneticInteractionBlock
):
    """
    Non-SOC interaction block that constructs A_{k k' l l' m m'} = sum_j φ_{k l m}(r_j) φ'_{k' l' m'}(m_j)
    via pointwise (k,k') contraction (CP decomposition), with the cutoff envelope applied
    outside the radial basis.

    MagneticRealAgnosticNonSpinOrbitCoupledDensityInteractionBlock builds its radial weights
    from [edge_feats, magmom_feats_j]. The envelope sits inside edge_feats there, but the
    neighbour's moment features do not vanish at r_max, so neither do the weights: the
    energy steps whenever an atom crosses r_max (also at zero moment, since the magmom
    Chebyshev basis is nonzero there).

    Here the radial basis carries no envelope (the model sets apply_cutoff=False, so
    edge_feats is the raw basis) and the envelope u(r_ij) is applied once: to
    conv_tp_r_weights (the message A = r_msg (x) m_msg then carries a single u) and to
    both edge densities. Parameter names and shapes are those of the non-envelope block.
    """

    # Tells MagneticNonSOCScaleShiftMACE to build the radial basis without the envelope
    # and to pass `cutoff` to every interaction.
    apply_envelope: bool = True
    # Sum r_msg (x) m_msg over each atom's neighbours as a batched matmul instead of
    # materialising the per-edge outer product [n_edges, k, L_r, L_m].
    pool_by_receiver: bool = True

    def _setup(self) -> None:
        if not hasattr(self, "cueq_config"):
            self.cueq_config = None
        self._ir_mul_layout = (
            getattr(self.cueq_config, "layout_str", "mul_ir") == "ir_mul"
            if self.cueq_config is not None
            else False
        )

        self.linear_up = Linear(
            self.node_feats_irreps,
            self.node_feats_irreps,
            internal_weights=True,
            shared_weights=True,
            cueq_config=self.cueq_config,
        )

        irreps_r_mid, instr_r = tp_out_irreps_with_instructions(
            self.node_feats_irreps,
            self.edge_attrs_irreps,
            self.target_irreps,
        )
        self.conv_tp_r = TensorProduct(
            self.node_feats_irreps,
            self.edge_attrs_irreps,
            irreps_r_mid,
            instructions=instr_r,
            shared_weights=False,
            internal_weights=False,
            cueq_config=None,
        )

        # The spin factor must stay spin-pure. conv_tp_m's output is consumed as the SPIN
        # axis of A_msg, so any spatial angular content entering here is later reduced
        # against the magmom CG basis -- a spatial index contracted as a spin index. That
        # admits SOC-type invariants (node 1o (x) magmom 1o -> 0e is r.m), which are
        # invariant under a JOINT rotation but not under rotating space alone, breaking
        # E(Rr, m) = E(r, m). Restricting to the l=0 part keeps the product a channel mix
        # of the magmom attributes, which is spin-pure for any hidden_irreps.
        # For scalar node_feats this is a no-op (bit-identical), so existing L=0
        # checkpoints are unaffected. See mace/modules/docs/nonsoc_model_spec.md.
        self.node_feats_scalar_irreps = o3.Irreps(
            [(mul, ir) for mul, ir in self.node_feats_irreps if ir.l == 0]
        )
        # forward() takes the CONTIGUOUS slice node_feats[:, :n_node_feats_scalar] as the
        # spin-pure input to conv_tp_m. That is valid only if every l==0 block forms an
        # EXACT leading prefix. Checking only that the first block is scalar is too weak
        # (e.g. 8x0e+8x1o+8x0e passes, yet the slice spills into the 1o block and leaks a
        # spatial index into the spin factor -- the r.m SOC term the non-SOC model
        # forbids). Verify the full contiguous prefix, and raise (not assert, which `-O`
        # strips). See mace/modules/docs/nonsoc_model_spec.md section 3.1.
        _n_scalar_blocks = len(self.node_feats_scalar_irreps)
        if (
            o3.Irreps(self.node_feats_irreps[:_n_scalar_blocks])
            != self.node_feats_scalar_irreps
        ):
            raise ValueError(
                f"node_feats={self.node_feats_irreps} does not list ALL its l==0 scalars "
                "as a contiguous leading prefix; the slice [:, :n_node_feats_scalar] in "
                "forward() would mix spatial (l>0) components into the spin factor, "
                "breaking the non-SOC spin-purity rule E(Rr,m)=E(r,m). Reorder so every "
                "scalar irrep precedes every l>0 irrep."
            )
        self.n_node_feats_scalar = self.node_feats_scalar_irreps.dim

        # Filter the spin output by the MAGMOM angular range, not by target_irreps.
        # target_irreps carries the SPATIAL max_ell, and space and spin are independent
        # factors of O(3)_space x SO(3)_spin: using it here silently truncated the spin
        # axis at max_ell, so max_m_ell > max_ell produced a magmom CG basis that no
        # longer matched the tensor it contracts (a hard einsum size error). Since in1 is
        # scalar-only, admitting every magmom irrep is exactly the right target.
        # No-op whenever max_m_ell <= max_ell, which covers every model trained so far.
        magmom_target_irreps = o3.Irreps(
            [(1, ir) for _, ir in self.magmom_node_attrs_irreps]
        )
        irreps_m_mid, instr_m = tp_out_irreps_with_instructions(
            self.node_feats_scalar_irreps,
            self.magmom_node_attrs_irreps,
            magmom_target_irreps,
        )
        self.conv_tp_m = TensorProduct(
            self.node_feats_scalar_irreps,
            self.magmom_node_attrs_irreps,
            irreps_m_mid,
            instructions=instr_m,
            shared_weights=False,
            internal_weights=False,
            cueq_config=None,
        )

        input_dim = self.edge_feats_irreps.num_irreps
        magmom_input_dim = self.magmom_node_inv_feats_irreps.num_irreps
        self.conv_tp_r_weights = nn.FullyConnectedNet(
            [input_dim + magmom_input_dim]
            + self.radial_MLP
            + [self.conv_tp_r.weight_numel],
            torch.nn.functional.silu,
        )
        self.conv_tp_m_weights = nn.FullyConnectedNet(
            [input_dim + magmom_input_dim]
            + self.radial_MLP
            + [self.conv_tp_m.weight_numel],
            torch.nn.functional.silu,
        )

        num_features = self.target_irreps.count(o3.Irrep(0, 1))
        self._project_messages = o3.Irreps(self.node_feats_irreps).lmax > 0
        if self._project_messages:
            self._r_msg_irreps = o3.Irreps(self.target_irreps)
            self._m_msg_irreps = o3.Irreps(
                [
                    (num_features, ir.ir)
                    for ir in o3.Irreps(self.magmom_node_attrs_irreps)
                ]
            )
            self.linear_r_proj = Linear(
                self.conv_tp_r.irreps_out,
                self._r_msg_irreps,
                internal_weights=True,
                shared_weights=True,
                cueq_config=self.cueq_config,
            )
            self.linear_m_proj = Linear(
                self.conv_tp_m.irreps_out,
                self._m_msg_irreps,
                internal_weights=True,
                shared_weights=True,
                cueq_config=self.cueq_config,
            )
        else:
            self._r_msg_irreps = self.conv_tp_r.irreps_out
            self._m_msg_irreps = self.conv_tp_m.irreps_out

        self.reshape_tp_m_mji = reshape_irreps(
            self._m_msg_irreps, cueq_config=self.cueq_config
        )
        self.inv_reshape_tp_m_mji = inverse_reshape_irreps(
            self._m_msg_irreps, cueq_config=self.cueq_config
        )

        self.reshape_tp_r_mji = reshape_irreps(
            self._r_msg_irreps, cueq_config=self.cueq_config
        )
        self.inv_reshape_tp_r_mji = inverse_reshape_irreps(
            self._r_msg_irreps, cueq_config=self.cueq_config
        )

        self.irreps_out = self.target_irreps

        # One [k, k] channel-mix per (spatial irrep, magmom irrep) block of pooled_A.
        # All r- and m-message irreps share a single channel count k, asserted below,
        # because the block loop in forward() indexes both with the same k.
        _muls = {mul for mul, _ in self._r_msg_irreps} | {
            mul for mul, _ in self._m_msg_irreps
        }
        assert len(_muls) == 1, (
            "block-weight loop assumes one shared channel count k; got "
            f"r={list(self._r_msg_irreps)} m={list(self._m_msg_irreps)}"
        )
        k_size = _muls.pop()
        self.linear_block_weight_list = torch.nn.ParameterList(
            torch.nn.ParameterList(
                torch.nn.Parameter(torch.randn(k_size, k_size) / np.sqrt(k_size))
                for _ in self._m_msg_irreps
            )
            for _ in self._r_msg_irreps
        )

        self.density_fn = nn.FullyConnectedNet(
            [input_dim] + [1],
            torch.nn.functional.silu,
        )
        self.density_fn_magmom = nn.FullyConnectedNet(
            [magmom_input_dim] + [1],
            torch.nn.functional.silu,
        )
        self.density_gate = nn.FullyConnectedNet(
            [2, 1],
            torch.nn.functional.silu,
        )

        self.reshape = reshape_irreps(self.irreps_out, cueq_config=self.cueq_config)

    def forward(
        self,
        node_attrs: torch.Tensor,
        node_feats: torch.Tensor,
        edge_attrs: torch.Tensor,
        edge_feats: torch.Tensor,
        edge_index: torch.Tensor,
        magmom_node_inv_feats: torch.Tensor,
        magmom_node_attrs: torch.Tensor,
        couple_SO: Optional[bool] = False,
        cutoff: Optional[torch.Tensor] = None,  # u(r_ij), [n_edges, 1]; required
    ) -> Tuple[torch.Tensor, None]:
        if cutoff is None:
            raise ValueError(
                f"{self.__class__.__name__} needs the per-edge envelope `cutoff`; the "
                "model must build the radial basis with apply_cutoff=False and pass it."
            )

        sender, receiver = edge_index
        _num_edges = len(sender)
        num_nodes = node_feats.shape[0]

        node_feats = self.linear_up(node_feats)
        magmom_inv_feats_j = magmom_node_inv_feats[sender]

        edge_feats_with_magmom = torch.cat([edge_feats, magmom_inv_feats_j], dim=-1)

        tp_r_weights = self.conv_tp_r_weights(edge_feats_with_magmom)
        tp_m_weights = self.conv_tp_m_weights(edge_feats_with_magmom)

        edge_density = torch.tanh(self.density_fn(edge_feats) ** 2)
        edge_density_magmom = torch.tanh(
            self.density_fn_magmom(magmom_inv_feats_j) ** 2
        )
        # Applied once per message: A_msg = r_msg (x) m_msg, so only the r factor takes it.
        tp_r_weights = tp_r_weights * cutoff
        edge_density = edge_density * cutoff
        edge_density_magmom = edge_density_magmom * cutoff

        r_msg = self.conv_tp_r(node_feats[sender], edge_attrs, tp_r_weights)
        m_msg = self.conv_tp_m(
            node_feats[sender][:, : self.n_node_feats_scalar],
            magmom_node_attrs[sender],
            tp_m_weights,
        )

        if self._project_messages:
            r_msg = self.linear_r_proj(r_msg)
            m_msg = self.linear_m_proj(m_msg)

        r_msg = self.reshape_tp_r_mji(r_msg)
        m_msg = self.reshape_tp_m_mji(m_msg)
        # reshape_irreps emits [batch, channel, angular] in the default mul_ir layout and
        # [batch, angular, channel] under cueq's ir_mul; both are paired into
        # [batch, channel, angular_r, angular_m].
        if self.pool_by_receiver:
            if self._ir_mul_layout:
                r_msg, m_msg = r_msg.transpose(1, 2), m_msg.transpose(1, 2)
            pooled_A = pooled_outer_product(r_msg, m_msg, receiver, num_nodes)
        else:
            if self._ir_mul_layout:
                A_msg = torch.einsum("blk,bpk->bklp", r_msg, m_msg)
            else:
                A_msg = torch.einsum("bkl,bkp->bklp", r_msg, m_msg)
            pooled_A = scatter_sum(src=A_msg, index=receiver, dim=0, dim_size=num_nodes)

        density = scatter_sum(
            src=edge_density, index=receiver, dim=0, dim_size=num_nodes
        )
        density_magmom = scatter_sum(
            src=edge_density_magmom, index=receiver, dim=0, dim_size=num_nodes
        )
        gate = torch.sigmoid(
            self.density_gate(torch.cat([density, density_magmom], dim=-1))
        )
        density = gate * density + (1.0 - gate) * density_magmom
        density = density + 1.0

        pooled_A_transformed = torch.zeros_like(pooled_A)

        # reshape_irreps has already factored multiplicity into the channel axis, so the
        # remaining angular axis has length sum(ir.dim) and the offsets stride by ir.dim.
        r_dim_offsets = np.cumsum([0] + [ir.dim for _, ir in self._r_msg_irreps])
        m_dim_offsets = np.cumsum([0] + [ir.dim for _, ir in self._m_msg_irreps])

        for i_l in range(len(self._r_msg_irreps)):
            dim_r_start, dim_r_end = r_dim_offsets[i_l], r_dim_offsets[i_l + 1]

            for j_l in range(len(self._m_msg_irreps)):
                dim_m_start, dim_m_end = m_dim_offsets[j_l], m_dim_offsets[j_l + 1]

                W_block = self.linear_block_weight_list[i_l][j_l]  # [k, k']

                A_block = pooled_A[:, :, dim_r_start:dim_r_end, dim_m_start:dim_m_end]

                A_transformed = torch.einsum("bkdq,km->bmdq", A_block, W_block)

                pooled_A_transformed[
                    :, :, dim_r_start:dim_r_end, dim_m_start:dim_m_end
                ] = A_transformed

        pooled_A = pooled_A_transformed / density.unsqueeze(-1).unsqueeze(-1)

        if couple_SO:
            raise ValueError("SOC coupling not implemented in this non-SOC block.")

        return pooled_A, None


class ProductRadial(torch.nn.Module):
    """Weights linear in the product basis R_n(r) M_k(|m|):
        w_p = sum_{n,k} W[p, n, k] R_n M_k,
    an explicit radial-magnitude product-basis parameterisation (inspired by magnetic
    MTP's radial functions, not equivalent to them). No bias (a bias would have to sit inside
    the envelope, which the caller applies to the result)."""

    def __init__(self, n_radial: int, n_moment: int, n_out: int) -> None:
        super().__init__()
        self.n_radial, self.n_moment = n_radial, n_moment
        self.weight = torch.nn.Parameter(
            torch.randn(n_out, n_radial * n_moment) / np.sqrt(n_radial * n_moment)
        )

    def forward(self, radial_and_moment: torch.Tensor) -> torch.Tensor:
        # the parent block passes the concatenation [R; M]
        radial = radial_and_moment[:, : self.n_radial]
        moment = radial_and_moment[:, self.n_radial :]
        product = (radial.unsqueeze(-1) * moment.unsqueeze(-2)).flatten(start_dim=1)
        return torch.nn.functional.linear(product, self.weight)


class LowRankProductRadial(torch.nn.Module):
    """Rank-Q factorisation of ProductRadial: w_p = sum_a C[p, a] (A R)_a (B M)_a."""

    def __init__(self, n_radial: int, n_moment: int, n_out: int, rank: int) -> None:
        super().__init__()
        self.n_radial = n_radial
        self.radial_proj = torch.nn.Parameter(torch.randn(rank, n_radial) / np.sqrt(n_radial))
        self.moment_proj = torch.nn.Parameter(torch.randn(rank, n_moment) / np.sqrt(n_moment))
        self.output_proj = torch.nn.Parameter(torch.randn(n_out, rank) / np.sqrt(rank))

    def forward(self, radial_and_moment: torch.Tensor) -> torch.Tensor:
        radial = radial_and_moment[:, : self.n_radial]
        moment = radial_and_moment[:, self.n_radial :]
        z = (radial @ self.radial_proj.T) * (moment @ self.moment_proj.T)
        return z @ self.output_proj.T


class EdgeIndependentWeights(torch.nn.Module):
    """One learned weight vector, the same for every edge (the input only sets the count)."""

    def __init__(self, n_out: int) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(n_out))

    def forward(self, radial_and_moment: torch.Tensor) -> torch.Tensor:
        return self.weight.unsqueeze(0).expand(radial_and_moment.shape[0], -1)


def _scalar_basis_dims(block) -> Tuple[int, int]:
    """Sizes of the spatial radial basis and the moment-magnitude basis (both scalars)."""
    for irreps in (block.edge_feats_irreps, block.magmom_node_inv_feats_irreps):
        if any(ir != o3.Irrep("0e") for _, ir in o3.Irreps(irreps)):
            raise ValueError(f"product radial heads need scalar basis inputs, got {irreps}")
    return o3.Irreps(block.edge_feats_irreps).dim, o3.Irreps(block.magmom_node_inv_feats_irreps).dim


class MagneticRealAgnosticNonSpinOrbitCoupledDensityEnvelopeProductRadialInteractionBlock(
    MagneticRealAgnosticNonSpinOrbitCoupledDensityEnvelopeInteractionBlock
):
    """The envelope block with the radial weights linear in the product basis
    R_n(r_ij) M_k(|m_j|) instead of an MLP of the concatenation [R; M]:

        w^r_p = u(r_ij) sum_{n,k} W^r[p, n, k] R_n(r_ij) M_k(|m_j|)
        w^m_q =         sum_{n,k} W^m[q, n, k] R_n(r_ij) M_k(|m_j|)

    The envelope u multiplies only the r weights, as in the parent block, so the message
    A = r_msg (x) m_msg carries it once. Everything after the weights is the parent's."""

    def _setup(self) -> None:
        super()._setup()
        n_radial, n_moment = _scalar_basis_dims(self)
        self.conv_tp_r_weights = ProductRadial(n_radial, n_moment, self.conv_tp_r.weight_numel)
        self.conv_tp_m_weights = ProductRadial(n_radial, n_moment, self.conv_tp_m.weight_numel)



class MagneticRealAgnosticNonSpinOrbitCoupledDensityEnvelopeJointRadialInteractionBlock(
    MagneticRealAgnosticNonSpinOrbitCoupledDensityEnvelopeInteractionBlock
):
    """One joint radial-magnitude coefficient: the r weights are linear in R_n M_k (times
    u(r_ij)) and the m weights are one learned vector, the same for every edge (the spin
    attributes already carry the moment's direction and size). Cheaper and less redundant
    than two product heads, whose product is quadratic in R_n M_k. It is one joint TP
    coefficient head, not the only magnitude dependence of the block: the solid harmonics
    and the magnetic density normalisation still depend on |m|."""

    def _setup(self) -> None:
        super()._setup()
        n_radial, n_moment = _scalar_basis_dims(self)
        self.conv_tp_r_weights = ProductRadial(n_radial, n_moment, self.conv_tp_r.weight_numel)
        self.conv_tp_m_weights = EdgeIndependentWeights(self.conv_tp_m.weight_numel)



class MagneticRealAgnosticNonSpinOrbitCoupledDensityEnvelopeLowRankRadialInteractionBlock(
    MagneticRealAgnosticNonSpinOrbitCoupledDensityEnvelopeInteractionBlock
):
    """The product-basis block with each weight tensor factorised to a FIXED rank 32:
    w_p = sum_a C[p, a] (A R)_a (B M)_a, u(r_ij) on the r weights. Another rank needs its
    own subclass (the rank is read when the heads are built, not afterwards)."""

    radial_rank: int = 32

    def _setup(self) -> None:
        super()._setup()
        n_radial, n_moment = _scalar_basis_dims(self)
        self.conv_tp_r_weights = LowRankProductRadial(
            n_radial, n_moment, self.conv_tp_r.weight_numel, self.radial_rank)
        self.conv_tp_m_weights = LowRankProductRadial(
            n_radial, n_moment, self.conv_tp_m.weight_numel, self.radial_rank)



@compile_mode("script")
class ScaleShiftBlock(torch.nn.Module):
    def __init__(self, scale: float, shift: float):
        super().__init__()
        self.register_buffer(
            "scale",
            torch.tensor(scale, dtype=torch.get_default_dtype()),
        )
        self.register_buffer(
            "shift",
            torch.tensor(shift, dtype=torch.get_default_dtype()),
        )

    def forward(self, x: torch.Tensor, head: torch.Tensor) -> torch.Tensor:
        return (
            torch.atleast_1d(self.scale)[head] * x + torch.atleast_1d(self.shift)[head]
        )

    def __repr__(self):
        formatted_scale = (
            ", ".join([f"{x:.4f}" for x in self.scale])
            if self.scale.numel() > 1
            else f"{self.scale.item():.4f}"
        )
        formatted_shift = (
            ", ".join([f"{x:.4f}" for x in self.shift])
            if self.shift.numel() > 1
            else f"{self.shift.item():.4f}"
        )
        return f"{self.__class__.__name__}(scale={formatted_scale}, shift={formatted_shift})"


# LES-specific readout blocks
class LinearLesReadoutBlock(torch.nn.Module):
    """Predicts a 3x3 polarizability tensor from equivariant features.

    Combines scalar weights with vector features via outer products.
    Supports 1o (odd) and 1e (even) vector channels independently.
    """

    def __init__(
        self,
        irreps_in: o3.Irreps,
        make_w_pos: bool = True,
        cueq_config: Optional[CuEquivarianceConfig] = None,
    ):
        super().__init__()
        self.irreps_in = o3.Irreps(irreps_in)
        self.make_w_pos = make_w_pos
        # cueq uses ir_mul layout, which interleaves vector components differently.
        self.ir_mul = get_layout(cueq_config) == "ir_mul"

        self.linear = Linear(
            irreps_in=self.irreps_in,
            irreps_out=self.irreps_in,
            cueq_config=cueq_config,
        )

        self.scalar_slices: List[Tuple[int, int]] = []
        self.vector_1o_slices: List[Tuple[int, int]] = []
        self.vector_1e_slices: List[Tuple[int, int]] = []

        n_scalar = 0
        n_1o = 0
        n_1e = 0
        offset = 0

        for mul, ir in self.irreps_in:
            block_dim = mul * ir.dim

            if ir.l == 0 and ir.p == 1:  # 0e
                self.scalar_slices.append((offset, offset + block_dim))
                n_scalar += mul
            elif ir.l == 1 and ir.p == -1:  # 1o
                self.vector_1o_slices.append((offset, offset + block_dim))
                n_1o += mul
            elif ir.l == 1 and ir.p == 1:  # 1e
                self.vector_1e_slices.append((offset, offset + block_dim))
                n_1e += mul

            offset += block_dim

        if n_scalar == 0:
            raise ValueError("Need at least one 0e block for weights.")
        if n_1o + n_1e == 0:
            raise ValueError("Need at least one 1o or 1e block.")

        self.n_scalar = n_scalar
        self.n_1o = n_1o
        self.n_1e = n_1e

        self.scalar_to_weight_1o = (
            torch.nn.Linear(n_scalar, n_1o, bias=True) if n_1o > 0 else None
        )
        self.scalar_to_weight_1e = (
            torch.nn.Linear(n_scalar, n_1e, bias=True) if n_1e > 0 else None
        )

    def _collect_scalars(self, y: torch.Tensor) -> torch.Tensor:
        return torch.cat([y[:, s:e] for s, e in self.scalar_slices], dim=-1)

    def _collect_vectors(
        self, y: torch.Tensor, slices: List[Tuple[int, int]]
    ) -> torch.Tensor:
        vecs: List[torch.Tensor] = []
        for s, e in slices:
            block = y[:, s:e]
            if self.ir_mul:
                vecs.append(block.reshape(y.shape[0], 3, -1).transpose(1, 2))
            else:
                vecs.append(block.reshape(y.shape[0], -1, 3))
        return torch.cat(vecs, dim=1)

    def _dyadic_sum(self, w: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return (w[:, :, None, None] * v[:, :, None, :] * v[:, :, :, None]).sum(dim=1)

    def forward(
        self,
        x: torch.Tensor,
        heads: Optional[torch.Tensor] = None,  # pylint: disable=unused-argument
    ) -> torch.Tensor:
        if not hasattr(self, "ir_mul"):  # checkpoints saved before the cueq-layout fix
            self.ir_mul = False
        y = self.linear(x)
        s = self._collect_scalars(y)
        a = y.new_zeros((y.shape[0], 3, 3))

        if self.n_1o > 0 and self.scalar_to_weight_1o is not None:
            v_1o = self._collect_vectors(y, self.vector_1o_slices)
            w_1o = self.scalar_to_weight_1o(s)
            if self.make_w_pos:
                w_1o = w_1o**2
            a = a + self._dyadic_sum(w_1o, v_1o)

        if self.n_1e > 0 and self.scalar_to_weight_1e is not None:
            v_1e = self._collect_vectors(y, self.vector_1e_slices)
            w_1e = self.scalar_to_weight_1e(s)
            a = a + self._dyadic_sum(w_1e, v_1e)

        return a


@compile_mode("script")
class NonLinearLesReadoutBlock(torch.nn.Module):
    """Nonlinear version of LinearLesReadoutBlock using an MLP for channel mixing."""

    def __init__(
        self,
        irreps_in: o3.Irreps,
        hidden_dim: int = 32,
        cueq_config: Optional[CuEquivarianceConfig] = None,
    ):
        super().__init__()
        self.irreps_in = o3.Irreps(irreps_in)
        # cueq uses ir_mul layout, which interleaves vector components differently.
        self.ir_mul = get_layout(cueq_config) == "ir_mul"

        self.linear = Linear(
            irreps_in=self.irreps_in,
            irreps_out=self.irreps_in,
            cueq_config=cueq_config,
        )

        self._build_slices()

        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(self.n_scalar, hidden_dim),
            torch.nn.SiLU(),
            torch.nn.Linear(hidden_dim, self.n_1o * self.n_1o),
        )

    def _build_slices(self) -> None:
        # Record 0e/1o block boundaries instead of assuming uniform multiplicity
        # and [0e, 1o, ...] ordering.
        self.scalar_slices: List[Tuple[int, int]] = []
        self.vector_1o_slices: List[Tuple[int, int]] = []
        n_scalar = 0
        n_1o = 0
        offset = 0
        for mul, ir in self.irreps_in:
            block_dim = mul * ir.dim
            if ir.l == 0 and ir.p == 1:  # 0e
                self.scalar_slices.append((offset, offset + block_dim))
                n_scalar += mul
            elif ir.l == 1 and ir.p == -1:  # 1o
                self.vector_1o_slices.append((offset, offset + block_dim))
                n_1o += mul
            offset += block_dim

        if n_scalar == 0:
            raise ValueError("Need at least one 0e block for weights.")
        if n_1o == 0:
            raise ValueError("Need at least one 1o block.")

        self.n_scalar = n_scalar
        self.n_1o = n_1o

    def _collect_scalars(self, y: torch.Tensor) -> torch.Tensor:
        return torch.cat([y[:, s:e] for s, e in self.scalar_slices], dim=-1)

    def _collect_vectors(self, y: torch.Tensor) -> torch.Tensor:
        vecs: List[torch.Tensor] = []
        for s, e in self.vector_1o_slices:
            block = y[:, s:e]
            if self.ir_mul:
                vecs.append(block.reshape(y.shape[0], 3, -1).transpose(1, 2))
            else:
                vecs.append(block.reshape(y.shape[0], -1, 3))
        return torch.cat(vecs, dim=1)

    def forward(
        self,
        x: torch.Tensor,
        heads: Optional[torch.Tensor] = None,  # pylint: disable=unused-argument
    ) -> torch.Tensor:
        # checkpoints saved before the cueq-layout fix used a single `cdim`
        if not hasattr(self, "n_1o"):
            self.ir_mul = False
            self.irreps_in = o3.Irreps(self.irreps_in)
            self._build_slices()
        y = self.linear(x)
        s = self._collect_scalars(y)
        v = self._collect_vectors(y)
        M = self.mlp(s).reshape(y.shape[0], self.n_1o, self.n_1o)
        M = 0.5 * (M + M.transpose(-1, -2))
        tmp = torch.einsum("ncd,ndj->ncj", M, v)
        a = torch.einsum("nci,ncj->nij", tmp, v)
        return 0.5 * (a + a.transpose(-1, -2))
