"""Comparator Benchmark external open-source AI baseline architectures (matched input, scale, and parameter budget).

Implements three widely adopted structural-dynamics / neural-operator paradigms:
1. ResidualFNO1D   : 1D Fourier Neural Operator (Li et al., ICLR 2021)
2. ResidualDeepONet: Branch-Trunk Deep Operator Network (Lu et al., Nat. Mach. Intell. 2021)
3. ResidualPhyCNN  : Multi-Scale Causal Dilated CNN / TCN (Zhang et al., MSSP 2020)

All models reuse the exact same SpatiotemporalPhysicsEncoder conditioning front-end
(without the temporal Transformer) and the exact same residual scaling mechanism as
RT and RL, ensuring strict apples-to-apples capacity and conditioning parity.
"""
from __future__ import annotations

import argparse
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _build_shared_spatial_encoder(residual_mod, geometry_dim: int, args: argparse.Namespace):
    """Build the exact frozen conditioning front-end with temporal Transformer disabled."""
    return residual_mod.SpatiotemporalPhysicsEncoder(
        geometry_dim=geometry_dim,
        registry=None,
        enabled_params="alpha_x",
        config=residual_mod.SpatiotemporalPhysicsEncoderConfig(
            n_nodes=int(args.n_nodes),
            dof_per_node=int(args.dof_per_node),
            d_model=int(args.d_model),
            n_spatial_heads=int(args.n_spatial_heads),
            spatial_mlp_hidden_dim=int(args.spatial_mlp_hidden_dim),
            n_temporal_layers=int(args.n_temporal_layers),
            n_temporal_heads=int(args.n_temporal_heads),
            temporal_ff_dim=int(args.temporal_ff_dim),
            dropout=float(args.dropout),
            use_response_branch=bool(args.use_response_branch),
            use_load_branch=bool(args.use_load_branch),
            use_geometry_branch=bool(args.use_geometry_branch),
            condition_dynamic_branches_on_geometry=bool(args.condition_dynamic_branches_on_geometry),
            use_load_spectral_features=bool(args.use_load_spectral_features),
            load_spectral_feature_dim=(
                residual_mod.expected_load_spectral_feature_dim(
                    observations=str(args.load_spectral_observations),
                    bands=str(args.load_spectral_bands),
                    include_fxy_resultant=True,
                )
                if args.use_load_spectral_features
                else None
            ),
            load_spectral_window_size=int(args.load_spectral_window_size),
            load_spectral_freq_min=float(args.load_spectral_freq_min),
            load_spectral_freq_max=float(args.load_spectral_freq_max),
            load_spectral_bands=str(args.load_spectral_bands),
            load_spectral_observations=str(args.load_spectral_observations),
            load_spectral_last_k=int(args.load_spectral_last_k),
            load_spectral_active_rel_threshold=float(args.load_spectral_active_rel_threshold),
            load_spectral_active_abs_threshold=float(args.load_spectral_active_abs_threshold),
            load_spectral_normalize=True,
            temporal_window_size=int(args.temporal_window_size),
            use_temporal_transformer=False,
            use_phase_gated_decomposition=False,
            build_parameter_head=False,
        ),
    )


class _ResidualOutputMixin:
    """Shared residual clipping & scaling logic identical to FullOrderResidualBaseline."""

    def _init_scaling(self, residual_mod, residual_scale: torch.Tensor, args: argparse.Namespace) -> None:
        self._residual_mod = residual_mod
        self.register_buffer("residual_scale", residual_scale.view(1, 1, -1).to(dtype=torch.float32))
        self.residual_scale_mode = str(args.residual_scale_mode)
        self.local_scale_window_size = int(args.local_scale_window_size)
        self.local_scale_floor = float(args.local_scale_floor)
        self.residual_clip = float(args.residual_clip)

    def set_load_spectral_stats(self, mean: Optional[torch.Tensor], std: Optional[torch.Tensor]) -> None:
        if mean is None or std is None:
            return
        self.encoder.load_spectral_mean.copy_(mean.to(device=self.encoder.load_spectral_mean.device))
        self.encoder.load_spectral_std.copy_(std.to(device=self.encoder.load_spectral_std.device))

    def _scale_residual(self, u_static: torch.Tensor, residual_norm: torch.Tensor) -> dict[str, torch.Tensor]:
        if self.residual_clip > 0:
            residual_norm = self.residual_clip * torch.tanh(residual_norm / self.residual_clip)
        local_scale = self._residual_mod._causal_local_response_scale(
            u_static,
            window_size=self.local_scale_window_size,
            floor=self.local_scale_floor,
        ).to(device=u_static.device, dtype=u_static.dtype)
        if self.residual_scale_mode == "global_per_dof":
            scale = self.residual_scale.to(device=u_static.device, dtype=u_static.dtype)
        elif self.residual_scale_mode == "local_window":
            scale = local_scale
        else:
            raise ValueError(f"Unknown residual_scale_mode={self.residual_scale_mode!r}")
        residual = residual_norm.to(dtype=u_static.dtype) * scale
        return {
            "u_pred": u_static + residual,
            "residual_norm": residual_norm,
            "residual": residual,
            "residual_scale_used": scale,
            "local_response_scale": local_scale,
        }


# =========================================================================
# 1. 1D Fourier Neural Operator (FNO-1D, Li et al. ICLR 2021)
# =========================================================================
class SpectralConv1d(nn.Module):
    """1D Fourier layer: FFT -> linear transform on lowest `modes` -> IFFT."""

    def __init__(self, in_channels: int, out_channels: int, modes: int) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes = modes
        scale = 1.0 / (in_channels * out_channels)
        # Store real & imag separately as float32 parameters for maximum PyTorch/AdamW compatibility
        self.weight_real = nn.Parameter(scale * torch.randn(in_channels, out_channels, modes))
        self.weight_imag = nn.Parameter(scale * torch.randn(in_channels, out_channels, modes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T]
        B, C, T = x.shape
        x_ft = torch.fft.rfft(x, dim=-1)  # [B, C, T//2 + 1]
        m = min(self.modes, x_ft.shape[-1])
        xr = x_ft[:, :, :m].real
        xi = x_ft[:, :, :m].imag
        wr = self.weight_real[:, :, :m]
        wi = self.weight_imag[:, :, :m]
        out_r = torch.einsum("bim,iom->bom", xr, wr) - torch.einsum("bim,iom->bom", xi, wi)
        out_i = torch.einsum("bim,iom->bom", xr, wi) + torch.einsum("bim,iom->bom", xi, wr)
        out_ft = torch.zeros(B, self.out_channels, x_ft.shape[-1], device=x.device, dtype=x_ft.dtype)
        out_ft[:, :, :m] = torch.complex(out_r, out_i)
        return torch.fft.irfft(out_ft, n=T, dim=-1)


class FNO1dBlock(nn.Module):
    def __init__(self, width: int, modes: int, dropout: float) -> None:
        super().__init__()
        self.spectral = SpectralConv1d(width, width, modes)
        self.pointwise = nn.Conv1d(width, width, kernel_size=1)
        self.norm = nn.LayerNorm(width)
        self.drop = nn.Dropout(dropout)

    def forward(self, x_btc: torch.Tensor) -> torch.Tensor:
        # x_btc: [B, T, C]
        h = x_btc.transpose(1, 2)  # [B, C, T]
        y = (self.spectral(h) + self.pointwise(h)).transpose(1, 2)  # [B, T, C]
        y = self.drop(F.gelu(y))
        return self.norm(x_btc + y)


class ResidualFNO1D(_ResidualOutputMixin, nn.Module):
    """Baseline-conditioned 1D Fourier Neural Operator."""

    def __init__(
        self,
        *,
        residual_mod,
        geometry_dim: int,
        residual_scale: torch.Tensor,
        args: argparse.Namespace,
        n_layers: int = 2,
        modes: int = 16,
        fno_width: int = 32,
    ) -> None:
        super().__init__()
        self.model_family = "fno1d"
        self.n_dofs = int(args.n_nodes) * int(args.dof_per_node)
        d_model = int(args.d_model)
        self.encoder = _build_shared_spatial_encoder(residual_mod, geometry_dim, args)
        self.in_proj = nn.Linear(d_model, fno_width) if fno_width != d_model else nn.Identity()
        self.blocks = nn.ModuleList([FNO1dBlock(fno_width, modes, float(args.dropout)) for _ in range(n_layers)])
        self.out_proj = nn.Linear(fno_width, d_model) if fno_width != d_model else nn.Identity()
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, int(args.temporal_ff_dim)),
            nn.GELU(),
            nn.Dropout(float(args.dropout)),
            nn.Linear(int(args.temporal_ff_dim), self.n_dofs),
        )
        if bool(args.zero_init_head):
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)
        self._init_scaling(residual_mod, residual_scale, args)

    def forward(
        self,
        *,
        u_static: torch.Tensor,
        v_static: torch.Tensor,
        a_static: torch.Tensor,
        F: torch.Tensor,
        geometry_features: torch.Tensor,
        load_spectral_features: Optional[torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        enc = self.encoder.encode_temporal(
            u=u_static, v=v_static, a=a_static, F=F,
            geometry_features=geometry_features, load_spectral_features=load_spectral_features,
        )
        h = self.in_proj(enc["temporal_hidden"])
        for blk in self.blocks:
            h = blk(h)
        h = self.out_proj(h)
        residual_norm = self.head(h)
        return self._scale_residual(u_static, residual_norm)


# =========================================================================
# 2. Deep Operator Network (DeepONet, Lu et al. Nat. Mach. Intell. 2021)
# =========================================================================
class _CausalConvBlock(nn.Module):
    def __init__(self, width: int, kernel_size: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(width, width, kernel_size=kernel_size, dilation=dilation)
        self.norm = nn.LayerNorm(width)
        self.drop = nn.Dropout(dropout)

    def forward(self, x_btc: torch.Tensor) -> torch.Tensor:
        h = F.pad(x_btc.transpose(1, 2), (self.pad, 0))
        y = self.conv(h).transpose(1, 2)
        return self.norm(x_btc + self.drop(F.gelu(y)))


class ResidualDeepONet(_ResidualOutputMixin, nn.Module):
    """Branch-Trunk Deep Operator Network for full-span time-history blade correction.

    - Branch net maps temporal baseline/load/spectral history to latent operator coefficients b(t) in R^P.
    - Trunk net maps spanwise blade station coordinates & geometry descriptors to spatial basis Phi(s) in R^{6 x P}.
    - Output residual at node n, dof d, time t is inner product <b(t), Phi(n, d)> + bias(n, d).
    """

    def __init__(
        self,
        *,
        residual_mod,
        geometry_dim: int,
        residual_scale: torch.Tensor,
        args: argparse.Namespace,
        basis_dim: int = 64,
        trunk_hidden: int = 104,
    ) -> None:
        super().__init__()
        self.model_family = "deeponet"
        self.n_nodes = int(args.n_nodes)
        self.dof_per_node = int(args.dof_per_node)
        self.n_dofs = self.n_nodes * self.dof_per_node
        self.basis_dim = int(basis_dim)
        d_model = int(args.d_model)
        drop = float(args.dropout)

        # Branch network: shared spatiotemporal encoder + causal temporal mixing -> [B, T, P]
        self.encoder = _build_shared_spatial_encoder(residual_mod, geometry_dim, args)
        self.branch_temporal = nn.ModuleList([
            _CausalConvBlock(d_model, kernel_size=3, dilation=1, dropout=drop),
            _CausalConvBlock(d_model, kernel_size=3, dilation=4, dropout=drop),
            _CausalConvBlock(d_model, kernel_size=3, dilation=16, dropout=drop),
        ])
        self.branch_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, int(args.temporal_ff_dim)),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(int(args.temporal_ff_dim), self.basis_dim),
        )

        # Trunk network: station geometry + normalized span coordinate -> [N, 6, P]
        self.trunk_net = nn.Sequential(
            nn.Linear(geometry_dim + 1, trunk_hidden),
            nn.GELU(),
            nn.LayerNorm(trunk_hidden),
            nn.Linear(trunk_hidden, trunk_hidden),
            nn.GELU(),
            nn.LayerNorm(trunk_hidden),
            nn.Linear(trunk_hidden, self.dof_per_node * self.basis_dim),
        )
        self.out_bias = nn.Parameter(torch.zeros(self.n_dofs))
        # Zero-init branch_head output so initial residual is strictly zero (matches RT/RL)
        if bool(args.zero_init_head):
            nn.init.zeros_(self.branch_head[-1].weight)
            nn.init.zeros_(self.branch_head[-1].bias)
        self._init_scaling(residual_mod, residual_scale, args)

    def forward(
        self,
        *,
        u_static: torch.Tensor,
        v_static: torch.Tensor,
        a_static: torch.Tensor,
        F: torch.Tensor,
        geometry_features: torch.Tensor,
        load_spectral_features: Optional[torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        enc = self.encoder.encode_temporal(
            u=u_static, v=v_static, a=a_static, F=F,
            geometry_features=geometry_features, load_spectral_features=load_spectral_features,
        )
        h = enc["temporal_hidden"]
        for blk in self.branch_temporal:
            h = blk(h)
        branch = self.branch_head(h)  # [B, T, P]

        # Build trunk spatial coordinates [N, G+1]
        N = geometry_features.shape[0]
        s_coord = torch.linspace(1.0 / N, 1.0, N, device=geometry_features.device, dtype=geometry_features.dtype).unsqueeze(-1)
        trunk_in = torch.cat([geometry_features, s_coord], dim=-1)  # [N, G+1]
        trunk = self.trunk_net(trunk_in).view(self.n_dofs, self.basis_dim)  # [288, P]

        # Operator inner product: [B, T, P] x [288, P] -> [B, T, 288]
        residual_norm = torch.einsum("btp,dp->btd", branch, trunk) / (self.basis_dim ** 0.5) + self.out_bias
        return self._scale_residual(u_static, residual_norm)


# =========================================================================
# 3. PhyCNN / Multi-Scale Causal Dilated CNN (Zhang et al., MSSP 2020)
# =========================================================================
class DilatedResidualBlock1d(nn.Module):
    """Two-layer causal dilated 1D convolution block with residual skip (TCN / PhyCNN style)."""

    def __init__(self, channels: int, kernel_size: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=kernel_size, dilation=dilation)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=kernel_size, dilation=dilation)
        self.norm1 = nn.LayerNorm(channels)
        self.norm2 = nn.LayerNorm(channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x_btc: torch.Tensor) -> torch.Tensor:
        h = F.pad(x_btc.transpose(1, 2), (self.pad, 0))
        h = self.drop(F.gelu(self.norm1(self.conv1(h).transpose(1, 2))))
        h = F.pad(h.transpose(1, 2), (self.pad, 0))
        h = self.drop(F.gelu(self.norm2(self.conv2(h).transpose(1, 2))))
        return x_btc + h


class ResidualPhyCNN(_ResidualOutputMixin, nn.Module):
    """Multi-scale causal dilated CNN tailored for structural dynamic time-history prediction."""

    def __init__(
        self,
        *,
        residual_mod,
        geometry_dim: int,
        residual_scale: torch.Tensor,
        args: argparse.Namespace,
        dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 32),
        kernel_size: int = 3,
        cnn_width: int = 40,
    ) -> None:
        super().__init__()
        self.model_family = "phycnn"
        self.n_dofs = int(args.n_nodes) * int(args.dof_per_node)
        d_model = int(args.d_model)
        self.encoder = _build_shared_spatial_encoder(residual_mod, geometry_dim, args)
        self.in_proj = nn.Linear(d_model, cnn_width) if cnn_width != d_model else nn.Identity()
        self.blocks = nn.ModuleList([
            DilatedResidualBlock1d(cnn_width, kernel_size=kernel_size, dilation=d, dropout=float(args.dropout))
            for d in dilations
        ])
        self.out_proj = nn.Linear(cnn_width, d_model) if cnn_width != d_model else nn.Identity()
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, int(args.temporal_ff_dim)),
            nn.GELU(),
            nn.Dropout(float(args.dropout)),
            nn.Linear(int(args.temporal_ff_dim), self.n_dofs),
        )
        if bool(args.zero_init_head):
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)
        self._init_scaling(residual_mod, residual_scale, args)

    def forward(
        self,
        *,
        u_static: torch.Tensor,
        v_static: torch.Tensor,
        a_static: torch.Tensor,
        F: torch.Tensor,
        geometry_features: torch.Tensor,
        load_spectral_features: Optional[torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        enc = self.encoder.encode_temporal(
            u=u_static, v=v_static, a=a_static, F=F,
            geometry_features=geometry_features, load_spectral_features=load_spectral_features,
        )
        h = self.in_proj(enc["temporal_hidden"])
        for blk in self.blocks:
            h = blk(h)
        h = self.out_proj(h)
        residual_norm = self.head(h)
        return self._scale_residual(u_static, residual_norm)


def build_comparator_model(
    model_name: str,
    *,
    residual_mod,
    geometry_dim: int,
    residual_scale: torch.Tensor,
    args: argparse.Namespace,
) -> nn.Module:
    if model_name == "fno1d":
        return ResidualFNO1D(
            residual_mod=residual_mod,
            geometry_dim=geometry_dim,
            residual_scale=residual_scale,
            args=args,
        )
    if model_name == "deeponet":
        return ResidualDeepONet(
            residual_mod=residual_mod,
            geometry_dim=geometry_dim,
            residual_scale=residual_scale,
            args=args,
        )
    if model_name == "phycnn":
        return ResidualPhyCNN(
            residual_mod=residual_mod,
            geometry_dim=geometry_dim,
            residual_scale=residual_scale,
            args=args,
        )
    raise ValueError(f"Unknown Comparator Benchmark model: {model_name!r}")
