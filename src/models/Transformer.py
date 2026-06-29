# src/models/Transformer.py

import logging
import math
import time

import lightning as L
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.DataModuleTransformer import token_feature_dim_from_dataset_cfg
from src.data.RegressionTargets import fixed_top_mass_value, target_components_from_config
from src.losses.mmd import multi_kernel_mmd
from src.physics.ttbar_system_basis import ttbar_system_cms_zmf_to_physical, ttbar_system_logdelta_s2_to_physical

logger = logging.getLogger(__name__)

NFLOWS_IMPORT_ERROR = None
try:
    from nflows.distributions.normal import StandardNormal
    from nflows.flows.base import Flow
    from nflows.nn.nets import ResidualNet
    from nflows.transforms.base import CompositeTransform
    from nflows.transforms.coupling import PiecewiseRationalQuadraticCouplingTransform
    from nflows.transforms.permutations import ReversePermutation
except ImportError as exc:
    NFLOWS_IMPORT_ERROR = exc
    StandardNormal = None
    Flow = None
    ResidualNet = None
    CompositeTransform = None
    PiecewiseRationalQuadraticCouplingTransform = None
    ReversePermutation = None

LULinear = None
NFLOWS_LU_IMPORT_ERROR = None
if NFLOWS_IMPORT_ERROR is None:
    for _module_name in ("nflows.transforms.lu", "nflows.transforms.linear"):
        try:
            _module = __import__(_module_name, fromlist=["LULinear"])
            LULinear = getattr(_module, "LULinear")
            break
        except (ImportError, AttributeError) as exc:
            NFLOWS_LU_IMPORT_ERROR = exc

NFLOWS_MISSING_MESSAGE = "Conditional spline flow requires nflows. Install with: pip install nflows"
NFLOWS_LU_MISSING_MESSAGE = (
    "model.flow.linear_mixing='lu' requires nflows LULinear transform, but it could not be imported."
)


def training_to_physical_batch(
    values: torch.Tensor,
    parameterisation: str,
    eps: float = 1.0e-6,
    fixed_top_mass: float | None = None,
) -> torch.Tensor:
    """Convert training-basis targets with shape [..., D] to physical [..., 8]."""
    parameterisation = str(parameterisation).lower()
    if values.ndim < 2:
        raise ValueError(f"Expected values with shape [..., D], got {tuple(values.shape)}.")
    original_shape = values.shape[:-1]
    flat = values.reshape(-1, values.shape[-1])
    if parameterisation == "logpt_eta_sincos_logm":
        if flat.shape[1] != 10:
            raise ValueError(f"Expected last dimension 10 for logpt_eta_sincos_logm, got {tuple(values.shape)}.")
        top_phi = torch.atan2(flat[:, 2], flat[:, 3])
        antitop_phi = torch.atan2(flat[:, 7], flat[:, 8])
        physical = torch.stack(
            [
                torch.exp(flat[:, 0]),
                flat[:, 1],
                top_phi,
                torch.exp(flat[:, 4]),
                torch.exp(flat[:, 5]),
                flat[:, 6],
                antitop_phi,
                torch.exp(flat[:, 9]),
            ],
            dim=1,
        )
        return physical.reshape(*original_shape, 8)
    if parameterisation == "cartesian_logm":
        if flat.shape[1] not in {6, 8}:
            raise ValueError(f"Expected last dimension 8 or fixed-mass dimension 6 for cartesian_logm, got {tuple(values.shape)}.")
        top_pt = torch.sqrt(torch.clamp(flat[:, 0] ** 2 + flat[:, 1] ** 2, min=0.0))
        if flat.shape[1] == 8:
            antitop_offset = 4
            top_m = torch.exp(flat[:, 3])
            antitop_m = torch.exp(flat[:, 7])
        else:
            antitop_offset = 3
            mass = float(fixed_top_mass or 172.5)
            top_m = torch.full_like(top_pt, mass)
            antitop_m = torch.full_like(top_pt, mass)
        antitop_pt = torch.sqrt(torch.clamp(flat[:, antitop_offset] ** 2 + flat[:, antitop_offset + 1] ** 2, min=0.0))
        physical = torch.stack(
            [
                top_pt,
                torch.asinh(flat[:, 2] / torch.clamp(top_pt, min=eps)),
                torch.atan2(flat[:, 1], flat[:, 0]),
                top_m,
                antitop_pt,
                torch.asinh(flat[:, antitop_offset + 2] / torch.clamp(antitop_pt, min=eps)),
                torch.atan2(flat[:, antitop_offset + 1], flat[:, antitop_offset]),
                antitop_m,
            ],
            dim=1,
        )
        return physical.reshape(*original_shape, 8)
    if parameterisation == "ttbar_system":
        raise ValueError("ttbar_system target training is experimental; use tools/validate_top_target_transforms.py before enabling training.")
    if parameterisation == "ttbar_system_logdelta_s2":
        physical = ttbar_system_logdelta_s2_to_physical(flat, eps=eps)
        return physical.reshape(*original_shape, 8)
    if parameterisation == "ttbar_system_cms_zmf":
        physical = ttbar_system_cms_zmf_to_physical(flat, eps=eps)
        return physical.reshape(*original_shape, 8)
    raise ValueError(f"Unsupported target.training_parameterisation={parameterisation!r}.")


def mttbar_from_physical(physical: torch.Tensor) -> torch.Tensor:
    """Compute m(ttbar) from physical top/antitop pt/eta/phi/m with shape [..., 8]."""
    if physical.ndim < 2 or physical.shape[-1] != 8:
        raise ValueError(f"Expected physical values with shape [..., 8], got {tuple(physical.shape)}.")
    top_pt, top_eta, top_phi, top_m = physical[..., 0], physical[..., 1], physical[..., 2], physical[..., 3]
    at_pt, at_eta, at_phi, at_m = physical[..., 4], physical[..., 5], physical[..., 6], physical[..., 7]

    top_px = top_pt * torch.cos(top_phi)
    top_py = top_pt * torch.sin(top_phi)
    top_pz = top_pt * torch.sinh(top_eta)
    top_e = torch.sqrt(torch.clamp(top_px**2 + top_py**2 + top_pz**2 + top_m**2, min=0.0))

    at_px = at_pt * torch.cos(at_phi)
    at_py = at_pt * torch.sin(at_phi)
    at_pz = at_pt * torch.sinh(at_eta)
    at_e = torch.sqrt(torch.clamp(at_px**2 + at_py**2 + at_pz**2 + at_m**2, min=0.0))

    e = top_e + at_e
    px = top_px + at_px
    py = top_py + at_py
    pz = top_pz + at_pz
    return torch.sqrt(torch.clamp(e**2 - px**2 - py**2 - pz**2, min=0.0))


def mttbar_from_training(
    values: torch.Tensor,
    parameterisation: str,
    eps: float = 1.0e-6,
    fixed_top_mass: float | None = None,
) -> torch.Tensor:
    return mttbar_from_physical(training_to_physical_batch(values, parameterisation, eps=eps, fixed_top_mass=fixed_top_mass))


# Backwards-compatible local aliases used by older code in this file.
_training_to_physical = training_to_physical_batch
_mttbar = mttbar_from_physical


class TransformerTopRegressor(nn.Module):
    def __init__(
        self,
        n_features: int,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 3,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        regression_pooling: str = "top_queries",
        use_type_embedding: bool = True,
        regressor_hidden_dim: int = 128,
        shared_top_head: bool = True,
        n_object_types: int = 4,
        output_dim: int = 10,
    ):
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by nhead ({nhead}).")
        if regression_pooling not in {"top_queries", "mean", "cls"}:
            raise ValueError("model.regression_pooling must be one of: top_queries, mean, cls.")

        self.regression_pooling = regression_pooling
        self.shared_top_head = bool(shared_top_head)
        self.output_dim = int(output_dim)
        if self.output_dim <= 0:
            raise ValueError(f"model.output_dim must be positive, got {self.output_dim}.")
        self.d_model = int(d_model)
        self.context_dim = 2 * d_model if regression_pooling == "top_queries" else d_model
        self.input_projection = nn.Linear(n_features, d_model)
        self.type_embedding = nn.Embedding(n_object_types, d_model) if use_type_embedding else None
        self.query_tokens = nn.Parameter(torch.zeros(1, 2, d_model)) if regression_pooling == "top_queries" else None
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model)) if regression_pooling == "cls" else None

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_norm = nn.LayerNorm(d_model)

        def make_head(output_dim):
            return nn.Sequential(
                nn.Linear(d_model, regressor_hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(regressor_hidden_dim, regressor_hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(regressor_hidden_dim, output_dim),
            )

        if regression_pooling == "top_queries":
            if self.output_dim % 2 != 0:
                raise ValueError(
                    f"top_queries pooling requires an even target dimension, got output_dim={self.output_dim}."
                )
            per_particle_dim = self.output_dim // 2
            self.top_head = make_head(per_particle_dim)
            self.antitop_head = self.top_head if self.shared_top_head else make_head(per_particle_dim)
        else:
            self.event_head = make_head(self.output_dim)

        if self.query_tokens is not None:
            nn.init.normal_(self.query_tokens, mean=0.0, std=0.02)
        if self.cls_token is not None:
            nn.init.normal_(self.cls_token, mean=0.0, std=0.02)

    def encode(self, tokens, type_ids, padding_mask) -> torch.Tensor:
        """Return encoded sequence after transformer and output_norm."""
        x = self.input_projection(tokens)
        if self.type_embedding is not None:
            x = x + self.type_embedding(type_ids)

        encoder_padding_mask = padding_mask
        if self.regression_pooling == "top_queries":
            batch_size = x.size(0)
            queries = self.query_tokens.expand(batch_size, -1, -1)
            x = torch.cat([queries, x], dim=1)
            query_mask = torch.zeros(batch_size, 2, dtype=torch.bool, device=padding_mask.device)
            encoder_padding_mask = torch.cat([query_mask, padding_mask], dim=1)
        elif self.regression_pooling == "cls":
            batch_size = x.size(0)
            cls_token = self.cls_token.expand(batch_size, -1, -1)
            x = torch.cat([cls_token, x], dim=1)
            cls_mask = torch.zeros(batch_size, 1, dtype=torch.bool, device=padding_mask.device)
            encoder_padding_mask = torch.cat([cls_mask, padding_mask], dim=1)

        return self.output_norm(self.encoder(x, src_key_padding_mask=encoder_padding_mask))

    def context(self, tokens, type_ids, padding_mask) -> torch.Tensor:
        """Return event context for deterministic/flow heads."""
        encoded = self.encode(tokens, type_ids, padding_mask)
        batch_size = encoded.size(0)
        if self.regression_pooling == "top_queries":
            return encoded[:, :2].reshape(batch_size, 2 * self.d_model)
        if self.regression_pooling == "cls":
            return encoded[:, 0]
        return self._masked_mean(encoded, padding_mask)

    def forward(self, tokens, type_ids, padding_mask):
        encoded = self.encode(tokens, type_ids, padding_mask)
        if self.regression_pooling == "top_queries":
            top = self.top_head(encoded[:, 0])
            antitop = self.antitop_head(encoded[:, 1])
            return torch.cat([top, antitop], dim=1)
        if self.regression_pooling == "cls":
            return self.event_head(encoded[:, 0])
        return self.event_head(self._masked_mean(encoded, padding_mask))

    @staticmethod
    def _masked_mean(encoded, padding_mask):
        valid = (~padding_mask).unsqueeze(-1).to(encoded.dtype)
        summed = (encoded * valid).sum(dim=1)
        counts = valid.sum(dim=1).clamp(min=1.0)
        return summed / counts


class ConditionalSplineFlow(nn.Module):
    def __init__(self, target_dim: int, context_dim: int, flow_cfg):
        super().__init__()
        if NFLOWS_IMPORT_ERROR is not None:
            raise ImportError(NFLOWS_MISSING_MESSAGE) from NFLOWS_IMPORT_ERROR

        flow_type = str(flow_cfg.get("type", "conditional_spline")).lower()
        if flow_type != "conditional_spline":
            raise ValueError(f"Unsupported flow type: {flow_type}")
        base_distribution = str(flow_cfg.get("base_distribution", "standard_normal")).lower()
        if base_distribution != "standard_normal":
            raise ValueError(f"Unsupported flow base_distribution: {base_distribution}")

        self.target_dim = int(target_dim)
        self.context_dim = int(context_dim)
        self.num_layers = int(flow_cfg.get("num_layers", 8))
        self.hidden_dim = int(flow_cfg.get("hidden_dim", 256))
        self.num_bins = int(flow_cfg.get("num_bins", 8))
        self.tail_bound = float(flow_cfg.get("tail_bound", 5.0))
        self.dropout = float(flow_cfg.get("dropout", 0.05))
        self.use_batch_norm = bool(flow_cfg.get("use_batch_norm", False))
        self.linear_mixing = str(flow_cfg.get("linear_mixing", "reverse")).strip().lower()
        if self.linear_mixing not in {"reverse", "lu", "both", "none"}:
            raise ValueError("model.flow.linear_mixing must be one of: reverse, lu, both, none.")

        # Safer inverse-spline sampling settings.
        # sample_chunk_size limits the size of each inverse transform call.
        # latent_clip trims extreme Gaussian latent tails that can trigger spline
        # inverse numerical failures.
        self.sample_chunk_size = int(flow_cfg.get("sample_chunk_size", 8192))
        latent_clip = flow_cfg.get("latent_clip", 5.0)
        self.latent_clip = None if latent_clip is None else float(latent_clip)

        if self.target_dim <= 0:
            raise ValueError(f"ConditionalSplineFlow expects positive target_dim, got {self.target_dim}.")
        if self.num_layers <= 0:
            raise ValueError("model.flow.num_layers must be positive.")
        if self.linear_mixing in {"lu", "both"} and LULinear is None:
            raise ImportError(NFLOWS_LU_MISSING_MESSAGE) from NFLOWS_LU_IMPORT_ERROR

        transforms = []
        base_mask = (torch.arange(self.target_dim) % 2 == 0)
        for layer_idx in range(self.num_layers):
            mask = base_mask if layer_idx % 2 == 0 else ~base_mask
            if self.linear_mixing in {"reverse", "both"}:
                transforms.append(ReversePermutation(features=self.target_dim))
            if self.linear_mixing in {"lu", "both"}:
                # For "both", apply permutation first, then a learned LU linear map before the coupling.
                transforms.append(LULinear(features=self.target_dim))
            transforms.append(
                PiecewiseRationalQuadraticCouplingTransform(
                    mask=mask,
                    transform_net_create_fn=self._make_transform_net,
                    num_bins=self.num_bins,
                    tails="linear",
                    tail_bound=self.tail_bound,
                    apply_unconditional_transform=False,
                )
            )

        transform = CompositeTransform(transforms)
        distribution = StandardNormal([self.target_dim])
        self.flow = Flow(transform, distribution)

    def _make_transform_net(self, in_features: int, out_features: int) -> nn.Module:
        return ResidualNet(
            in_features=in_features,
            out_features=out_features,
            hidden_features=self.hidden_dim,
            context_features=self.context_dim,
            num_blocks=2,
            activation=F.relu,
            dropout_probability=self.dropout,
            use_batch_norm=self.use_batch_norm,
        )

    def log_prob(self, targets: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """Return log p(targets | context), shape (batch,)."""
        log_prob = self.flow.log_prob(inputs=targets, context=context)
        if log_prob.ndim != 1 or log_prob.shape[0] != targets.shape[0]:
            raise ValueError(
                f"Expected flow log_prob shape ({targets.shape[0]},), got {tuple(log_prob.shape)}."
            )
        return log_prob

    def sample(
        self,
        num_samples: int,
        context: torch.Tensor,
        *,
        sample_chunk_size: int | None = None,
        latent_clip: float | None = None,
    ) -> torch.Tensor:
        """
        Return samples with shape (batch, num_samples, target_dim).

        This avoids nflows.Flow.sample(...) because large inverse-spline calls can
        occasionally hit numerical failures in the rational-quadratic inverse.
        Instead, generate latent z explicitly, optionally clip extreme Gaussian
        tails, repeat the context, and apply the inverse transform in chunks.
        """
        num_samples = int(num_samples)
        if num_samples <= 0:
            raise ValueError(f"num_samples must be positive, got {num_samples}.")

        if context.ndim != 2 or context.shape[1] != self.context_dim:
            raise ValueError(
                f"Expected context shape (batch, {self.context_dim}), got {tuple(context.shape)}."
            )

        if context.dtype in (torch.float16, torch.bfloat16):
            logger.warning(
                "Flow sampling received low-precision context dtype=%s. "
                "Spline inverse sampling is more stable in float32.",
                context.dtype,
            )

        batch_size = int(context.shape[0])
        total = batch_size * num_samples

        if sample_chunk_size is None:
            sample_chunk_size = self.sample_chunk_size
        sample_chunk_size = max(1, int(sample_chunk_size))

        if latent_clip is None:
            latent_clip = self.latent_clip

        z = torch.randn(
            total,
            self.target_dim,
            dtype=context.dtype,
            device=context.device,
        )

        if latent_clip is not None and float(latent_clip) > 0.0:
            z = z.clamp(min=-float(latent_clip), max=float(latent_clip))

        repeated_context = context.repeat_interleave(num_samples, dim=0)

        outputs = []
        try:
            for start in range(0, total, sample_chunk_size):
                stop = min(start + sample_chunk_size, total)
                chunk, _ = self.flow._transform.inverse(
                    z[start:stop],
                    context=repeated_context[start:stop],
                )
                outputs.append(chunk)
        except Exception as exc:
            raise RuntimeError(
                "Flow inverse sampling failed. "
                f"batch_size={batch_size}, num_samples={num_samples}, total={total}, "
                f"sample_chunk_size={sample_chunk_size}, latent_clip={latent_clip}. "
                "This usually indicates numerical instability in the spline inverse. "
                "Try smaller predict.flow_sample_count, larger model.flow.tail_bound, "
                "or smaller model.flow.latent_clip."
            ) from exc

        out = torch.cat(outputs, dim=0).reshape(batch_size, num_samples, self.target_dim)

        if not torch.isfinite(out).all():
            finite_fraction = float(torch.isfinite(out).float().mean().detach().cpu())
            raise RuntimeError(
                "Flow sampling produced non-finite values. "
                f"finite_fraction={finite_fraction:.6f}, batch_size={batch_size}, "
                f"num_samples={num_samples}, sample_chunk_size={sample_chunk_size}, "
                f"latent_clip={latent_clip}."
            )

        return out

    def z0(self, context: torch.Tensor) -> torch.Tensor:
        """Map zero latent coordinates through the inverse flow to target space."""
        if context.ndim != 2 or context.shape[1] != self.context_dim:
            raise ValueError(
                f"Expected context shape (batch, {self.context_dim}), got {tuple(context.shape)}."
            )

        latent = torch.zeros(
            context.shape[0],
            self.target_dim,
            dtype=context.dtype,
            device=context.device,
        )

        try:
            values, _ = self.flow._transform.inverse(latent, context=context)
        except Exception as exc:
            raise RuntimeError("Flow z0 inverse transform failed.") from exc

        if values.shape != latent.shape:
            raise RuntimeError(
                f"Unexpected z0 inverse-flow shape {tuple(values.shape)}; expected {tuple(latent.shape)}."
            )
        if not torch.isfinite(values).all():
            raise RuntimeError("Flow z0 inverse transform produced non-finite values.")
        return values


class TransformerModel(L.LightningModule):
    def __init__(self, config, datamodule=None):
        super().__init__()
        self.save_hyperparameters(config)
        self.output_mode = str(config.model.get("output_mode", "deterministic")).lower()
        if self.output_mode not in {"deterministic", "flow"}:
            raise ValueError(f"Unsupported model.output_mode={self.output_mode!r}; use deterministic or flow.")
        self.target_parameterisation = str(config.dataset.target.get("training_parameterisation", "logpt_eta_sincos_logm")).lower()
        self.fixed_top_mass = fixed_top_mass_value(config.dataset.get("target", {}))
        self.target_components = target_components_from_config(config.dataset.get("target", {}))
        dataset_target_dim = int(config.dataset.target.get("output_dim", len(self.target_components)))
        model_target_dim = int(config.model.get("output_dim", dataset_target_dim))
        if dataset_target_dim != len(self.target_components):
            raise ValueError(
                f"dataset.target.output_dim={dataset_target_dim} does not match "
                f"{self.target_parameterisation} dimension {len(self.target_components)}."
            )
        if model_target_dim != dataset_target_dim:
            raise ValueError(
                f"model.output_dim={model_target_dim} must match dataset.target.output_dim={dataset_target_dim}."
            )
        self.target_dim = dataset_target_dim

        self.model = TransformerTopRegressor(
            n_features=token_feature_dim_from_dataset_cfg(config.dataset),
            d_model=int(config.model.d_model),
            nhead=int(config.model.nhead),
            num_layers=int(config.model.num_layers),
            dim_feedforward=int(config.model.dim_feedforward),
            dropout=float(config.model.dropout),
            regression_pooling=str(config.model.get("regression_pooling", "top_queries")),
            use_type_embedding=bool(config.model.get("use_type_embedding", True)),
            regressor_hidden_dim=int(config.model.get("regressor_hidden_dim", 128)),
            shared_top_head=bool(config.model.get("shared_top_head", True)),
            output_dim=self.target_dim,
        )
        deterministic_loss = str(config.train.get("loss", "huber")).lower()
        if deterministic_loss in {"mse", "l2"}:
            self.criterion = nn.MSELoss()
        elif deterministic_loss in {"smooth_l1", "huber"}:
            self.criterion = nn.HuberLoss(delta=float(config.train.get("huber_delta", 1.0)))
        else:
            raise ValueError("train.loss for deterministic mode must be one of: huber, smooth_l1, mse.")
        self.flow = None
        self.flow_context_projection = None
        self.aux_mttbar_head = None
        self.training_sample_loss_cfg = config.model.get("flow", {}).get("training_sample_loss", {})
        self.tail_conditioning_cfg = config.model.get("flow", {}).get("tail_conditioning", {})
        self.tail_conditioning_enabled = bool(self.tail_conditioning_cfg.get("enabled", False))
        self.tail_conditioning_feed_into_flow = bool(self.tail_conditioning_cfg.get("feed_into_flow", True))
        self.tail_mttbar_bin_head = None
        self.tail_log_mttbar_head = None
        self.tail_bin_embedding = None
        self.tail_regression_embedding = None
        self.tail_conditioning_context_extra_dim = 0
        self.aux_mttbar_cfg = config.model.get("auxiliary", {}).get("mttbar", {})
        self.observable_losses_cfg = config.train.get("observable_losses", {})
        self.aux_mttbar_enabled = bool(self.aux_mttbar_cfg.get("enabled", False))
        self.aux_mttbar_loss_weight = float(self.aux_mttbar_cfg.get("loss_weight", 0.0))
        self.aux_mttbar_use_projected_context = bool(self.aux_mttbar_cfg.get("use_projected_context", False))
        raw_context_dim = self.model.context_dim
        if self.tail_conditioning_enabled:
            tail_edges = self._parse_edges(self.tail_conditioning_cfg.get("bin_edges", [250.0, 600.0, 1000.0, 1500.0, float("inf")]))
            if len(tail_edges) < 2:
                raise ValueError("model.flow.tail_conditioning.bin_edges must contain at least two edges.")
            self.register_buffer("tail_conditioning_bin_edges", torch.tensor(tail_edges, dtype=torch.float32))
            n_tail_bins = len(tail_edges) - 1
            hidden_dim = int(self.tail_conditioning_cfg.get("hidden_dim", 128))
            tail_dropout = float(self.tail_conditioning_cfg.get("dropout", 0.05))
            if bool(self.tail_conditioning_cfg.get("use_bin_logits", True)):
                self.tail_mttbar_bin_head = nn.Sequential(
                    nn.Linear(raw_context_dim, hidden_dim),
                    nn.GELU(),
                    nn.Dropout(tail_dropout),
                    nn.Linear(hidden_dim, n_tail_bins),
                )
                if self.tail_conditioning_feed_into_flow:
                    bin_embedding_dim = int(self.tail_conditioning_cfg.get("bin_embedding_dim", 8))
                    if bin_embedding_dim > 0:
                        self.tail_bin_embedding = nn.Linear(n_tail_bins, bin_embedding_dim)
                        self.tail_conditioning_context_extra_dim += bin_embedding_dim
            if bool(self.tail_conditioning_cfg.get("use_log_mttbar_regression", True)):
                self.tail_log_mttbar_head = nn.Sequential(
                    nn.Linear(raw_context_dim, hidden_dim),
                    nn.GELU(),
                    nn.Dropout(tail_dropout),
                    nn.Linear(hidden_dim, 1),
                )
                if self.tail_conditioning_feed_into_flow:
                    regression_embedding_dim = int(self.tail_conditioning_cfg.get("regression_embedding_dim", 8))
                    if regression_embedding_dim > 0:
                        self.tail_regression_embedding = nn.Linear(1, regression_embedding_dim)
                        self.tail_conditioning_context_extra_dim += regression_embedding_dim
        if self.output_mode == "flow":
            flow_context_mode = str(config.model.flow.get("context_mode", config.model.get("regression_pooling", "top_queries"))).lower()
            regression_pooling = str(config.model.get("regression_pooling", "top_queries")).lower()
            if flow_context_mode != regression_pooling:
                raise ValueError(
                    "model.flow.context_mode must match model.regression_pooling because the transformer context is "
                    f"constructed by TransformerTopRegressor.context(); got {flow_context_mode!r} and {regression_pooling!r}."
                )
            if bool(config.model.flow.get("context_projection", False)):
                projected_dim = int(config.model.flow.get("context_dim", raw_context_dim))
                hidden_dim = int(config.model.flow.get("context_hidden_dim", max(raw_context_dim, projected_dim)))
                context_dropout = float(config.model.flow.get("context_dropout", 0.0))
                self.flow_context_projection = nn.Sequential(
                    nn.Linear(raw_context_dim, hidden_dim),
                    nn.GELU(),
                    nn.Dropout(context_dropout),
                    nn.Linear(hidden_dim, projected_dim),
                    nn.GELU(),
                    nn.Dropout(context_dropout),
                )
                flow_context_dim = projected_dim
            else:
                flow_context_dim = raw_context_dim
            flow_context_dim += self.tail_conditioning_context_extra_dim
            self.flow = ConditionalSplineFlow(
                target_dim=self.target_dim,
                context_dim=flow_context_dim,
                flow_cfg=config.model.flow,
            )
            aux_context_dim = flow_context_dim if self.aux_mttbar_use_projected_context else raw_context_dim
        else:
            aux_context_dim = self.model.context_dim
        if self.aux_mttbar_enabled:
            hidden_dim = int(self.aux_mttbar_cfg.get("hidden_dim", 128))
            aux_dropout = float(self.aux_mttbar_cfg.get("dropout", 0.05))
            self.aux_mttbar_head = nn.Sequential(
                nn.Linear(aux_context_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(aux_dropout),
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(aux_dropout),
                nn.Linear(hidden_dim, 1),
            )
        self.config = config.train
        self.full_config = config
        self.log_every_n_steps = int(
            config.get("logging", {}).get("train", {}).get(
                "step_time_log_interval",
                config.get("trainer", {}).get("log_every_n_steps", 20),
            )
        )
        self._logged_first_train_batch = False
        self._train_step_times = []
        self._validation_preds = []
        self._validation_targets = []
        self.register_buffer("target_mean", torch.zeros(self.target_dim, dtype=torch.float32))
        self.register_buffer("target_std", torch.ones(self.target_dim, dtype=torch.float32))

        logger.info(
            "Transformer top regressor: input_dim=%d output_dim=%d pooling=%s shared_top_head=%s output_mode=%s context_dim=%d target_parameterisation=%s fixed_top_mass=%s.",
            token_feature_dim_from_dataset_cfg(config.dataset),
            self.target_dim,
            str(config.model.get("regression_pooling", "top_queries")),
            bool(config.model.get("shared_top_head", True)),
            self.output_mode,
            self.model.context_dim,
            self.target_parameterisation,
            self.fixed_top_mass,
        )
        if self.output_mode == "flow":
            logger.info(
                "Conditional spline flow: target_dim=%d context_dim=%d num_layers=%d hidden_dim=%d "
                "num_bins=%d tail_bound=%s linear_mixing=%s context_projection=%s sample_chunk_size=%d latent_clip=%s.",
                self.target_dim,
                self.flow.context_dim,
                self.flow.num_layers,
                self.flow.hidden_dim,
                self.flow.num_bins,
                self.flow.tail_bound,
                self.flow.linear_mixing,
                self.flow_context_projection is not None,
                self.flow.sample_chunk_size,
                self.flow.latent_clip,
            )
        if self.tail_conditioning_enabled:
            logger.info(
                "Tail conditioning enabled: bins=%s use_bin_logits=%s use_log_mttbar_regression=%s "
                "feed_into_flow=%s context_extra_dim=%d class_weight=%s regression_weight=%s.",
                self._parse_edges(self.tail_conditioning_cfg.get("bin_edges", [])),
                self.tail_mttbar_bin_head is not None,
                self.tail_log_mttbar_head is not None,
                self.tail_conditioning_feed_into_flow,
                self.tail_conditioning_context_extra_dim,
                float(self.tail_conditioning_cfg.get("loss_weight_class", 0.0)),
                float(self.tail_conditioning_cfg.get("loss_weight_regression", 0.0)),
            )
        if bool(self.training_sample_loss_cfg.get("enabled", False)):
            logger.info(
                "Training sample mttbar loss enabled: num_samples=%s weight=%s estimator=%s loss=%s beta=%s "
                "tail_alpha=%s tail_max=%s detach_samples=%s.",
                int(self.training_sample_loss_cfg.get("num_samples", 4)),
                float(self.training_sample_loss_cfg.get("loss_weight", 0.01)),
                str(self.training_sample_loss_cfg.get("estimator", "sample_mean")),
                str(self.training_sample_loss_cfg.get("loss", "smooth_l1")),
                float(self.training_sample_loss_cfg.get("beta", 50.0)),
                float(self.training_sample_loss_cfg.get("tail_weight_alpha", 0.75)),
                float(self.training_sample_loss_cfg.get("tail_weight_max", 5.0)),
                bool(self.training_sample_loss_cfg.get("detach_samples", False)),
            )
        enabled_observable_losses = [
            name
            for name in ("q50_log_mttbar", "mttbar_response", "crps_log_mttbar", "mmd_top_system")
            if bool(self.observable_losses_cfg.get(name, {}).get("enabled", False))
        ]
        if enabled_observable_losses:
            logger.info("Observable mttbar losses enabled: %s.", ", ".join(enabled_observable_losses))
        if self.aux_mttbar_enabled:
            logger.info(
                "Auxiliary mttbar head enabled: target=%s loss=%s loss_weight=%s hidden_dim=%s "
                "detach_context=%s use_projected_context=%s.",
                str(self.aux_mttbar_cfg.get("target", "log_mttbar")),
                str(self.aux_mttbar_cfg.get("loss", "huber")),
                self.aux_mttbar_loss_weight,
                int(self.aux_mttbar_cfg.get("hidden_dim", 128)),
                bool(self.aux_mttbar_cfg.get("detach_context", False)),
                self.aux_mttbar_use_projected_context,
            )

    def forward(self, tokens, type_ids, padding_mask):
        if self.output_mode == "flow":
            raise RuntimeError("Direct forward is not used for flow mode. Call predict_flow(batch, ...) explicitly.")
        return self.model(tokens, type_ids, padding_mask)

    @staticmethod
    def _parse_edges(values) -> list[float]:
        edges = []
        for value in values:
            text = str(value).strip().lower()
            if text in {".inf", "inf", "+inf", "infinity", "+infinity"}:
                edges.append(float("inf"))
            elif text in {"-.inf", "-inf", "-infinity"}:
                edges.append(float("-inf"))
            else:
                edges.append(float(value))
        return edges

    def _copy_target_stats_from_batch(self, batch) -> None:
        if "target_mean" in batch and "target_std" in batch:
            self.target_mean.copy_(batch["target_mean"][0].detach().to(self.target_mean.device).float())
            self.target_std.copy_(batch["target_std"][0].detach().to(self.target_std.device).float())

    def _raw_context(self, batch) -> torch.Tensor:
        return self.model.context(batch["tokens"], batch["type_ids"], batch["padding_mask"])

    def _project_flow_context(self, raw_context: torch.Tensor) -> torch.Tensor:
        if self.flow_context_projection is not None:
            return self.flow_context_projection(raw_context)
        return raw_context

    def _tail_conditioning_outputs(self, raw_context: torch.Tensor) -> dict[str, torch.Tensor]:
        outputs: dict[str, torch.Tensor] = {}
        if not self.tail_conditioning_enabled:
            return outputs
        features = []
        if self.tail_mttbar_bin_head is not None:
            logits = self.tail_mttbar_bin_head(raw_context)
            outputs["bin_logits"] = logits
            if self.tail_conditioning_feed_into_flow and self.tail_bin_embedding is not None:
                features.append(self.tail_bin_embedding(torch.softmax(logits, dim=-1)))
        if self.tail_log_mttbar_head is not None:
            log_pred = self.tail_log_mttbar_head(raw_context)
            outputs["log_mttbar"] = log_pred
            if self.tail_conditioning_feed_into_flow and self.tail_regression_embedding is not None:
                features.append(self.tail_regression_embedding(log_pred))
        if features:
            outputs["context_features"] = torch.cat(features, dim=-1)
        return outputs

    def _flow_context_from_raw(self, raw_context: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        base_context = self._project_flow_context(raw_context)
        tail_outputs = self._tail_conditioning_outputs(raw_context)
        extra = tail_outputs.get("context_features", None)
        if extra is not None:
            base_context = torch.cat([base_context, extra.to(base_context.dtype)], dim=-1)
        return base_context, tail_outputs

    def _flow_context(self, batch) -> torch.Tensor:
        raw_context = self.model.context(batch["tokens"], batch["type_ids"], batch["padding_mask"])
        context, _ = self._flow_context_from_raw(raw_context)
        return context

    def _unscale_target_tensor(self, values: torch.Tensor) -> torch.Tensor:
        mean = self.target_mean.to(values.device, values.dtype)
        std = self.target_std.to(values.device, values.dtype)
        return values * std + mean

    def _mttbar_from_training(self, values: torch.Tensor) -> torch.Tensor:
        physical = training_to_physical_batch(
            values,
            self.target_parameterisation,
            eps=float(self.full_config.dataset.target.get("eps", 1.0e-6)),
            fixed_top_mass=self.fixed_top_mass,
        )
        return mttbar_from_physical(physical)

    def _physical_top_system_features(self, physical: torch.Tensor) -> dict[str, torch.Tensor]:
        if physical.ndim != 2 or physical.shape[1] != 8:
            raise ValueError(f"Expected physical top/antitop tensor with shape (N, 8), got {tuple(physical.shape)}.")
        eps = float(self.full_config.dataset.target.get("eps", 1.0e-6))
        top_pt, top_eta, top_phi, top_m = physical[:, 0], physical[:, 1], physical[:, 2], physical[:, 3]
        at_pt, at_eta, at_phi, at_m = physical[:, 4], physical[:, 5], physical[:, 6], physical[:, 7]
        top_px = top_pt * torch.cos(top_phi)
        top_py = top_pt * torch.sin(top_phi)
        top_pz = top_pt * torch.sinh(top_eta)
        top_e = torch.sqrt(torch.clamp(top_px**2 + top_py**2 + top_pz**2 + top_m**2, min=0.0))
        at_px = at_pt * torch.cos(at_phi)
        at_py = at_pt * torch.sin(at_phi)
        at_pz = at_pt * torch.sinh(at_eta)
        at_e = torch.sqrt(torch.clamp(at_px**2 + at_py**2 + at_pz**2 + at_m**2, min=0.0))
        top = torch.stack([top_e, top_px, top_py, top_pz], dim=1)
        antitop = torch.stack([at_e, at_px, at_py, at_pz], dim=1)
        ttbar = top + antitop
        beta = ttbar[:, 1:4] / torch.clamp(ttbar[:, 0], min=eps).unsqueeze(1)
        top_star = self._boost_p4(top, -beta, eps=eps)
        antitop_star = self._boost_p4(antitop, -beta, eps=eps)
        mttbar = torch.sqrt(torch.clamp(ttbar[:, 0] ** 2 - ttbar[:, 1] ** 2 - ttbar[:, 2] ** 2 - ttbar[:, 3] ** 2, min=eps * eps))
        return {
            "px_ttbar": ttbar[:, 1],
            "py_ttbar": ttbar[:, 2],
            "pz_ttbar": ttbar[:, 3],
            "pt_ttbar": torch.sqrt(torch.clamp(ttbar[:, 1] ** 2 + ttbar[:, 2] ** 2, min=0.0)),
            "E_ttbar": ttbar[:, 0],
            "log_mttbar": torch.log(torch.clamp(mttbar, min=eps)),
            "px_topstar": top_star[:, 1],
            "py_topstar": top_star[:, 2],
            "pz_topstar": top_star[:, 3],
            "pt_topstar": torch.sqrt(torch.clamp(top_star[:, 1] ** 2 + top_star[:, 2] ** 2, min=0.0)),
            "E_topstar": top_star[:, 0],
            "E_antitopstar": antitop_star[:, 0],
        }

    @staticmethod
    def _boost_p4(p4: torch.Tensor, beta: torch.Tensor, eps: float = 1.0e-9) -> torch.Tensor:
        e = p4[:, 0]
        p = p4[:, 1:4]
        beta2 = torch.clamp((beta * beta).sum(dim=1), min=0.0, max=1.0 - eps)
        gamma = 1.0 / torch.sqrt(torch.clamp(1.0 - beta2, min=eps))
        bp = (beta * p).sum(dim=1)
        factor = torch.where(beta2 > eps, (gamma - 1.0) * bp / torch.clamp(beta2, min=eps) + gamma * e, torch.zeros_like(e))
        boosted_p = p + factor.unsqueeze(1) * beta
        boosted_e = gamma * (e + bp)
        return torch.stack([boosted_e, boosted_p[:, 0], boosted_p[:, 1], boosted_p[:, 2]], dim=1)

    def _training_tensor_to_physical_flat(self, values: torch.Tensor) -> torch.Tensor:
        physical = training_to_physical_batch(
            values,
            self.target_parameterisation,
            eps=float(self.full_config.dataset.target.get("eps", 1.0e-6)),
            fixed_top_mass=self.fixed_top_mass,
        )
        return physical.reshape(-1, 8)

    def _mmd_group_loss(
        self,
        pred_training: torch.Tensor,
        truth_training: torch.Tensor,
        mmd_cfg,
        stage: str,
    ) -> torch.Tensor:
        groups = list(mmd_cfg.get("groups", []) or [])
        if not groups:
            return multi_kernel_mmd(
                pred_training.reshape(-1, self.target_dim),
                truth_training.reshape(-1, self.target_dim),
                bandwidths=[float(x) for x in mmd_cfg.get("bandwidths", [0.5, 1.0, 2.0, 4.0])],
                max_samples=int(mmd_cfg.get("max_samples", 256)),
                kernel=str(mmd_cfg.get("kernel", "rbf_multiscale")),
            )
        pred_features = self._physical_top_system_features(self._training_tensor_to_physical_flat(pred_training))
        truth_features = self._physical_top_system_features(self._training_tensor_to_physical_flat(truth_training))
        losses = []
        for group in groups:
            name = str(group.get("name", "group")).strip()
            variables = list(group.get("variables", []) or [])
            if not name or not variables:
                raise ValueError("Each train.observable_losses.mmd_top_system.groups entry needs name and variables.")
            missing = [var for var in variables if var not in pred_features]
            if missing:
                raise ValueError(f"Unsupported mmd_top_system variables for group {name}: {missing}")
            pred_group = torch.stack([pred_features[var] for var in variables], dim=1)
            truth_group = torch.stack([truth_features[var] for var in variables], dim=1)
            if bool(mmd_cfg.get("use_scaled_features", False)):
                combined = torch.cat([pred_group, truth_group], dim=0)
                center = torch.median(combined, dim=0).values.detach()
                q75 = torch.quantile(combined, 0.75, dim=0).detach()
                q25 = torch.quantile(combined, 0.25, dim=0).detach()
                scale = torch.clamp(q75 - q25, min=float(mmd_cfg.get("scale_eps", 1.0e-6))).detach()
                pred_group = (pred_group - center) / scale
                truth_group = (truth_group - center) / scale
            loss = multi_kernel_mmd(
                pred_group,
                truth_group,
                bandwidths=[float(x) for x in mmd_cfg.get("bandwidths", [0.5, 1.0, 2.0, 4.0])],
                max_samples=int(mmd_cfg.get("max_samples", 256)),
                kernel=str(mmd_cfg.get("kernel", "rbf_multiscale")),
            )
            self.log(f"{stage}_mmd_top_system_{name}", loss, prog_bar=False, on_step=False, on_epoch=True)
            losses.append(loss)
        return torch.stack(losses).mean() if losses else torch.tensor(0.0, device=pred_training.device, dtype=pred_training.dtype)

    def _truth_mttbar_from_batch(self, batch, targets_scaled: torch.Tensor | None = None) -> torch.Tensor:
        if "targets_physical" in batch:
            return mttbar_from_physical(batch["targets_physical"].to(self.device).float())
        if targets_scaled is None:
            targets_scaled = batch["targets"].float()
        return self._mttbar_from_training(self._unscale_target_tensor(targets_scaled))

    def _aux_mttbar_target(self, truth_mttbar: torch.Tensor) -> torch.Tensor:
        target_name = str(self.aux_mttbar_cfg.get("target", "log_mttbar")).lower()
        eps = float(self.full_config.dataset.target.get("eps", 1.0e-6))
        if target_name == "log_mttbar":
            return torch.log(torch.clamp(truth_mttbar, min=eps)).unsqueeze(-1)
        if target_name == "mttbar":
            return truth_mttbar.unsqueeze(-1)
        raise ValueError("model.auxiliary.mttbar.target must be one of: log_mttbar, mttbar.")

    def _aux_mttbar_to_physical(self, aux_pred: torch.Tensor) -> torch.Tensor:
        target_name = str(self.aux_mttbar_cfg.get("target", "log_mttbar")).lower()
        values = aux_pred.reshape(-1)
        if target_name == "log_mttbar":
            return torch.exp(values)
        if target_name == "mttbar":
            return values
        raise ValueError("model.auxiliary.mttbar.target must be one of: log_mttbar, mttbar.")

    def _aux_mttbar_prediction(self, raw_context: torch.Tensor, flow_context: torch.Tensor | None = None) -> torch.Tensor | None:
        if self.aux_mttbar_head is None:
            return None
        context = flow_context if self.aux_mttbar_use_projected_context else raw_context
        if bool(self.aux_mttbar_cfg.get("detach_context", False)):
            context = context.detach()
        return self.aux_mttbar_head(context)

    def _aux_mttbar_loss(self, aux_pred: torch.Tensor, truth_mttbar: torch.Tensor) -> torch.Tensor:
        target = self._aux_mttbar_target(truth_mttbar).to(aux_pred.device, aux_pred.dtype)
        loss_name = str(self.aux_mttbar_cfg.get("loss", "huber")).lower()
        if loss_name == "huber":
            return F.huber_loss(aux_pred, target, delta=float(self.aux_mttbar_cfg.get("huber_delta", 1.0)))
        if loss_name in {"mse", "l2"}:
            return F.mse_loss(aux_pred, target)
        if loss_name in {"mae", "l1"}:
            return F.l1_loss(aux_pred, target)
        raise ValueError("model.auxiliary.mttbar.loss must be one of: huber, mse, mae.")

    def _tail_conditioning_loss(
        self,
        tail_outputs: dict[str, torch.Tensor],
        truth_mttbar: torch.Tensor,
        stage: str,
    ) -> torch.Tensor:
        if not self.tail_conditioning_enabled or not tail_outputs:
            return torch.tensor(0.0, device=truth_mttbar.device)
        total = torch.tensor(0.0, device=truth_mttbar.device)
        edges = self.tail_conditioning_bin_edges.to(truth_mttbar.device, truth_mttbar.dtype)
        labels = torch.bucketize(truth_mttbar, edges[1:-1], right=False).long()
        if "bin_logits" in tail_outputs:
            logits = tail_outputs["bin_logits"]
            ce = F.cross_entropy(logits, labels)
            acc = (torch.argmax(logits.detach(), dim=-1) == labels).float().mean()
            total = total + float(self.tail_conditioning_cfg.get("loss_weight_class", 0.0)) * ce
            self.log(f"{stage}_mttbar_bin_ce", ce, prog_bar=False, on_step=False, on_epoch=True)
            self.log(f"{stage}_mttbar_bin_acc", acc, prog_bar=False, on_step=False, on_epoch=True)
        if "log_mttbar" in tail_outputs:
            pred = tail_outputs["log_mttbar"]
            target = torch.log(torch.clamp(truth_mttbar, min=float(self.full_config.dataset.target.get("eps", 1.0e-6)))).unsqueeze(-1)
            loss_name = str(self.tail_conditioning_cfg.get("regression_loss", "smooth_l1")).lower()
            if loss_name in {"smooth_l1", "huber"}:
                reg_loss = F.smooth_l1_loss(pred, target, beta=float(self.tail_conditioning_cfg.get("regression_beta", 1.0)))
            elif loss_name in {"mse", "l2"}:
                reg_loss = F.mse_loss(pred, target)
            elif loss_name in {"mae", "l1"}:
                reg_loss = F.l1_loss(pred, target)
            else:
                raise ValueError("model.flow.tail_conditioning.regression_loss must be smooth_l1, mse, or mae.")
            total = total + float(self.tail_conditioning_cfg.get("loss_weight_regression", 0.0)) * reg_loss
            self.log(f"{stage}_log_mttbar_aux_loss", reg_loss, prog_bar=False, on_step=False, on_epoch=True)
        return total

    def _training_mttbar_sample_loss(
        self,
        context: torch.Tensor,
        truth_mttbar: torch.Tensor,
        stage: str,
    ) -> torch.Tensor | None:
        cfg = self.training_sample_loss_cfg
        if not bool(cfg.get("enabled", False)):
            return None
        if stage != "train" and not bool(cfg.get("run_on_validation", False)):
            return None
        num_samples = int(cfg.get("num_samples", 4))
        if num_samples <= 0:
            raise ValueError("model.flow.training_sample_loss.num_samples must be positive.")
        samples = self.flow.sample(
            num_samples,
            context,
            sample_chunk_size=int(self.full_config.model.flow.get("sample_chunk_size", 8192)),
            latent_clip=self.full_config.model.flow.get("latent_clip", 5.0),
        )
        if bool(cfg.get("detach_samples", False)):
            samples = samples.detach()
        samples_training = self._unscale_target_tensor(samples)
        samples_mtt = self._mttbar_from_training(samples_training)
        estimator_name = str(cfg.get("estimator", "sample_mean")).lower()
        if estimator_name != "sample_mean":
            raise ValueError("model.flow.training_sample_loss.estimator currently supports only sample_mean.")
        pred = samples_mtt.mean(dim=1)
        loss_name = str(cfg.get("loss", "smooth_l1")).lower()
        if loss_name in {"smooth_l1", "huber"}:
            per_event = F.smooth_l1_loss(pred, truth_mttbar, reduction="none", beta=float(cfg.get("beta", 50.0)))
        elif loss_name in {"mse", "l2"}:
            per_event = (pred - truth_mttbar) ** 2
        elif loss_name in {"mae", "l1"}:
            per_event = (pred - truth_mttbar).abs()
        else:
            raise ValueError("model.flow.training_sample_loss.loss must be smooth_l1, mse, or mae.")
        reference = max(float(cfg.get("tail_weight_reference", 600.0)), 1.0e-6)
        weights = torch.pow(torch.clamp(truth_mttbar / reference, min=0.0), float(cfg.get("tail_weight_alpha", 0.75)))
        weights = torch.clamp(weights, min=1.0, max=float(cfg.get("tail_weight_max", 5.0)))
        weighted = (weights * per_event).mean()
        valid = torch.isfinite(pred) & torch.isfinite(truth_mttbar) & (truth_mttbar > 0)
        self.log(f"{stage}_mttbar_sample_loss", per_event.mean(), prog_bar=False, on_step=False, on_epoch=True)
        self.log(f"{stage}_mttbar_sample_loss_weighted", weighted, prog_bar=False, on_step=False, on_epoch=True)
        if valid.any():
            self.log(f"{stage}_mttbar_sample_response_mean", (pred[valid] / truth_mttbar[valid]).mean(), prog_bar=False, on_step=False, on_epoch=True)
        self.log(
            f"{stage}_mttbar_sample_loss_differentiable_sampling",
            torch.tensor(0.0 if bool(cfg.get("detach_samples", False)) else 1.0, device=context.device),
            prog_bar=False,
            on_step=False,
            on_epoch=True,
        )
        return float(cfg.get("loss_weight", 0.01)) * weighted

    def _observable_losses_enabled(self) -> bool:
        cfg = self.observable_losses_cfg or {}
        return any(
            bool(cfg.get(name, {}).get("enabled", False))
            for name in ("q50_log_mttbar", "mttbar_response", "crps_log_mttbar", "mmd_top_system")
        )

    @staticmethod
    def _observable_bin_edges(cfg_section) -> list[float]:
        edges = TransformerModel._parse_edges(cfg_section.get("bins", [250.0, 400.0, 600.0, 800.0, 1000.0, 1500.0]))
        if len(edges) < 2:
            raise ValueError("observable loss bins must contain at least two lower/upper edges.")
        if not math.isinf(edges[-1]):
            edges = list(edges) + [float("inf")]
        return edges

    def _bin_balanced_mean(
        self,
        per_event: torch.Tensor,
        truth_mttbar: torch.Tensor,
        cfg_section,
    ) -> torch.Tensor:
        min_bin_count = int(cfg_section.get("min_bin_count", 1))
        valid = torch.isfinite(per_event) & torch.isfinite(truth_mttbar) & (truth_mttbar > 0)
        losses = []
        for low, high in zip(self._observable_bin_edges(cfg_section)[:-1], self._observable_bin_edges(cfg_section)[1:]):
            if math.isinf(high):
                in_bin = valid & (truth_mttbar >= low)
            else:
                in_bin = valid & (truth_mttbar >= low) & (truth_mttbar < high)
            if int(in_bin.sum().detach().cpu()) >= min_bin_count:
                losses.append(per_event[in_bin].mean())
        if not losses:
            return torch.tensor(0.0, device=per_event.device, dtype=per_event.dtype)
        return torch.stack(losses).mean()

    def _observable_mttbar_losses(
        self,
        context: torch.Tensor,
        truth_mttbar: torch.Tensor,
        targets_scaled: torch.Tensor,
        stage: str,
    ) -> torch.Tensor:
        cfg = self.observable_losses_cfg or {}
        if not self._observable_losses_enabled():
            return torch.tensor(0.0, device=context.device)
        if self.flow is None:
            raise RuntimeError("Observable mttbar losses require model.output_mode=flow.")

        sample_counts = []
        for name in ("q50_log_mttbar", "crps_log_mttbar", "mmd_top_system"):
            section = cfg.get(name, {}) or {}
            if bool(section.get("enabled", False)):
                sample_counts.append(int(section.get("num_samples", 8)))
        if bool((cfg.get("mttbar_response", {}) or {}).get("enabled", False)):
            sample_counts.append(int((cfg.get("q50_log_mttbar", {}) or {}).get("num_samples", 8)))
        num_samples = max(sample_counts) if sample_counts else 0
        if num_samples <= 0:
            raise ValueError("Enabled observable losses require a positive num_samples value.")

        samples = self.flow.sample(
            num_samples,
            context,
            sample_chunk_size=int(self.full_config.model.flow.get("sample_chunk_size", 8192)),
            latent_clip=self.full_config.model.flow.get("latent_clip", 5.0),
        )
        samples_mtt = self._mttbar_from_training(self._unscale_target_tensor(samples))
        if not torch.isfinite(samples_mtt).all():
            raise ValueError("Observable loss flow samples produced non-finite mttbar values.")
        truth = truth_mttbar.to(samples_mtt.device, samples_mtt.dtype)
        eps = float(self.full_config.dataset.target.get("eps", 1.0e-6))
        q50 = torch.median(samples_mtt, dim=1).values
        total = torch.tensor(0.0, device=samples_mtt.device, dtype=samples_mtt.dtype)

        q50_cfg = cfg.get("q50_log_mttbar", {}) or {}
        if bool(q50_cfg.get("enabled", False)):
            if bool(q50_cfg.get("use_log", True)):
                pred_value = torch.log(torch.clamp(q50, min=eps))
                truth_value = torch.log(torch.clamp(truth, min=eps))
            else:
                pred_value = q50
                truth_value = truth
            per_event = F.smooth_l1_loss(
                pred_value,
                truth_value,
                reduction="none",
                beta=float(q50_cfg.get("beta", 0.05)),
            )
            base = self._bin_balanced_mean(per_event, truth, q50_cfg)
            weighted = float(q50_cfg.get("weight", 0.0)) * base
            self.log(f"{stage}_q50_log_mttbar_loss", base, prog_bar=False, on_step=False, on_epoch=True)
            self.log(f"{stage}_q50_log_mttbar_loss_weighted", weighted, prog_bar=False, on_step=False, on_epoch=True)
            total = total + weighted

        response_cfg = cfg.get("mttbar_response", {}) or {}
        if bool(response_cfg.get("enabled", False)):
            if bool(response_cfg.get("use_log_response", True)):
                response = torch.log(torch.clamp(q50, min=eps) / torch.clamp(truth, min=eps))
            else:
                response = q50 / torch.clamp(truth, min=eps) - 1.0
            min_bin_count = int(response_cfg.get("min_bin_count", 1))
            valid = torch.isfinite(response) & torch.isfinite(truth) & (truth > 0)
            penalties = []
            for low, high in zip(self._observable_bin_edges(response_cfg)[:-1], self._observable_bin_edges(response_cfg)[1:]):
                if math.isinf(high):
                    in_bin = valid & (truth >= low)
                else:
                    in_bin = valid & (truth >= low) & (truth < high)
                if int(in_bin.sum().detach().cpu()) >= min_bin_count:
                    penalties.append(response[in_bin].mean().pow(2))
            base = torch.stack(penalties).mean() if penalties else torch.tensor(0.0, device=samples_mtt.device, dtype=samples_mtt.dtype)
            weighted = float(response_cfg.get("weight", 0.0)) * base
            self.log(f"{stage}_mttbar_response_loss", base, prog_bar=False, on_step=False, on_epoch=True)
            self.log(f"{stage}_mttbar_response_loss_weighted", weighted, prog_bar=False, on_step=False, on_epoch=True)
            total = total + weighted

        crps_cfg = cfg.get("crps_log_mttbar", {}) or {}
        if bool(crps_cfg.get("enabled", False)):
            if bool(crps_cfg.get("use_log", True)):
                x = torch.log(torch.clamp(samples_mtt, min=eps))
                y = torch.log(torch.clamp(truth, min=eps))
            else:
                x = samples_mtt
                y = truth
            sharpness = (x - y[:, None]).abs().mean(dim=1)
            pairwise = (x[:, :, None] - x[:, None, :]).abs().mean(dim=(1, 2))
            per_event = sharpness - 0.5 * pairwise
            base = self._bin_balanced_mean(per_event, truth, crps_cfg)
            weighted = float(crps_cfg.get("weight", 0.0)) * base
            self.log(f"{stage}_crps_log_mttbar_loss", base, prog_bar=False, on_step=False, on_epoch=True)
            self.log(f"{stage}_crps_log_mttbar_loss_weighted", weighted, prog_bar=False, on_step=False, on_epoch=True)
            total = total + weighted

        mmd_cfg = cfg.get("mmd_top_system", {}) or {}
        if bool(mmd_cfg.get("enabled", False)):
            sample_limit = int(mmd_cfg.get("max_samples", 256))
            if sample_limit <= 0:
                raise ValueError("train.observable_losses.mmd_top_system.max_samples must be positive.")
            source = str(mmd_cfg.get("source", "sample")).lower()
            samples_training = self._unscale_target_tensor(samples)
            if source in {"sample", "samples"}:
                pred_training = samples_training.reshape(-1, self.target_dim)
                truth_training = self._unscale_target_tensor(targets_scaled.to(samples.device, samples.dtype))
            elif source == "component_central":
                pred_training = self._unscale_target_tensor(self._central_from_samples(samples, context=context))
                truth_training = self._unscale_target_tensor(targets_scaled.to(samples.device, samples.dtype))
            elif source == "q50":
                pred_training = torch.median(samples_training, dim=1).values
                truth_training = self._unscale_target_tensor(targets_scaled.to(samples.device, samples.dtype))
            elif source == "one_sample":
                pred_training = samples_training[:, 0, :]
                truth_training = self._unscale_target_tensor(targets_scaled.to(samples.device, samples.dtype))
            else:
                raise ValueError(
                    "train.observable_losses.mmd_top_system.source must be one of: component_central, q50, one_sample, sample."
                )
            target_features = self._unscale_target_tensor(targets_scaled.to(samples.device, samples.dtype))
            if source in {"sample", "samples"}:
                base = self._mmd_group_loss(pred_training, target_features, mmd_cfg, stage)
            else:
                base = self._mmd_group_loss(pred_training, truth_training, mmd_cfg, stage)
            weighted = float(mmd_cfg.get("weight", 0.0)) * base
            self.log(f"{stage}_mmd_top_system_loss", base, prog_bar=False, on_step=False, on_epoch=True)
            self.log(f"{stage}_mmd_top_system_loss_weighted", weighted, prog_bar=False, on_step=False, on_epoch=True)
            total = total + weighted

        return total

    def _nll_weights(self, batch, targets_scaled: torch.Tensor, stage: str) -> torch.Tensor | None:
        cfg = self.full_config.train.get("nll_weighting", {})
        if not bool(cfg.get("enabled", False)):
            return None
        if stage != "train" and not bool(cfg.get("apply_to_val", False)):
            return None
        if str(cfg.get("observable", "mttbar")).lower() != "mttbar":
            raise ValueError("train.nll_weighting.observable currently supports only 'mttbar'.")
        truth_mttbar = self._truth_mttbar_from_batch(batch, targets_scaled=targets_scaled).to(targets_scaled.device)
        reference = float(cfg.get("reference", 500.0))
        alpha = float(cfg.get("alpha", 0.5))
        weights = torch.pow(torch.clamp(truth_mttbar / max(reference, 1.0e-6), min=0.0), alpha)
        weights = torch.clamp(weights, min=float(cfg.get("min_weight", 1.0)), max=float(cfg.get("max_weight", 3.0)))
        if bool(cfg.get("normalize_mean", True)):
            weights = weights / torch.clamp(weights.mean(), min=1.0e-6)
        return weights.detach()

    def _log_nll_weight_diagnostics(self, weights: torch.Tensor, truth_mttbar: torch.Tensor, stage: str) -> None:
        finite = torch.isfinite(weights) & torch.isfinite(truth_mttbar) & (truth_mttbar > 0)
        if not finite.any():
            return
        w = weights[finite]
        truth = truth_mttbar[finite]
        quantiles = torch.quantile(
            w,
            torch.tensor([0.50, 0.90, 0.99], dtype=w.dtype, device=w.device),
        )
        diagnostics = {
            f"{stage}_nll_weight_mean": w.mean(),
            f"{stage}_nll_weight_min": w.min(),
            f"{stage}_nll_weight_max": w.max(),
            f"{stage}_nll_weight_p50": quantiles[0],
            f"{stage}_nll_weight_p90": quantiles[1],
            f"{stage}_nll_weight_p99": quantiles[2],
            f"{stage}_nll_weighted_mttbar_mean": (w * truth).sum() / torch.clamp(w.sum(), min=1.0e-6),
            f"{stage}_nll_weighted_mttbar_gt_1000_frac": (w * (truth > 1000.0).to(w.dtype)).sum() / torch.clamp(w.sum(), min=1.0e-6),
            f"{stage}_nll_weighted_mttbar_gt_1500_frac": (w * (truth > 1500.0).to(w.dtype)).sum() / torch.clamp(w.sum(), min=1.0e-6),
        }
        for name, value in diagnostics.items():
            self.log(name, value, prog_bar=False, on_step=False, on_epoch=True, sync_dist=False)

    def _central_from_samples(self, samples: torch.Tensor, central: str | None = None, context: torch.Tensor | None = None) -> torch.Tensor:
        central = str(central or self.full_config.model.flow.get("central_prediction", "mean")).lower()
        if central == "mean":
            return samples.mean(dim=1)
        if central == "median":
            return samples.median(dim=1).values
        if central == "z0":
            if context is None:
                raise NotImplementedError("central_prediction=z0 requires flow context.")
            return self.flow.z0(context)
        raise ValueError(f"Unsupported flow central_prediction={central!r}; use mean, median, or z0.")

    def _try_flow_samples(self, context: torch.Tensor, sample_count: int, *, stage: str):
        """
        Draw flow samples for diagnostics. Sampling failures should not kill
        NLL training/validation because the training objective is log_prob.
        """
        try:
            return self.flow.sample(sample_count, context)
        except (AssertionError, RuntimeError, ValueError) as exc:
            logger.warning(
                "Skipping %s flow sample diagnostics because spline inverse sampling failed: %s",
                stage,
                exc,
            )
            self.log(
                f"{stage}_flow_sample_failed",
                torch.tensor(1.0, device=context.device),
                prog_bar=False,
                on_step=False,
                on_epoch=True,
                sync_dist=False,
            )
            return None

    def _shared_step_deterministic(self, batch, stage):
        preds = self(batch["tokens"], batch["type_ids"], batch["padding_mask"])
        targets = batch["targets"].float()
        self._copy_target_stats_from_batch(batch)
        if preds.shape != targets.shape or preds.ndim != 2 or preds.shape[1] != self.target_dim:
            raise ValueError(
                f"Expected preds.shape == targets.shape == (batch, {self.target_dim}), got preds={tuple(preds.shape)} "
                f"targets={tuple(targets.shape)}."
            )
        loss = self.criterion(preds, targets)
        err = preds.detach() - targets.detach()
        mae = err.abs().mean()
        rmse = torch.sqrt(torch.mean(err**2))

        self.log(f"{stage}_loss", loss, prog_bar=(stage != "train"), on_step=False, on_epoch=True)
        self.log(f"{stage}_mae", mae, prog_bar=False, on_step=False, on_epoch=True)
        self.log(f"{stage}_rmse", rmse, prog_bar=False, on_step=False, on_epoch=True)
        if stage == "val":
            component_mae = err.abs().mean(dim=0)
            for i, name in enumerate(self.target_components):
                self.log(f"val_mae_{name}", component_mae[i], prog_bar=False, on_step=False, on_epoch=True)

        if stage == "train" and not self._logged_first_train_batch:
            logger.info(
                "First train batch: tokens=%s type_ids=%s padding_mask=%s targets=%s preds=%s device=%s.",
                tuple(batch["tokens"].shape),
                tuple(batch["type_ids"].shape),
                tuple(batch["padding_mask"].shape),
                tuple(targets.shape),
                tuple(preds.shape),
                preds.device,
            )
            self._logged_first_train_batch = True
        return loss, preds, targets

    def _shared_step_flow(self, batch, stage):
        self._copy_target_stats_from_batch(batch)
        targets = batch["targets"].float()
        if targets.ndim != 2 or targets.shape[1] != self.target_dim:
            raise ValueError(f"Expected scaled flow targets with shape (batch, {self.target_dim}), got {tuple(targets.shape)}.")
        if not torch.isfinite(targets).all():
            raise ValueError("Flow targets contain non-finite values.")
        raw_context = self._raw_context(batch)
        context, tail_outputs = self._flow_context_from_raw(raw_context)
        if not torch.isfinite(context).all():
            raise ValueError("Flow context contains non-finite values.")
        log_prob = self.flow.log_prob(targets, context)
        if not torch.isfinite(log_prob).all():
            bad = int((~torch.isfinite(log_prob)).sum().detach().cpu())
            raise ValueError(f"Flow log_prob contains {bad} non-finite entries.")
        nll_per_event = -log_prob
        weights = self._nll_weights(batch, targets, stage)
        if weights is not None:
            weights = weights.to(nll_per_event.device, nll_per_event.dtype)
            nll_loss = (weights * nll_per_event).mean()
            truth_for_weights = self._truth_mttbar_from_batch(batch, targets_scaled=targets).to(weights.device, weights.dtype)
            self._log_nll_weight_diagnostics(weights, truth_for_weights, stage)
        else:
            nll_loss = nll_per_event.mean()
        loss = nll_loss
        bits_per_dim = nll_loss / (float(self.target_dim) * math.log(2.0))
        truth_mttbar = None

        if self.tail_conditioning_enabled:
            truth_mttbar = self._truth_mttbar_from_batch(batch, targets_scaled=targets).to(context.device)
            tail_loss = self._tail_conditioning_loss(tail_outputs, truth_mttbar, stage)
            loss = loss + tail_loss
            self.log(f"{stage}_tail_conditioning_loss", tail_loss, prog_bar=False, on_step=False, on_epoch=True)

        if self._observable_losses_enabled():
            if truth_mttbar is None:
                truth_mttbar = self._truth_mttbar_from_batch(batch, targets_scaled=targets).to(context.device)
            observable_loss = self._observable_mttbar_losses(context, truth_mttbar, targets, stage)
            loss = loss + observable_loss
            self.log(f"{stage}_observable_mttbar_loss", observable_loss, prog_bar=False, on_step=False, on_epoch=True)

        sample_loss = self._training_mttbar_sample_loss(
            context,
            self._truth_mttbar_from_batch(batch, targets_scaled=targets).to(context.device) if truth_mttbar is None else truth_mttbar,
            stage,
        )
        if sample_loss is not None:
            loss = loss + sample_loss

        aux_pred = self._aux_mttbar_prediction(raw_context, context)
        if aux_pred is not None:
            if truth_mttbar is None:
                truth_mttbar = self._truth_mttbar_from_batch(batch, targets_scaled=targets).to(aux_pred.device)
            else:
                truth_mttbar = truth_mttbar.to(aux_pred.device)
            aux_loss = self._aux_mttbar_loss(aux_pred, truth_mttbar)
            loss = loss + self.aux_mttbar_loss_weight * aux_loss
            self.log(f"{stage}_aux_mttbar_loss", aux_loss, prog_bar=False, on_step=False, on_epoch=True)
            if stage == "val":
                aux_mttbar = self._aux_mttbar_to_physical(aux_pred.detach())
                valid_aux = torch.isfinite(aux_mttbar) & torch.isfinite(truth_mttbar) & (truth_mttbar > 0)
                if valid_aux.any():
                    self.log(
                        "val_aux_mttbar_mae",
                        (aux_mttbar[valid_aux] - truth_mttbar[valid_aux]).abs().mean(),
                        prog_bar=False,
                        on_step=False,
                        on_epoch=True,
                    )
                    self.log(
                        "val_aux_mttbar_response_mean",
                        (aux_mttbar[valid_aux] / truth_mttbar[valid_aux]).mean(),
                        prog_bar=False,
                        on_step=False,
                        on_epoch=True,
                    )

        self.log(f"{stage}_loss", loss, prog_bar=(stage != "train"), on_step=False, on_epoch=True)
        self.log(f"{stage}_nll", nll_loss, prog_bar=False, on_step=False, on_epoch=True)
        self.log(f"{stage}_nll_unweighted", nll_per_event.mean(), prog_bar=False, on_step=False, on_epoch=True)
        self.log(f"{stage}_bits_per_dim", bits_per_dim, prog_bar=False, on_step=False, on_epoch=True)
        self.log(
            f"{stage}_log_prob_mean",
            log_prob.detach().mean(),
            prog_bar=False,
            on_step=False,
            on_epoch=True,
        )

        preds = None
        if stage == "val":
            sample_count = int(self.full_config.model.flow.get("eval_sample_count", 0))
            if sample_count > 0:
                samples = self._try_flow_samples(context, sample_count, stage=stage)
                if samples is not None:
                    preds = self._central_from_samples(samples, context=context)
                    if torch.isfinite(preds).all():
                        err = preds.detach() - targets.detach()
                        mae = err.abs().mean()
                        rmse = torch.sqrt(torch.mean(err**2))
                        self.log("val_mae", mae, prog_bar=False, on_step=False, on_epoch=True)
                        self.log("val_rmse", rmse, prog_bar=False, on_step=False, on_epoch=True)
                        component_mae = err.abs().mean(dim=0)
                        for i, name in enumerate(self.target_components):
                            self.log(f"val_mae_{name}", component_mae[i], prog_bar=False, on_step=False, on_epoch=True)
                        self._log_validation_mttbar_sample_metrics(samples.detach(), preds.detach(), targets.detach())
                    else:
                        logger.warning("Skipping val MAE/RMSE because flow central prediction contains non-finite values.")
                        preds = None
            else:
                logger.debug("Skipping validation flow sampling because model.flow.eval_sample_count <= 0.")

        if stage == "train" and not self._logged_first_train_batch:
            logger.info(
                "First flow train batch: tokens=%s type_ids=%s padding_mask=%s targets=%s context=%s "
                "loss=%.6g bits_per_dim=%.6g device=%s.",
                tuple(batch["tokens"].shape),
                tuple(batch["type_ids"].shape),
                tuple(batch["padding_mask"].shape),
                tuple(targets.shape),
                tuple(context.shape),
                float(loss.detach().cpu()),
                float(bits_per_dim.detach().cpu()),
                context.device,
            )
            self._logged_first_train_batch = True
        return loss, preds, targets

    def _log_validation_mttbar_sample_metrics(self, samples_scaled: torch.Tensor, central_scaled: torch.Tensor, targets_scaled: torch.Tensor) -> None:
        batch_size, sample_count, _ = samples_scaled.shape
        samples_training = self._unscale_target_tensor(samples_scaled)
        truth_training = self._unscale_target_tensor(targets_scaled)
        central_training = self._unscale_target_tensor(central_scaled)
        truth_mtt = self._mttbar_from_training(truth_training)
        central_mtt = self._mttbar_from_training(central_training)
        samples_mtt = self._mttbar_from_training(samples_training)

        quantiles = torch.quantile(
            samples_mtt,
            torch.tensor([0.05, 0.16, 0.50, 0.84, 0.95, 0.99], device=samples_mtt.device),
            dim=1,
        )
        q05, q16, q50, q84, q95, q99 = quantiles
        sample_mean = samples_mtt.mean(dim=1)
        sample_median = q50
        sample_std = samples_mtt.std(dim=1)
        sorted_samples = torch.sort(samples_mtt, dim=1).values
        trim_fraction = float(self.full_config.get("validation", {}).get("mttbar_trim_fraction", 0.1))
        trim_count = int(max(0, min(sample_count // 2 - 1, round(sample_count * trim_fraction)))) if sample_count >= 4 else 0
        sample_trimmed_mean = (
            sorted_samples[:, trim_count : sample_count - trim_count].mean(dim=1) if trim_count > 0 else sample_mean
        )
        pit = (samples_mtt <= truth_mtt[:, None]).float().mean(dim=1)
        valid = torch.isfinite(truth_mtt) & torch.isfinite(q50) & (truth_mtt > 0)
        if not valid.any():
            return
        metrics = {
            "val_mttbar_from_component_central_mae": (central_mtt[valid] - truth_mtt[valid]).abs().mean(),
            "val_mttbar_from_component_central_response_mean": (central_mtt[valid] / truth_mtt[valid]).mean(),
            "val_mttbar_sample_mean_mae": (sample_mean[valid] - truth_mtt[valid]).abs().mean(),
            "val_mttbar_sample_mean_rmse": torch.sqrt(torch.mean((sample_mean[valid] - truth_mtt[valid]) ** 2)),
            "val_mttbar_sample_mean_response_mean": (sample_mean[valid] / truth_mtt[valid]).mean(),
            "val_mttbar_sample_median_mae": (sample_median[valid] - truth_mtt[valid]).abs().mean(),
            "val_mttbar_sample_median_rmse": torch.sqrt(torch.mean((sample_median[valid] - truth_mtt[valid]) ** 2)),
            "val_mttbar_sample_median_response_mean": (sample_median[valid] / truth_mtt[valid]).mean(),
            "val_mttbar_sample_trimmed_mean_response_mean": (sample_trimmed_mean[valid] / truth_mtt[valid]).mean(),
            "val_mttbar_sample_q16_response_mean": (q16[valid] / truth_mtt[valid]).mean(),
            "val_mttbar_sample_q50_response_mean": (q50[valid] / truth_mtt[valid]).mean(),
            "val_mttbar_sample_q84_response_mean": (q84[valid] / truth_mtt[valid]).mean(),
            "val_mttbar_sample_q95_response_mean": (q95[valid] / truth_mtt[valid]).mean(),
            "val_mttbar_sample_q99_response_mean": (q99[valid] / truth_mtt[valid]).mean(),
            "val_mttbar_q50_mae": (q50[valid] - truth_mtt[valid]).abs().mean(),
            "val_mttbar_q50_response_mean": (q50[valid] / truth_mtt[valid]).mean(),
            "val_mttbar_truth_pit_mean": pit[valid].mean(),
            "val_mttbar_truth_pit_median": pit[valid].median(),
            "val_mttbar_truth_pit_gt_0p5_fraction": (pit[valid] > 0.5).float().mean(),
            "val_mttbar_truth_pit_gt_0p84_fraction": (pit[valid] > 0.84).float().mean(),
            "val_mttbar_truth_pit_lt_0p16_fraction": (pit[valid] < 0.16).float().mean(),
        }
        for name, value in metrics.items():
            self.log(name, value, prog_bar=False, on_epoch=True, sync_dist=False)

        interval68_valid = valid & torch.isfinite(q16) & torch.isfinite(q84)
        if interval68_valid.any():
            covered68 = (truth_mtt[interval68_valid] >= q16[interval68_valid]) & (truth_mtt[interval68_valid] <= q84[interval68_valid])
            self.log("val_mttbar_sample_68_coverage", covered68.float().mean(), prog_bar=False, on_epoch=True, sync_dist=False)
            self.log("val_mttbar_q16_q84_coverage", covered68.float().mean(), prog_bar=False, on_epoch=True, sync_dist=False)
            self.log("val_mttbar_q16_q84_width_mean", (q84[interval68_valid] - q16[interval68_valid]).mean(), prog_bar=False, on_epoch=True, sync_dist=False)
        interval90_valid = valid & torch.isfinite(q05) & torch.isfinite(q95)
        if interval90_valid.any():
            covered90 = (truth_mtt[interval90_valid] >= q05[interval90_valid]) & (truth_mtt[interval90_valid] <= q95[interval90_valid])
            self.log("val_mttbar_sample_90_coverage", covered90.float().mean(), prog_bar=False, on_epoch=True, sync_dist=False)
        self.log("val_mttbar_sample_mean_mean", sample_mean[torch.isfinite(sample_mean)].mean(), prog_bar=False, on_epoch=True, sync_dist=False)
        self.log("val_mttbar_sample_std_mean", sample_std[torch.isfinite(sample_std)].mean(), prog_bar=False, on_epoch=True, sync_dist=False)

        bin_edges = list(self.full_config.get("validation", {}).get("mttbar_bins", [250, 400, 600, 800, 1000, 1500]))
        edges = [float(x) for x in bin_edges] + [float("inf")]
        for low, high in zip(edges[:-1], edges[1:]):
            if not math.isfinite(high):
                in_bin = valid & (truth_mtt >= low)
                label = f"gt_{int(low)}"
            else:
                in_bin = valid & (truth_mtt >= low) & (truth_mtt < high)
                label = f"{int(low)}_{int(high)}"
            if not in_bin.any():
                continue
            self.log(
                f"val_mttbar_q50_response_bin_{label}",
                (q50[in_bin] / truth_mtt[in_bin]).mean(),
                prog_bar=False,
                on_epoch=True,
                sync_dist=False,
            )
            self.log(
                f"val_mttbar_q50_response_mean_bin_{label}",
                (q50[in_bin] / truth_mtt[in_bin]).mean(),
                prog_bar=False,
                on_epoch=True,
                sync_dist=False,
            )
            self.log(
                f"val_mttbar_sample_mean_response_bin_{label}",
                (sample_mean[in_bin] / truth_mtt[in_bin]).mean(),
                prog_bar=False,
                on_epoch=True,
                sync_dist=False,
            )
            self.log(
                f"val_mttbar_sample_mean_response_mean_bin_{label}",
                (sample_mean[in_bin] / truth_mtt[in_bin]).mean(),
                prog_bar=False,
                on_epoch=True,
                sync_dist=False,
            )

        finite_samples = samples_mtt[torch.isfinite(samples_mtt)]
        if finite_samples.numel() > 0:
            self.log("val_mttbar_raw_sample_gt_1tev_frac", (finite_samples > 1000.0).float().mean(), prog_bar=False, on_epoch=True, sync_dist=False)
            self.log("val_mttbar_raw_sample_gt_1p5tev_frac", (finite_samples > 1500.0).float().mean(), prog_bar=False, on_epoch=True, sync_dist=False)
            self.log("val_mttbar_sample_gt_2tev_frac", (finite_samples > 2000.0).float().mean(), prog_bar=False, on_epoch=True, sync_dist=False)
            self.log("val_mttbar_raw_sample_gt_2tev_frac", (finite_samples > 2000.0).float().mean(), prog_bar=False, on_epoch=True, sync_dist=False)
            self.log("val_mttbar_sample_gt_5tev_frac", (finite_samples > 5000.0).float().mean(), prog_bar=False, on_epoch=True, sync_dist=False)
            self.log("val_mttbar_raw_sample_gt_5tev_frac", (finite_samples > 5000.0).float().mean(), prog_bar=False, on_epoch=True, sync_dist=False)
        self.log("val_mttbar_truth_gt_1tev_frac", (truth_mtt[valid] > 1000.0).float().mean(), prog_bar=False, on_epoch=True, sync_dist=False)
        self.log("val_mttbar_truth_gt_1p5tev_frac", (truth_mtt[valid] > 1500.0).float().mean(), prog_bar=False, on_epoch=True, sync_dist=False)
        self.log("val_mttbar_central_gt_1tev_frac", (central_mtt[valid] > 1000.0).float().mean(), prog_bar=False, on_epoch=True, sync_dist=False)
        self.log("val_mttbar_central_gt_1p5tev_frac", (central_mtt[valid] > 1500.0).float().mean(), prog_bar=False, on_epoch=True, sync_dist=False)
        self.log("val_mttbar_q50_gt_1tev_frac", (q50[valid] > 1000.0).float().mean(), prog_bar=False, on_epoch=True, sync_dist=False)
        self.log("val_mttbar_q50_gt_1p5tev_frac", (q50[valid] > 1500.0).float().mean(), prog_bar=False, on_epoch=True, sync_dist=False)
        self.log("val_mttbar_sample_mean_gt_1tev_frac", (sample_mean[valid] > 1000.0).float().mean(), prog_bar=False, on_epoch=True, sync_dist=False)
        self.log("val_mttbar_sample_mean_gt_1p5tev_frac", (sample_mean[valid] > 1500.0).float().mean(), prog_bar=False, on_epoch=True, sync_dist=False)
        self.log("val_mttbar_sample_mean_gt_2tev_frac", (sample_mean[valid] > 2000.0).float().mean(), prog_bar=False, on_epoch=True, sync_dist=False)
        self.log("val_mttbar_truth_gt_2tev_frac", (truth_mtt[valid] > 2000.0).float().mean(), prog_bar=False, on_epoch=True, sync_dist=False)
        self.log("val_mttbar_central_gt_2tev_frac", (central_mtt[valid] > 2000.0).float().mean(), prog_bar=False, on_epoch=True, sync_dist=False)
        self.log("val_mttbar_q50_gt_2tev_frac", (q50[valid] > 2000.0).float().mean(), prog_bar=False, on_epoch=True, sync_dist=False)
        tail = valid & (truth_mtt > 1000.0)
        tail_response = (q50[tail] / truth_mtt[tail]).mean() if tail.any() else torch.tensor(float("nan"), device=truth_mtt.device)
        logger.info(
            "Validation mttbar sample diagnostics: q50_response=%.6g sample_mean_response=%.6g pit_mean=%.6g coverage68=%.6g tail_gt_1TeV_response=%.6g n=%d samples=%d",
            float(metrics["val_mttbar_sample_q50_response_mean"].detach().cpu()),
            float(metrics["val_mttbar_sample_mean_response_mean"].detach().cpu()),
            float(metrics["val_mttbar_truth_pit_mean"].detach().cpu()),
            float(((truth_mtt[interval68_valid] >= q16[interval68_valid]) & (truth_mtt[interval68_valid] <= q84[interval68_valid])).float().mean().detach().cpu())
            if interval68_valid.any()
            else float("nan"),
            float(tail_response.detach().cpu()),
            int(valid.sum().detach().cpu()),
            int(sample_count),
        )

    def training_step(self, batch, batch_idx):
        start = time.perf_counter()
        if self.output_mode == "flow":
            loss, _, _ = self._shared_step_flow(batch, "train")
        else:
            loss, _, _ = self._shared_step_deterministic(batch, "train")
        elapsed = time.perf_counter() - start
        self._train_step_times.append(elapsed)
        log_every = self.log_every_n_steps
        if log_every > 0 and (batch_idx + 1) % log_every == 0:
            recent = self._train_step_times[-log_every:]
            avg_time = sum(recent) / len(recent)
            logger.info("Average train step time over last %d steps: %.4f s.", len(recent), avg_time)
            self.log("train_step_time_s", avg_time, prog_bar=False, on_step=True, on_epoch=False)
        return loss

    def validation_step(self, batch, batch_idx):
        if self.output_mode == "flow":
            _, preds, targets = self._shared_step_flow(batch, "val")
        else:
            _, preds, targets = self._shared_step_deterministic(batch, "val")
        if preds is None:
            return
        if "target_mean" in batch and "target_std" in batch:
            mean = batch["target_mean"].float()
            std = batch["target_std"].float()
            preds_unscaled = preds.detach() * std + mean
            targets_unscaled = targets.detach() * std + mean
        else:
            preds_unscaled = preds.detach()
            targets_unscaled = targets.detach()
        self._validation_preds.append(preds_unscaled.cpu())
        self._validation_targets.append(targets_unscaled.cpu())

    def test_step(self, batch, batch_idx):
        if self.output_mode == "flow":
            self._shared_step_flow(batch, "test")
        else:
            self._shared_step_deterministic(batch, "test")

    def on_validation_epoch_start(self):
        self._validation_preds = []
        self._validation_targets = []

    def on_validation_epoch_end(self):
        if not self._validation_preds or not self._validation_targets:
            return
        preds = torch.cat(self._validation_preds).float()
        targets = torch.cat(self._validation_targets).float()
        pred_phys = _training_to_physical(
            preds,
            self.target_parameterisation,
            eps=float(self.full_config.dataset.target.get("eps", 1.0e-6)),
            fixed_top_mass=self.fixed_top_mass,
        )
        truth_phys = _training_to_physical(
            targets,
            self.target_parameterisation,
            eps=float(self.full_config.dataset.target.get("eps", 1.0e-6)),
            fixed_top_mass=self.fixed_top_mass,
        )
        pred_mtt = _mttbar(pred_phys)
        truth_mtt = _mttbar(truth_phys)
        mask = torch.isfinite(pred_mtt) & torch.isfinite(truth_mtt) & (truth_mtt > 0)
        if not mask.any():
            logger.warning("Skipping validation mttbar metrics because no finite truth_mttbar > 0 entries were found.")
            return
        diff = pred_mtt[mask] - truth_mtt[mask]
        mae = diff.abs().mean()
        rmse = torch.sqrt(torch.mean(diff**2))
        response = (pred_mtt[mask] / truth_mtt[mask]).mean()
        self.log("val_mttbar_mae", mae, prog_bar=False, on_epoch=True, sync_dist=False)
        self.log("val_mttbar_rmse", rmse, prog_bar=False, on_epoch=True, sync_dist=False)
        self.log("val_mttbar_response_mean", response, prog_bar=False, on_epoch=True, sync_dist=False)
        logger.info(
            "Validation mttbar: mae=%.6g rmse=%.6g response_mean=%.6g n=%d",
            float(mae),
            float(rmse),
            float(response),
            int(mask.sum()),
        )

    def predict_deterministic(self, batch):
        """Return scaled 10D deterministic prediction."""
        if self.output_mode != "deterministic":
            raise RuntimeError("predict_deterministic is only valid for model.output_mode=deterministic.")
        return self.model(batch["tokens"], batch["type_ids"], batch["padding_mask"])

    def predict_aux_mttbar(self, batch) -> torch.Tensor | None:
        if self.aux_mttbar_head is None:
            return None
        raw_context = self._raw_context(batch)
        flow_context = self._flow_context_from_raw(raw_context)[0] if self.output_mode == "flow" else None
        aux_pred = self._aux_mttbar_prediction(raw_context, flow_context)
        if aux_pred is None:
            return None
        return self._aux_mttbar_to_physical(aux_pred)

    def predict_flow(self, batch, num_samples=None, central=None):
        """
        Return dict with pred_scaled_central, samples_scaled, and optional log_prob.
        """
        if self.output_mode != "flow":
            raise RuntimeError("predict_flow is only valid for model.output_mode=flow.")
        sample_count = int(num_samples or self.full_config.model.flow.get("predict_sample_count", 128))
        raw_context = self._raw_context(batch)
        context, _ = self._flow_context_from_raw(raw_context)
        if not torch.isfinite(context).all():
            raise ValueError("Flow prediction context contains non-finite values.")
        samples = self.flow.sample(
            sample_count,
            context,
            sample_chunk_size=int(self.full_config.model.flow.get("sample_chunk_size", 8192)),
            latent_clip=self.full_config.model.flow.get("latent_clip", 5.0),
        )
        pred_central = self._central_from_samples(samples, central=central, context=context)
        result = {
            "pred_scaled_central": pred_central,
            "samples_scaled": samples,
        }
        aux_pred = self._aux_mttbar_prediction(raw_context, context)
        if aux_pred is not None:
            result["pred_aux_mttbar"] = self._aux_mttbar_to_physical(aux_pred)
        if "targets" in batch:
            targets = batch["targets"].float()
            log_prob = self.flow.log_prob(targets, context)
            if not torch.isfinite(log_prob).all():
                logger.warning("Flow prediction log_prob contains non-finite values.")
            result["log_prob"] = log_prob
        return result

    def configure_optimizers(self):
        optimizer_name = str(self.config.get("optimizer", "adamw")).lower()
        lr = float(self.config.get("learning_rate", self.config.get("lr", 1.0e-4)))
        weight_decay = float(self.config.get("weight_decay", 0.0))
        if optimizer_name == "adamw":
            optimizer = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=weight_decay)
        elif optimizer_name == "adam":
            optimizer = torch.optim.Adam(self.parameters(), lr=lr, weight_decay=weight_decay)
        else:
            raise ValueError(f"Unsupported transformer optimizer: {optimizer_name}")

        scheduler_cfg = self.config.get("lr_scheduler", None)
        if scheduler_cfg is None or not bool(scheduler_cfg.get("enabled", False)):
            return optimizer

        scheduler_method = str(scheduler_cfg.get("method", "reduce_on_plateau")).lower()
        scheduler_method = scheduler_method.replace("torch.optim.lr_scheduler.", "")
        if scheduler_method not in {"reduce_on_plateau", "reducelronplateau"}:
            raise ValueError(f"Unsupported transformer LR scheduler: {scheduler_method}")

        monitor = str(scheduler_cfg.get("monitor", self.config.get("monitor_metric", "val_loss")))
        mode = str(scheduler_cfg.get("mode", self.config.get("monitor_mode", "min")))
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode=mode,
            factor=float(scheduler_cfg.get("factor", 0.8)),
            patience=int(scheduler_cfg.get("patience", 8)),
            min_lr=float(scheduler_cfg.get("min_lr", 1.0e-6)),
            threshold=float(scheduler_cfg.get("threshold", 1.0e-4)),
        )
        logger.info(
            "Configured ReduceLROnPlateau: monitor=%s mode=%s factor=%s patience=%s min_lr=%s threshold=%s.",
            monitor,
            mode,
            float(scheduler_cfg.get("factor", 0.8)),
            int(scheduler_cfg.get("patience", 8)),
            float(scheduler_cfg.get("min_lr", 1.0e-6)),
            float(scheduler_cfg.get("threshold", 1.0e-4)),
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": monitor,
                "interval": "epoch",
                "frequency": 1,
                "strict": True,
            },
        }
