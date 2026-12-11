# SPDX-License-Identifier: Apache-2.0
"""Independent V2 Muon-5Sym optimizer reference with deterministic AdamW fallback groups."""
from __future__ import annotations

import math
from typing import Iterable, Optional

import torch
from torch import Tensor
from torch.optim import Optimizer


def orthogonalize_newton_schulz_5sym(matrix: Tensor) -> Tensor:
    """Five-step Newton-Schulz orthogonalization of a 2-D update matrix.

    The shorter matrix dimension is placed in rows before iteration. Computation
    uses float32 and returns the original orientation and dtype. This is a
    research reference; convergence and accelerator throughput must be
    evaluated for each shape/dtype used by a training configuration.
    """
    if not isinstance(matrix, Tensor) or matrix.ndim != 2:
        raise ValueError("matrix must be a rank-2 tensor")
    if not torch.is_floating_point(matrix):
        raise TypeError("matrix must be floating point")
    if not bool(torch.isfinite(matrix).all()):
        raise ValueError("matrix contains NaN or Inf")

    original_dtype = matrix.dtype
    x = matrix.detach().float()
    rows, columns = x.shape
    transposed = rows > columns
    if transposed:
        x = x.transpose(0, 1)
    norm = torch.linalg.vector_norm(x)
    x = x / (norm + 1e-7)

    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(5):
        gram = x @ x.transpose(0, 1)
        gram_squared = gram @ gram
        x = a * x + (b * gram + c * gram_squared) @ x

    if transposed:
        x = x.transpose(0, 1)
    return x.to(dtype=original_dtype)


def _finite_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _positive(value: object, name: str) -> float:
    result = _finite_number(value, name)
    if result <= 0.0:
        raise ValueError(f"{name} must be positive")
    return result


def _nonnegative(value: object, name: str) -> float:
    result = _finite_number(value, name)
    if result < 0.0:
        raise ValueError(f"{name} cannot be negative")
    return result


class Muon5Sym(Optimizer):
    """Muon updates for eligible matrices and AdamW for remaining parameters.

    Automatic classification:
      - Muon: rank-2, min(shape) >= 2, and not marked _is_embedding.
      - AdamW: vectors/scalars, embeddings, other ranks, and excluded tensors.

    When explicit param groups are supplied, each group must state kind='muon'
    or kind='adamw'. Explicit groups are validated, not silently reclassified.
    Duplicate parameter membership is always rejected.
    """

    def __init__(
        self,
        params: Iterable[Tensor] | Iterable[dict],
        *,
        lr: float = 1e-3,
        momentum: float = 0.95,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        muon_lr: Optional[float] = None,
        adamw_lr: Optional[float] = None,
        muon_weight_decay: Optional[float] = None,
        adamw_weight_decay: Optional[float] = None,
    ) -> None:
        default_lr = _positive(lr, "lr")
        mu = _finite_number(momentum, "momentum")
        if not 0.0 <= mu < 1.0:
            raise ValueError("momentum must be in [0, 1)")
        if (
            not isinstance(betas, tuple) or len(betas) != 2
        ):
            raise TypeError("betas must be a pair")
        beta1 = _finite_number(betas[0], "betas[0]")
        beta2 = _finite_number(betas[1], "betas[1]")
        if not 0.0 <= beta1 < 1.0 or not 0.0 <= beta2 < 1.0:
            raise ValueError("AdamW betas must be in [0, 1)")
        epsilon = _positive(eps, "eps")
        default_wd = _nonnegative(weight_decay, "weight_decay")
        muon_lr_value = default_lr if muon_lr is None else _positive(muon_lr, "muon_lr")
        adamw_lr_value = default_lr if adamw_lr is None else _positive(adamw_lr, "adamw_lr")
        muon_wd_value = default_wd if muon_weight_decay is None else _nonnegative(
            muon_weight_decay, "muon_weight_decay"
        )
        adamw_wd_value = default_wd if adamw_weight_decay is None else _nonnegative(
            adamw_weight_decay, "adamw_weight_decay"
        )

        items = list(params)
        if not items:
            raise ValueError("params must be a non-empty iterable")

        explicit_groups = isinstance(items[0], dict)
        if explicit_groups and not all(isinstance(item, dict) for item in items):
            raise TypeError("params cannot mix parameter tensors and explicit group dictionaries")

        seen: set[int] = set()
        groups: list[dict] = []

        def validate_parameters(values, kind: str) -> list[Tensor]:
            if kind not in ("muon", "adamw"):
                raise ValueError("parameter group kind must be 'muon' or 'adamw'")
            selected = list(values)
            if not selected:
                raise ValueError(f"{kind} parameter group cannot be empty")
            for parameter in selected:
                if not isinstance(parameter, Tensor) or not isinstance(parameter, torch.nn.Parameter):
                    raise TypeError("optimizer parameters must be torch.nn.Parameter instances")
                if id(parameter) in seen:
                    raise ValueError("a parameter appears in more than one optimizer group")
                seen.add(id(parameter))
                if not torch.is_floating_point(parameter):
                    raise TypeError("Muon5Sym parameters must be floating point")
                if kind == "muon":
                    if parameter.ndim != 2 or min(parameter.shape) < 2:
                        raise ValueError("Muon groups accept only rank-2 parameters with min(shape) >= 2")
                    if bool(getattr(parameter, "_is_embedding", False)):
                        raise ValueError("embedding parameters cannot be assigned to a Muon group")
            return selected

        if explicit_groups:
            for index, spec in enumerate(items):
                if "kind" not in spec:
                    raise ValueError(f"explicit parameter group {index} must declare kind")
                kind = spec["kind"]
                if not isinstance(kind, str):
                    raise TypeError("explicit parameter group kind must be a string")
                group_params = validate_parameters(spec.get("params", ()), kind)
                group_lr_default = muon_lr_value if kind == "muon" else adamw_lr_value
                group_wd_default = muon_wd_value if kind == "muon" else adamw_wd_value
                group_lr = _positive(spec.get("lr", group_lr_default), "group lr")
                group_wd = _nonnegative(
                    spec.get("weight_decay", group_wd_default), "group weight_decay"
                )
                group_mu = _finite_number(spec.get("momentum", mu), "group momentum")
                if not 0.0 <= group_mu < 1.0:
                    raise ValueError("group momentum must be in [0, 1)")
                group_betas = spec.get("betas", (beta1, beta2))
                if (
                    not isinstance(group_betas, tuple) or len(group_betas) != 2
                    or any(not 0.0 <= _finite_number(v, "group beta") < 1.0 for v in group_betas)
                ):
                    raise ValueError("group betas must be a pair in [0, 1)")
                group_eps = _positive(spec.get("eps", epsilon), "group eps")
                retained = {
                    key: value for key, value in spec.items()
                    if key not in ("params", "kind", "lr", "weight_decay", "momentum", "betas", "eps")
                }
                groups.append({
                    **retained,
                    "params": group_params,
                    "kind": kind,
                    "lr": group_lr,
                    "weight_decay": group_wd,
                    "original_weight_decay": group_wd,
                    "momentum": group_mu,
                    "betas": tuple(float(v) for v in group_betas),
                    "eps": group_eps,
                })
        else:
            muon_params, adamw_params = [], []
            for parameter in items:
                if not isinstance(parameter, torch.nn.Parameter):
                    raise TypeError("params must contain torch.nn.Parameter instances")
                if id(parameter) in seen:
                    raise ValueError("a parameter appears more than once")
                seen.add(id(parameter))
                if not torch.is_floating_point(parameter):
                    raise TypeError("Muon5Sym parameters must be floating point")
                eligible = (
                    parameter.ndim == 2
                    and min(parameter.shape) >= 2
                    and not bool(getattr(parameter, "_is_embedding", False))
                )
                (muon_params if eligible else adamw_params).append(parameter)
            if muon_params:
                groups.append({
                    "params": muon_params,
                    "kind": "muon",
                    "lr": muon_lr_value,
                    "weight_decay": muon_wd_value,
                    "original_weight_decay": muon_wd_value,
                    "momentum": mu,
                    "betas": (beta1, beta2),
                    "eps": epsilon,
                })
            if adamw_params:
                groups.append({
                    "params": adamw_params,
                    "kind": "adamw",
                    "lr": adamw_lr_value,
                    "weight_decay": adamw_wd_value,
                    "original_weight_decay": adamw_wd_value,
                    "momentum": mu,
                    "betas": (beta1, beta2),
                    "eps": epsilon,
                })

        defaults = {
            "kind": "adamw",
            "lr": default_lr,
            "weight_decay": default_wd,
            "momentum": mu,
            "betas": (beta1, beta2),
            "eps": epsilon,
        }
        super().__init__(groups, defaults)
        self._cooldown_active = False

    @torch.no_grad()
    def step(self, closure=None):
        """Perform one Muon or AdamW update for every parameter group."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            kind = group["kind"]
            lr = float(group["lr"])
            weight_decay = 0.0 if self._cooldown_active else float(group["weight_decay"])

            for parameter in group["params"]:
                gradient = parameter.grad
                if gradient is None:
                    continue
                if gradient.is_sparse:
                    raise RuntimeError("Muon5Sym does not support sparse gradients")
                if not bool(torch.isfinite(gradient).all()):
                    raise FloatingPointError("gradient contains NaN or Inf")

                parameter_f32 = parameter.detach().float()
                gradient_f32 = gradient.detach().float()

                if kind == "muon":
                    state = self.state[parameter]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(parameter_f32)
                    momentum_buffer = state["momentum_buffer"]
                    momentum_buffer.mul_(float(group["momentum"])).add_(gradient_f32)
                    nesterov_gradient = (
                        gradient_f32 + float(group["momentum"]) * momentum_buffer
                    )
                    orthogonal = orthogonalize_newton_schulz_5sym(nesterov_gradient)
                    rows, columns = parameter.shape
                    aspect_scale = math.sqrt(max(1.0, rows / columns))
                    if weight_decay:
                        parameter_f32.mul_(1.0 - lr * weight_decay)
                    parameter_f32.add_(
                        orthogonal.float(),
                        alpha=-lr * aspect_scale,
                    )
                    parameter.copy_(parameter_f32.to(dtype=parameter.dtype))
                elif kind == "adamw":
                    state = self.state[parameter]
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(parameter_f32)
                        state["exp_avg_sq"] = torch.zeros_like(parameter_f32)
                    state["step"] += 1
                    beta1, beta2 = group["betas"]
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]
                    exp_avg.mul_(beta1).add_(gradient_f32, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(
                        gradient_f32, gradient_f32, value=1.0 - beta2
                    )
                    if weight_decay:
                        parameter_f32.mul_(1.0 - lr * weight_decay)
                    bias_correction1 = 1.0 - beta1 ** state["step"]
                    bias_correction2 = 1.0 - beta2 ** state["step"]
                    denominator = (
                        exp_avg_sq.sqrt() / math.sqrt(bias_correction2)
                    ).add_(float(group["eps"]))
                    parameter_f32.addcdiv_(
                        exp_avg,
                        denominator,
                        value=-lr / bias_correction1,
                    )
                    parameter.copy_(parameter_f32.to(dtype=parameter.dtype))
                else:
                    raise RuntimeError(f"unknown parameter group kind: {kind!r}")
        return loss

    def set_cooldown_stage(self, active: bool = True) -> None:
        """Disable weight decay while active and restore original per-group values."""
        if not isinstance(active, bool):
            raise TypeError("active must be boolean")
        self._cooldown_active = active
        for group in self.param_groups:
            if "original_weight_decay" not in group:
                raise RuntimeError("optimizer group is missing original_weight_decay metadata")
            group["weight_decay"] = (
                0.0 if active else float(group["original_weight_decay"])
            )

    def state_dict(self):
        result = super().state_dict()
        result["_muon_5sym"] = {
            "version": 1,
            "cooldown_active": self._cooldown_active,
        }
        return result

    def load_state_dict(self, state_dict):
        payload = dict(state_dict)
        metadata = payload.pop("_muon_5sym", {"version": 1, "cooldown_active": False})
        if not isinstance(metadata, dict) or metadata.get("version") != 1:
            raise ValueError("unsupported Muon5Sym optimizer metadata")
        cooldown = metadata.get("cooldown_active")
        if not isinstance(cooldown, bool):
            raise ValueError("cooldown_active metadata must be boolean")
        super().load_state_dict(payload)
        self._cooldown_active = cooldown
        for group in self.param_groups:
            original = group.get("original_weight_decay")
            if original is None:
                raise ValueError("optimizer group lacks original_weight_decay")
            group["weight_decay"] = 0.0 if cooldown else float(original)


__all__ = ["Muon5Sym", "orthogonalize_newton_schulz_5sym"]
