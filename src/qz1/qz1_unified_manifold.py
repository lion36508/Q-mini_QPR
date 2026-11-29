# SPDX-License-Identifier: Apache-2.0
"""QZ1-CGCM: unified Contact-Gauge Cognitive Manifold over the QZ1 v4 core.

This module composes the repository's existing QMiniLDLV4, Cayley-Delta
memory, exact ALU runtime, neuromodulation, dendritic, planner, Kuramoto,
cellular-sheaf, contact-flow, SWR replay and Fisher consolidation components.
The original QMiniLDLV4 model and checkpoint path remain unchanged.

All manifold operations are token-local or causal recurrent operations.
SWR/Fisher are explicit training-time tools and are never run in forward().
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from fractions import Fraction
from dataclasses import asdict, dataclass
from typing import Callable, Optional, Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .cognitive import CognitiveControlOutput
from .cognitive_energy import CognitiveEnergyOutput, UnifiedCognitiveEnergy
from .cognitive_training import CognitiveLossOutput, CognitiveTargets, compute_cognitive_loss
from .conflict_monitor import ACCConflictMonitor
from .dendritic import DendriticOutput, TwoCompartmentPyramidalDendrite
from .kuramoto_binding import KuramotoPhaseBinding, PhaseBindingOutput
from .means_ends_planner import BidirectionalMeansEndsPlanner
from .neuromodulation import NeuromodulatorOutput, NeuromodulatorState, TriNeuromodulatoryGainSystem
from .runtime import QMiniLDLV4Runtime, RuntimeStep
from .scratchpad import ExecutionResult
from .sheaf_consistency import CellularSheafConsistency, SheafDiffusionOutput
from .swr_replay import FisherCommitResult, FisherSleepConsolidator, HippocampalReverseSWRReplay, ReverseReplayBatch
from .torch_memory import BlockCayleyDeltaMemory
from .v4 import QMiniLDLV4, QMiniLDLV4Config


@dataclass(frozen=True)
class QZ1CGCMConfig:
    """Configuration for CGCM; base carries the exact QZ1-v4 model dimensions."""

    base: QMiniLDLV4Config
    multipole_count: int = 4
    lambda_min: float = 0.01
    lambda_max: float = 0.8
    gamma_min: float = 0.05
    gamma_max: float = 0.95
    contact_steps: int = 3
    contact_step_size: float = 0.04
    contact_gamma_init: float = 0.15
    sleep_capacity: int = 128
    max_integer_bits: int = 256
    topology_diffusion_steps: int = 1
    cognitive_energy_weight: float = 0.001

    def __post_init__(self) -> None:
        if not isinstance(self.base, QMiniLDLV4Config):
            raise TypeError("base must be a QMiniLDLV4Config")
        for value, name in (
            (self.multipole_count, "multipole_count"),
            (self.contact_steps, "contact_steps"),
            (self.sleep_capacity, "sleep_capacity"),
            (self.max_integer_bits, "max_integer_bits"),
            (self.topology_diffusion_steps, "topology_diffusion_steps"),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
        if not 1 <= self.multipole_count <= 32:
            raise ValueError("multipole_count must be in [1, 32]")
        if not 1 <= self.contact_steps <= 32:
            raise ValueError("contact_steps must be in [1, 32]")
        if not 1 <= self.sleep_capacity <= 128:
            raise ValueError("sleep_capacity must be in [1, 128]")
        if not 1 <= self.max_integer_bits <= 4096:
            raise ValueError("max_integer_bits must be in [1, 4096]")
        if not 0 <= self.topology_diffusion_steps <= 32:
            raise ValueError("topology_diffusion_steps must be in [0, 32]")
        for value, name in (
            (self.lambda_min, "lambda_min"), (self.lambda_max, "lambda_max"),
            (self.gamma_min, "gamma_min"), (self.gamma_max, "gamma_max"),
            (self.contact_step_size, "contact_step_size"),
            (self.contact_gamma_init, "contact_gamma_init"),
            (self.cognitive_energy_weight, "cognitive_energy_weight"),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be numeric")
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        if not 1e-6 <= self.lambda_min <= self.lambda_max <= 20.0:
            raise ValueError("require 1e-6 <= lambda_min <= lambda_max <= 20")
        if not 0.0 < self.gamma_min < self.gamma_max < 1.0:
            raise ValueError("require 0 < gamma_min < gamma_max < 1")
        if not 0.0 < self.contact_step_size <= 0.1:
            raise ValueError("contact_step_size must be in (0, 0.1]")
        if self.cognitive_energy_weight < 0.0:
            raise ValueError("cognitive_energy_weight must be non-negative")
        if not 0.0 < self.contact_gamma_init < 2.0:
            raise ValueError("contact_gamma_init must be in (0, 2)")


@dataclass(frozen=True)
class CayleyMultiPoleOutput:
    output: Tensor
    states: tuple[Tensor, ...]
    rates: Tensor
    mixture_weights: Tensor
    gamma: Tensor


class CayleyMultiPoleMemory(nn.Module):
    """Log-grid mixture of independent Cayley-Delta recurrent poles.

    For a log-spaced rate grid, the quadrature weights are proportional to
    lambda**gamma because d(lambda)=lambda*d(log(lambda)).
    """

    def __init__(
        self,
        model_dim: int,
        num_heads: int,
        key_dim: int,
        value_dim: int,
        *,
        num_poles: int = 4,
        lambda_min: float = 0.01,
        lambda_max: float = 0.8,
        gamma_min: float = 0.05,
        gamma_max: float = 0.95,
        omega_max: float = 4.0,
        alpha_fraction: float = 0.95,
        debug_checks: bool = False,
    ) -> None:
        super().__init__()
        dimensions = (model_dim, num_heads, key_dim, value_dim, num_poles)
        if any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in dimensions):
            raise ValueError("model dimensions and num_poles must be positive integers")
        if num_poles > 32:
            raise ValueError("num_poles is bounded to at most 32")
        if not 1e-6 <= lambda_min <= lambda_max <= 20.0:
            raise ValueError("require 1e-6 <= lambda_min <= lambda_max <= 20")
        if not 0.0 < gamma_min < gamma_max < 1.0:
            raise ValueError("require 0 < gamma_min < gamma_max < 1")
        if not 0.0 < alpha_fraction < 1.0:
            raise ValueError("alpha_fraction must be in (0, 1)")
        if not math.isfinite(float(omega_max)) or omega_max <= 0:
            raise ValueError("omega_max must be finite and positive")

        self.model_dim = model_dim
        self.num_heads = num_heads
        self.key_dim = key_dim
        self.value_dim = value_dim
        self.num_poles = num_poles
        self.gamma_min = float(gamma_min)
        self.gamma_max = float(gamma_max)
        self.input_norm = nn.LayerNorm(model_dim)
        self.query_projection = nn.Linear(model_dim, num_heads * key_dim, bias=False)
        self.key_projection = nn.Linear(model_dim, num_heads * key_dim, bias=False)
        self.value_projection = nn.Linear(model_dim, num_heads * value_dim, bias=False)
        self.gamma_projection = nn.Linear(model_dim, 1)
        self.output_projection = nn.Linear(num_heads * value_dim, model_dim, bias=False)

        if num_poles == 1:
            rates = [math.sqrt(lambda_min * lambda_max)]
        else:
            rates = torch.logspace(
                math.log10(lambda_min), math.log10(lambda_max),
                steps=num_poles, dtype=torch.float32,
            ).tolist()
        self.register_buffer("rates", torch.tensor(rates, dtype=torch.float32))
        self.register_buffer("log_rates", torch.log(torch.tensor(rates, dtype=torch.float32)))
        self.pole_memories = nn.ModuleList([
            BlockCayleyDeltaMemory(
                num_heads, key_dim, value_dim,
                alpha_max=math.exp(-float(rate)),
                alpha_init=math.exp(-float(rate)) * alpha_fraction,
                omega_max=omega_max,
                debug_checks=debug_checks,
            )
            for rate in rates
        ])

    def forward(
        self,
        hidden: Tensor,
        *,
        initial_states: Optional[Sequence[Optional[Tensor]]] = None,
        return_state: bool = False,
        valid_mask: Optional[Tensor] = None,
        alpha_modulation: Optional[Tensor] = None,
        beta_modulation: Optional[Tensor] = None,
    ):
        if not isinstance(hidden, Tensor) or hidden.ndim != 3 or hidden.shape[-1] != self.model_dim:
            raise ValueError(f"hidden must have shape [batch, time, {self.model_dim}]")
        if not torch.is_floating_point(hidden):
            raise TypeError("hidden must be floating point")
        if hidden.device != self.input_norm.weight.device:
            raise ValueError("hidden and multipole parameters must share a device")
        if not bool(torch.isfinite(hidden).all()):
            raise ValueError("hidden contains NaN or Inf")
        batch, time, _ = hidden.shape
        if valid_mask is not None:
            if not isinstance(valid_mask, Tensor) or tuple(valid_mask.shape) != (batch, time):
                raise ValueError(f"valid_mask must have shape {(batch, time)}")
            if valid_mask.dtype != torch.bool or valid_mask.device != hidden.device:
                raise TypeError("valid_mask must be boolean and share hidden device")
        if initial_states is None:
            states_in: tuple[Optional[Tensor], ...] = (None,) * self.num_poles
        else:
            if not isinstance(initial_states, Sequence) or len(initial_states) != self.num_poles:
                raise ValueError(f"initial_states must contain {self.num_poles} pole states")
            states_in = tuple(initial_states)
            expected = (batch, self.num_heads, self.value_dim, self.key_dim)
            for index, state in enumerate(states_in):
                if state is not None and (
                    not isinstance(state, Tensor) or tuple(state.shape) != expected
                    or state.device != hidden.device or not torch.is_floating_point(state)
                ):
                    raise ValueError(f"initial_states[{index}] must be a floating tensor with shape {expected}")
                if not bool(torch.isfinite(state).all()):
                    raise ValueError(f"initial_states[{index}] contains NaN or Inf")

        if (alpha_modulation is None) != (beta_modulation is None):
            raise ValueError("alpha_modulation and beta_modulation must be supplied together")
        if alpha_modulation is not None:
            expected_modulation = (batch, time, self.num_poles, self.num_heads)
            for modulation, name in (
                (alpha_modulation, "alpha_modulation"),
                (beta_modulation, "beta_modulation"),
            ):
                if not isinstance(modulation, Tensor) or tuple(modulation.shape) != expected_modulation:
                    raise ValueError(f"{name} must have shape {expected_modulation}")
                if modulation.device != hidden.device or not torch.is_floating_point(modulation):
                    raise ValueError(f"{name} must be floating point and share hidden device")
                if not bool(torch.isfinite(modulation).all()):
                    raise ValueError(f"{name} contains NaN or Inf")

        normalized = self.input_norm(hidden)
        query = self.query_projection(normalized).reshape(batch, time, self.num_heads, self.key_dim)
        key = self.key_projection(normalized).reshape(batch, time, self.num_heads, self.key_dim)
        value = torch.tanh(
            self.value_projection(normalized).reshape(batch, time, self.num_heads, self.value_dim)
        )
        gamma = self.gamma_min + (
            self.gamma_max - self.gamma_min
        ) * torch.sigmoid(self.gamma_projection(normalized).squeeze(-1))
        log_rates = self.log_rates.to(device=hidden.device, dtype=torch.float32)
        mixture = torch.softmax(gamma.float().unsqueeze(-1) * log_rates, dim=-1)

        alpha_scale = None
        beta_shift = None
        if alpha_modulation is not None:
            alpha_max = torch.exp(-self.rates.to(
                device=hidden.device, dtype=torch.float32
            )).view(1, 1, self.num_poles, 1)
            if not bool(((alpha_modulation >= 0.0) & (alpha_modulation <= alpha_max)).all()):
                raise ValueError("alpha_modulation must be in [0, each pole's exp(-lambda)]")
            if not bool(((beta_modulation >= 0.0) & (beta_modulation <= 2.0)).all()):
                raise ValueError("beta_modulation must be in [0, 2]")
            alpha_scale = alpha_modulation.float() / alpha_max
            beta_shift = beta_modulation.float() - 1.0

        pole_reads, state_out = [], []
        for pole_index, (memory, initial_state) in enumerate(zip(self.pole_memories, states_in)):
            read, final_state = memory(
                query, key, value,
                initial_state=initial_state,
                return_state=True,
                valid_mask=valid_mask,
                alpha_scale=None if alpha_scale is None else alpha_scale[:, :, pole_index, :],
                beta_shift=None if beta_shift is None else beta_shift[:, :, pole_index, :],
            )
            pole_reads.append(read)
            state_out.append(final_state)
        stacked = torch.stack(pole_reads, dim=2)
        fused = torch.einsum(
            "btp,btphv->bthv", mixture.to(dtype=stacked.dtype), stacked
        ).reshape(batch, time, self.num_heads * self.value_dim)
        output = self.output_projection(fused)
        if not return_state:
            return output
        return CayleyMultiPoleOutput(output, tuple(state_out), self.rates, mixture, gamma)


@dataclass(frozen=True)
class ContactGaugeOutput:
    state: Tensor
    momentum: Tensor
    action: Tensor
    energy_before: Tensor
    energy_after: Tensor
    damping: Tensor


class ContactGaugeRefiner(nn.Module):
    """RK4 contact flow for H(q,p,S)=0.5||p||²+0.5||q-goal||²+gamma*S.

    Damping is parameterized in the bounded interval (0, 2), keeping the
    explicit integrator stable under training rather than allowing softplus
    damping to grow without limit.

    Its equations are qdot=p, pdot=-(q-goal)-gamma*p, and
    Sdot=0.5||p||²-0.5||q-goal||²-gamma*S. The scalar potential and its
    gradient are explicit; damping remains trainable through autograd.
    """

    def __init__(
        self,
        model_dim: int,
        *,
        steps: int = 3,
        step_size: float = 0.04,
        gamma_init: float = 0.15,
    ) -> None:
        super().__init__()
        if isinstance(model_dim, bool) or not isinstance(model_dim, int) or model_dim <= 0:
            raise ValueError("model_dim must be a positive integer")
        if isinstance(steps, bool) or not isinstance(steps, int) or not 1 <= steps <= 32:
            raise ValueError("steps must be in [1, 32]")
        if not math.isfinite(float(step_size)) or not 0.0 < step_size <= 0.1:
            raise ValueError("step_size must be in (0, 0.1]")
        if not math.isfinite(float(gamma_init)) or not 0.0 < gamma_init < 2.0:
            raise ValueError("gamma_init must be finite and in (0, 2)")
        self.model_dim = model_dim
        self.steps = steps
        self.step_size = float(step_size)
        self.gamma_max = 2.0
        probability = float(gamma_init) / self.gamma_max
        self.gamma_raw = nn.Parameter(torch.tensor(math.log(probability / (1.0 - probability))))
        self.initial_velocity = nn.Linear(2 * model_dim, model_dim, bias=False)
        nn.init.zeros_(self.initial_velocity.weight)

    @property
    def damping(self) -> Tensor:
        return self.gamma_max * torch.sigmoid(self.gamma_raw)

    def _derivative(self, q: Tensor, p: Tensor, action: Tensor, goal: Tensor, gamma: Tensor):
        displacement = q - goal
        kinetic = 0.5 * p.square().sum(dim=-1, keepdim=True)
        potential = 0.5 * displacement.square().sum(dim=-1, keepdim=True)
        return p, -displacement - gamma * p, kinetic - potential - gamma * action

    def _energy(self, q: Tensor, p: Tensor, goal: Tensor) -> Tensor:
        return 0.5 * (p.square().sum(dim=-1) + (q - goal).square().sum(dim=-1))

    def forward(self, state: Tensor, goal: Tensor) -> ContactGaugeOutput:
        if not isinstance(state, Tensor) or state.ndim < 2 or state.shape[-1] != self.model_dim:
            raise ValueError(f"state must have shape [..., {self.model_dim}]")
        if not isinstance(goal, Tensor) or goal.shape != state.shape:
            raise ValueError("goal must have the same shape as state")
        if not torch.is_floating_point(state) or not torch.is_floating_point(goal):
            raise TypeError("state and goal must be floating point")
        if state.device != goal.device or state.device != self.gamma_raw.device:
            raise ValueError("state, goal and parameters must share a device")
        if not bool(torch.isfinite(state).all() and torch.isfinite(goal).all()):
            raise ValueError("state and goal must be finite")

        dtype = torch.float64 if state.dtype == torch.float64 else torch.float32
        q, target = state.to(dtype), goal.to(dtype)
        velocity_input = torch.cat((q, target), dim=-1)
        p = 0.1 * (target - q) + 0.01 * F.linear(
            velocity_input, self.initial_velocity.weight.to(dtype=dtype), None
        )
        action = torch.zeros((*q.shape[:-1], 1), device=q.device, dtype=dtype)
        gamma = self.damping.to(dtype=dtype)
        energy_before = self._energy(q, p, target) + gamma * action.squeeze(-1)
        h = self.step_size
        for _ in range(self.steps):
            k1q, k1p, k1s = self._derivative(q, p, action, target, gamma)
            k2q, k2p, k2s = self._derivative(
                q + 0.5*h*k1q, p + 0.5*h*k1p, action + 0.5*h*k1s, target, gamma
            )
            k3q, k3p, k3s = self._derivative(
                q + 0.5*h*k2q, p + 0.5*h*k2p, action + 0.5*h*k2s, target, gamma
            )
            k4q, k4p, k4s = self._derivative(
                q + h*k3q, p + h*k3p, action + h*k3s, target, gamma
            )
            q = q + (h / 6.0) * (k1q + 2*k2q + 2*k3q + k4q)
            p = p + (h / 6.0) * (k1p + 2*k2p + 2*k3p + k4p)
            action = action + (h / 6.0) * (k1s + 2*k2s + 2*k3s + k4s)
        contact_action = action.squeeze(-1)
        energy_after = self._energy(q, p, target) + gamma * contact_action
        return ContactGaugeOutput(
            q.to(state.dtype), p.to(state.dtype), contact_action,
            energy_before, energy_after, gamma,
        )


@dataclass(frozen=True)
class CGCMNeuromodulationSequence:
    acetylcholine: Tensor
    norepinephrine: Tensor
    dopamine: Tensor
    alpha_effective: Tensor
    beta_effective: Tensor
    plasticity_gain: Tensor
    contraction_bound: Tensor
    final_state: NeuromodulatorState
    final_previous_uncertainty: Tensor


@dataclass(frozen=True)
class QZ1ExactInjectionOutput:
    hidden: Tensor
    base_states: tuple[Tensor, ...]
    power_law_states: Optional[tuple[Tensor, ...]]
    multipole_states: tuple[Tensor, ...]


@dataclass(frozen=True)
class SleepConsolidationReport:
    result: FisherCommitResult
    accepted: bool
    attempts: int
    anchor_loss_before: Optional[float]
    anchor_loss_after: Optional[float]


@dataclass(frozen=True)
class QZ1UnifiedManifoldOutput:
    logits: Tensor
    loss: Optional[Tensor]
    joint_loss: Optional[Tensor]
    states: Optional[tuple[Tensor, ...]]
    power_law_states: Optional[tuple[Tensor, ...]]
    multipole_states: Optional[tuple[Tensor, ...]]
    hidden_states: Tensor
    control: CognitiveControlOutput
    cognitive_loss: Optional[CognitiveLossOutput]
    cognitive_energy: CognitiveEnergyOutput
    planner_state: Tensor
    bridge_energy: Tensor
    dendritic: DendriticOutput
    phase_binding: PhaseBindingOutput
    sheaf_energy: Tensor
    sheaf_energy_history: Tensor
    phase_edge_gates: Tensor
    contact: ContactGaugeOutput
    neuromodulation: CGCMNeuromodulationSequence
    conflict_energy: Tensor


class QZ1UnifiedManifoldLM(nn.Module):
    """Unified QZ1-CGCM language model composed around the existing QMiniLDLV4."""

    checkpoint_format = "qz1-cgcm-unified-v1"

    def __init__(self, config: QZ1CGCMConfig) -> None:
        super().__init__()
        if not isinstance(config, QZ1CGCMConfig):
            raise TypeError("config must be a QZ1CGCMConfig")
        self.config = config
        base = config.base
        self.base = QMiniLDLV4(base)
        # ExactScratchpad also returns booleans for comparisons and logic.
        # Keep their type distinct from integer 0/1 in the neural feature bridge.
        self.boolean_embedding = nn.Embedding(2, base.model_dim)
        self.cayley_multipole = CayleyMultiPoleMemory(
            base.model_dim, base.num_heads, base.key_dim, base.value_dim,
            num_poles=config.multipole_count,
            lambda_min=config.lambda_min,
            lambda_max=config.lambda_max,
            gamma_min=config.gamma_min,
            gamma_max=config.gamma_max,
            omega_max=base.omega_max,
            debug_checks=base.debug_checks,
        )
        self.planner = BidirectionalMeansEndsPlanner(base.model_dim, latent_steps=3)
        dendrite_width = 2 * base.model_dim
        self.dendrite = TwoCompartmentPyramidalDendrite(
            input_dim=base.model_dim,
            context_dim=base.model_dim,
            hidden_dim=dendrite_width,
            output_dim=base.model_dim,
            top_k=max(1, dendrite_width // 4),
            debug_checks=base.debug_checks,
        )
        self.phase_projection = nn.Linear(base.model_dim, 1)
        self.phase_binding = KuramotoPhaseBinding(base.model_dim, max_items=4)
        self.sheaf = CellularSheafConsistency(
            num_nodes=4,
            state_dim=base.model_dim,
            edge_dim=base.model_dim,
            edges=((0, 1), (1, 2), (2, 3), (3, 0), (0, 2)),
        )
        # Use a topology-only step bound, not the max degree of the flattened
        # token batch. A data-dependent batch-wide step would couple future
        # tokens to earlier per-token sheaf states.
        edge_degree = torch.bincount(
            self.sheaf.edges.reshape(-1), minlength=self.sheaf.num_nodes
        ).max().item()
        self.sheaf_step_size = 1.0 / (2.0 * float(edge_degree))
        self.topology_projection = nn.Linear(base.model_dim, base.model_dim, bias=False)
        self.contact = ContactGaugeRefiner(
            base.model_dim,
            steps=config.contact_steps,
            step_size=config.contact_step_size,
            gamma_init=config.contact_gamma_init,
        )
        self.neuromodulator = TriNeuromodulatoryGainSystem(base.model_dim)
        self.neuromod_projection = nn.Linear(base.model_dim, base.model_dim, bias=False)
        self.conflict_monitor = ACCConflictMonitor()
        self.cognitive_energy = UnifiedCognitiveEnergy()
        self.multipole_residual_scale = nn.Parameter(torch.tensor(0.1))
        self.dendritic_residual_scale = nn.Parameter(torch.tensor(0.1))
        self.topology_residual_scale = nn.Parameter(torch.tensor(0.1))
        self.contact_residual_scale = nn.Parameter(torch.tensor(0.1))
        self.contact_action_projection = nn.Linear(1, base.model_dim, bias=False)
        self.contact_action_residual_scale = nn.Parameter(torch.tensor(0.05))

        # Exact ALU execution is outside the differentiable neural graph.
        self.runtime = QMiniLDLV4Runtime(
            register_count=base.register_count,
            max_integer_bits=config.max_integer_bits,
        )
        # Replay and Fisher consolidation are explicit training-time facilities.
        self.sleep_replay = HippocampalReverseSWRReplay(capacity=config.sleep_capacity)
        self._fisher_consolidator: Optional[FisherSleepConsolidator] = None

    @property
    def vocab_size(self) -> int:
        return self.config.base.vocab_size

    @property
    def model_dim(self) -> int:
        return self.config.base.model_dim

    def parameter_count(self, *, trainable_only: bool = True) -> int:
        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad or not trainable_only
        )

    def checkpoint_metadata(self) -> dict[str, object]:
        """Return strict, versioned metadata that fingerprints every config field."""
        config_data = asdict(self.config)
        canonical = json.dumps(
            config_data, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        return {
            "format": self.checkpoint_format,
            "base_format": "qmini-ldl-v4",
            "config": config_data,
            "config_sha256": hashlib.sha256(canonical).hexdigest(),
            "parameter_count": self.parameter_count(trainable_only=False),
        }

    def get_extra_state(self) -> dict[str, object]:
        """Persist non-parameter runtime state inside the CGCM state_dict."""
        return {
            "format": "qz1-cgcm-extra-v1",
            "runtime": self.runtime.state_dict(),
            "sleep_replay": self.sleep_replay.state_dict(),
            "fisher": (
                None if self._fisher_consolidator is None
                else self._fisher_consolidator.state_dict()
            ),
        }

    def set_extra_state(self, state: dict[str, object]) -> None:
        """Restore ALU, replay and Fisher state only after complete schema checks."""
        required = {"format", "runtime", "sleep_replay", "fisher"}
        if not isinstance(state, dict) or set(state) != required:
            raise ValueError("CGCM extra state has an invalid schema")
        if state["format"] != "qz1-cgcm-extra-v1":
            raise ValueError("unsupported CGCM extra state format")
        # Validate non-model state in temporary components first. This avoids
        # partially restoring the runtime if replay or Fisher data is invalid.
        runtime_state = state["runtime"]
        replay_state = state["sleep_replay"]
        fisher_state = state["fisher"]
        staged_runtime = QMiniLDLV4Runtime(
            register_count=self.config.base.register_count,
            max_integer_bits=self.config.max_integer_bits,
        )
        staged_runtime.load_state_dict(runtime_state)
        if not isinstance(replay_state, dict):
            raise TypeError("CGCM replay state must be a dictionary")
        staged_replay = HippocampalReverseSWRReplay(
            capacity=replay_state.get("capacity"),
            discount=replay_state.get("discount"),
            lambda_td=replay_state.get("lambda_td"),
            priority_exponent=replay_state.get("priority_exponent"),
            importance_exponent=replay_state.get("importance_exponent"),
            eps=replay_state.get("eps"),
        )
        if staged_replay.capacity != self.config.sleep_capacity:
            raise ValueError("replay capacity does not match CGCM configuration")
        staged_replay.load_state_dict(replay_state)

        staged_fisher = None
        if fisher_state is not None:
            if not isinstance(fisher_state, dict):
                raise TypeError("fisher extra state must be a dictionary or None")
            staged_fisher = FisherSleepConsolidator(tuple(self.parameters()))
            staged_fisher.load_state_dict(fisher_state)

        self.runtime = staged_runtime
        self.sleep_replay.load_state_dict(staged_replay.state_dict())
        self._fisher_consolidator = staged_fisher

    def checkpoint_payload(self) -> dict[str, object]:
        """Create an immutable CGCM checkpoint snapshot, including runtime state."""
        current_state = self.state_dict()
        snapshot = {
            key: value.detach().clone() if isinstance(value, Tensor) else copy.deepcopy(value)
            for key, value in current_state.items()
        }
        return {
            "metadata": self.checkpoint_metadata(),
            "model_state": snapshot,
        }

    def load_checkpoint_payload(self, payload: dict[str, object]) -> None:
        """Load only a matching CGCM checkpoint; v4 checkpoints require explicit base loading."""
        if not isinstance(payload, dict) or set(payload) != {"metadata", "model_state"}:
            raise ValueError("CGCM checkpoint payload has an invalid schema")
        if payload["metadata"] != self.checkpoint_metadata():
            raise ValueError("CGCM checkpoint configuration fingerprint mismatch")
        model_state = payload["model_state"]
        if not isinstance(model_state, dict):
            raise TypeError("CGCM model_state must be a state dictionary")
        # Strict load_state_dict can fail after partially copying parameters
        # (for example, a corrupt late tensor or invalid extra runtime state).
        # Snapshot everything first so a rejected checkpoint cannot leave a
        # partially restored model or runtime behind.
        current_state = self.state_dict()
        rollback_state = {
            key: value.detach().clone() if isinstance(value, Tensor) else copy.deepcopy(value)
            for key, value in current_state.items()
        }
        try:
            self.load_state_dict(model_state, strict=True)
        except Exception:
            self.load_state_dict(rollback_state, strict=True)
            raise

    def load_base_state_dict(self, state_dict: dict[str, Tensor], *, strict: bool = True):
        """Load a legacy v4 state into the embedded v4 component only."""
        return self.base.load_state_dict(state_dict, strict=strict)

    def _phase_sheaf(self, hidden: Tensor, planner_state: Tensor, dendritic_output: Tensor):
        batch, time, width = hidden.shape
        concepts = torch.stack(
            (hidden, planner_state, dendritic_output, hidden + planner_state), dim=2
        ).reshape(batch * time, 4, width)
        phases = 2.0 * math.pi * torch.sigmoid(self.phase_projection(concepts).squeeze(-1))
        binding = self.phase_binding(concepts, phases)
        edges = self.sheaf.edges
        phase_delta = binding.phases[:, edges[:, 0]] - binding.phases[:, edges[:, 1]]
        phase_gates = (0.5 * (1.0 + torch.cos(phase_delta))).clamp(0.0, 1.0)
        diffusion: SheafDiffusionOutput = self.sheaf.diffuse(
            binding.bound_vectors,
            steps=self.config.topology_diffusion_steps,
            step_size=self.sheaf_step_size,
            edge_weights=phase_gates,
        )
        sheaf_output = self.sheaf(diffusion.states, edge_weights=phase_gates)
        phase_energy = sheaf_output.energy
        # The mean incoming phase weight is the contribution each concept
        # receives from the other concepts; normalize it for stable pooling.
        node_mass = binding.phase_weights.mean(dim=1)
        total_mass = node_mass.sum(dim=-1, keepdim=True)
        normalized_mass = node_mass / total_mass.clamp_min(1e-6)
        uniform_mass = torch.full_like(node_mass, 1.0 / node_mass.shape[-1])
        node_weights = torch.where(total_mass > 1e-6, normalized_mass, uniform_mass)
        manifold = (
            diffusion.states * node_weights.unsqueeze(-1)
        ).sum(dim=1).reshape(batch, time, width)
        edge_count = phase_gates.shape[-1]
        phase_gates = phase_gates.reshape(batch, time, edge_count)
        energy_history = diffusion.energy_history.reshape(
            diffusion.energy_history.shape[0], batch, time
        )
        structured_binding = PhaseBindingOutput(
            phases=binding.phases.reshape(batch, time, 4),
            natural_frequencies=binding.natural_frequencies.reshape(batch, time, 4),
            coupling_matrix=binding.coupling_matrix.reshape(batch, time, 4, 4),
            synchrony=binding.synchrony.reshape(batch, time),
            phase_weights=binding.phase_weights.reshape(batch, time, 4, 4),
            bound_vectors=binding.bound_vectors.reshape(batch, time, 4, width),
        )
        return manifold, structured_binding, phase_energy.reshape(batch, time), energy_history, phase_gates

    def _run_neuromodulation(
        self,
        hidden: Tensor,
        base_hidden: Tensor,
        preliminary_control: CognitiveControlOutput,
        *,
        initial_state: Optional[NeuromodulatorState],
        initial_previous_uncertainty: Optional[Tensor],
        valid_mask: Optional[Tensor] = None,
    ):
        batch, time, _ = hidden.shape
        heads = self.config.base.num_heads
        rates = self.cayley_multipole.rates.to(device=hidden.device, dtype=torch.float32)
        pole_alpha = torch.exp(-rates).view(1, self.config.multipole_count, 1)
        base_alpha = pole_alpha.expand(batch, -1, heads).to(dtype=hidden.dtype)
        base_beta = hidden.new_ones((batch, self.config.multipole_count, heads))
        state = initial_state
        if state is None:
            state = self.neuromodulator.initial_state(
                batch, device=hidden.device, dtype=torch.float32
            )
        current_uncertainty = preliminary_control.uncertainty
        if valid_mask is None:
            valid_mask = torch.ones((batch, time), dtype=torch.bool, device=hidden.device)
        elif (
            not isinstance(valid_mask, Tensor)
            or tuple(valid_mask.shape) != (batch, time)
            or valid_mask.dtype != torch.bool
            or valid_mask.device != hidden.device
        ):
            raise ValueError("valid_mask must be boolean [batch, time] on the model device")
        if not bool(valid_mask.any(dim=1).all()):
            raise ValueError("each sequence must contain at least one valid token")
        if initial_previous_uncertainty is not None:
            if (
                not isinstance(initial_previous_uncertainty, Tensor)
                or tuple(initial_previous_uncertainty.shape) != (batch,)
                or initial_previous_uncertainty.device != hidden.device
                or not torch.is_floating_point(initial_previous_uncertainty)
            ):
                raise ValueError("initial_previous_uncertainty must be floating [batch] on the model device")
            if not bool(torch.isfinite(initial_previous_uncertainty).all()) or not bool(
                ((initial_previous_uncertainty >= 0.0) & (initial_previous_uncertainty <= 1.0)).all()
            ):
                raise ValueError("initial_previous_uncertainty must be finite and in [0, 1]")
        ach, ne, da, alphas, betas, gains, bounds = [], [], [], [], [], [], []
        previous_value = (
            initial_previous_uncertainty
            if initial_previous_uncertainty is not None
            else torch.zeros(batch, device=hidden.device, dtype=current_uncertainty.dtype)
        )
        has_previous = torch.full(
            (batch,), initial_previous_uncertainty is not None,
            dtype=torch.bool, device=hidden.device,
        )
        for index in range(time):
            current = current_uncertainty[:, index]
            active = valid_mask[:, index]
            previous = torch.where(has_previous, previous_value, current)
            prediction_error = (
                preliminary_control.residual[:, index]
                + (hidden[:, index] - base_hidden[:, index]).square().mean(dim=-1)
            )
            modulated: NeuromodulatorOutput = self.neuromodulator(
                hidden[:, index], prediction_error, previous, current,
                base_alpha, base_beta, state=state,
            )
            candidate_state = modulated.next_state
            state = NeuromodulatorState(
                torch.where(active, candidate_state.fast_error, state.fast_error),
                torch.where(active, candidate_state.slow_error, state.slow_error),
                torch.where(active, candidate_state.error_variance, state.error_variance),
            )
            previous_value = torch.where(active, current, previous_value)
            has_previous = has_previous | active
            ach.append(modulated.acetylcholine)
            ne.append(modulated.norepinephrine)
            da.append(modulated.dopamine)
            # ACh controls attention/retention by scaling (never increasing)
            # the already bounded alpha ceiling. NE and DA retain their
            # established soft-reset and plasticity roles.
            ach_scale = 0.9 + 0.1 * modulated.acetylcholine
            alpha_effective = modulated.alpha_effective * ach_scale[:, None, None]
            beta_effective = modulated.beta_effective
            contraction_bound = alpha_effective * torch.maximum(
                torch.ones_like(beta_effective),
                torch.abs(1.0 - beta_effective),
            )
            if not bool((contraction_bound < 1.0).all()):
                raise RuntimeError("ACh-modulated memory gates lost strict contraction")
            alphas.append(alpha_effective)
            betas.append(beta_effective)
            gains.append(modulated.plasticity_gain)
            bounds.append(contraction_bound)
        result = CGCMNeuromodulationSequence(
            torch.stack(ach, dim=1), torch.stack(ne, dim=1), torch.stack(da, dim=1),
            torch.stack(alphas, dim=1), torch.stack(betas, dim=1),
            torch.stack(gains, dim=1), torch.stack(bounds, dim=1), state,
            previous_value,
        )
        valid_weights = valid_mask.to(dtype=result.plasticity_gain.dtype)
        per_token_gain = result.plasticity_gain.mean(dim=(-1, -2))
        mean_gain = (
            ((per_token_gain - 1.0) * valid_weights).sum(dim=1)
            / valid_weights.sum(dim=1).clamp_min(1.0)
        )
        residual_gate = 0.05 * torch.tanh(mean_gain)
        hidden = hidden + residual_gate.unsqueeze(-1) * self.neuromod_projection(hidden)
        return hidden, result

    def forward(
        self,
        input_ids: Tensor,
        labels: Optional[Tensor] = None,
        *,
        initial_states: Optional[Sequence[Optional[Tensor]]] = None,
        initial_power_law_states: Optional[Sequence[Optional[Tensor]]] = None,
        initial_multipole_states: Optional[Sequence[Optional[Tensor]]] = None,
        initial_neuromod_state: Optional[NeuromodulatorState] = None,
        initial_previous_uncertainty: Optional[Tensor] = None,
        return_states: bool = False,
        cognitive_targets: Optional[CognitiveTargets] = None,
        attention_mask: Optional[Tensor] = None,
    ) -> QZ1UnifiedManifoldOutput:
        if not isinstance(input_ids, Tensor) or input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, time]")
        if input_ids.shape[0] <= 0 or input_ids.shape[1] <= 0:
            raise ValueError("input_ids batch and time dimensions must be non-empty")
        if labels is not None and (
            not isinstance(labels, Tensor) or labels.shape != input_ids.shape
        ):
            raise ValueError("labels must have the same [batch, time] shape as input_ids")

        base_output = self.base(
            input_ids,
            labels=None,
            initial_states=initial_states,
            initial_power_law_states=initial_power_law_states,
            return_states=return_states,
            cognitive_targets=None,
            attention_mask=attention_mask,
        )
        if base_output.hidden_states is None:
            raise RuntimeError("QZ1 v4 base did not return hidden states")
        base_hidden = base_output.hidden_states
        hidden, neuromodulation = self._run_neuromodulation(
            base_hidden, base_hidden, base_output.control,
            initial_state=initial_neuromod_state,
            initial_previous_uncertainty=initial_previous_uncertainty,
            valid_mask=attention_mask,
        )

        if return_states:
            multipole: CayleyMultiPoleOutput = self.cayley_multipole(
                hidden,
                initial_states=initial_multipole_states,
                return_state=True,
                alpha_modulation=neuromodulation.alpha_effective,
                beta_modulation=neuromodulation.beta_effective,
                valid_mask=attention_mask,
            )
            multipole_states: Optional[tuple[Tensor, ...]] = multipole.states
            hidden = hidden + torch.tanh(self.multipole_residual_scale) * multipole.output
        elif initial_multipole_states is not None:
            multipole = self.cayley_multipole(
                hidden,
                initial_states=initial_multipole_states,
                return_state=True,
                alpha_modulation=neuromodulation.alpha_effective,
                beta_modulation=neuromodulation.beta_effective,
                valid_mask=attention_mask,
            )
            hidden = hidden + torch.tanh(self.multipole_residual_scale) * multipole.output
            multipole_states = None
        else:
            multipole_output = self.cayley_multipole(
                hidden,
                alpha_modulation=neuromodulation.alpha_effective,
                beta_modulation=neuromodulation.beta_effective,
                valid_mask=attention_mask,
            )
            hidden = hidden + torch.tanh(self.multipole_residual_scale) * multipole_output
            multipole_states = None

        batch, time, width = hidden.shape
        planner = self.planner(hidden.reshape(batch * time, width))
        planner_state = planner.plan_state.reshape(batch, time, width)
        bridge_energy = planner.bridge_energy.reshape(batch, time)
        dendritic: DendriticOutput = self.dendrite(
            hidden, planner_state, return_details=True
        )
        hidden = hidden + torch.tanh(self.dendritic_residual_scale) * dendritic.output

        manifold, phase_binding, sheaf_energy, sheaf_history, phase_edge_gates = self._phase_sheaf(
            hidden, planner_state, dendritic.output
        )
        hidden = hidden + torch.tanh(self.topology_residual_scale) * self.topology_projection(manifold)
        contact = self.contact(hidden, planner_state)
        contact_state_delta = contact.state - hidden
        contact_action_feature = self.contact_action_projection(
            torch.tanh(contact.action).unsqueeze(-1)
        )
        hidden = (
            hidden
            + torch.tanh(self.contact_residual_scale) * contact_state_delta
            + torch.tanh(self.contact_action_residual_scale) * contact_action_feature
        )

        control = self.base.controller(hidden)
        conflict = self.conflict_monitor(
            base_hidden.reshape(batch * time, width),
            hidden.reshape(batch * time, width),
            control.action_logits.reshape(batch * time, -1),
        )
        conflict_energy = conflict.energy.reshape(batch, time)
        lyapunov = torch.log(
            neuromodulation.contraction_bound.float().clamp_min(1e-8)
        ).mean(dim=(-1, -2))
        cognitive_energy = self.cognitive_energy(
            uncertainty=control.uncertainty,
            residual=control.residual,
            sheaf_energy=sheaf_energy,
            bridge_energy=bridge_energy,
            acc_energy=conflict_energy,
            lyapunov_exponent=lyapunov,
        )

        logits = self.base.core.lm_head(self.base.core.final_norm(hidden))
        loss = None
        if labels is not None:
            self.base.core._validate_ids(labels, name="labels")
            if time < 2:
                raise ValueError("at least two time steps are required to compute shifted next-token loss")
            shifted_logits = logits[:, :-1, :].contiguous()
            shifted_labels = labels[:, 1:].to(dtype=torch.long).contiguous()
            if attention_mask is not None:
                valid_transition = attention_mask[:, :-1] & attention_mask[:, 1:]
                shifted_labels = shifted_labels.masked_fill(
                    ~valid_transition, self.base.core.ignore_index
                )
            valid_count = int((shifted_labels != self.base.core.ignore_index).sum().item())
            if valid_count == 0:
                loss = shifted_logits.sum() * 0.0
            else:
                loss = F.cross_entropy(
                    shifted_logits.reshape(-1, self.vocab_size),
                    shifted_labels.reshape(-1),
                    ignore_index=self.base.core.ignore_index,
                )
        cognitive_loss = (
            compute_cognitive_loss(control, cognitive_targets, token_mask=attention_mask)
            if cognitive_targets is not None else None
        )
        if attention_mask is None:
            mean_cognitive_energy = cognitive_energy.total.mean()
        else:
            energy_weights = attention_mask.to(dtype=cognitive_energy.total.dtype)
            mean_cognitive_energy = (
                (cognitive_energy.total * energy_weights).sum()
                / energy_weights.sum().clamp_min(1.0)
            )
        cognitive_energy_loss = (
            mean_cognitive_energy * self.config.cognitive_energy_weight
        )
        loss_terms = []
        if loss is not None:
            loss_terms.append(loss)
        if cognitive_loss is not None:
            loss_terms.append(cognitive_loss.total)
        if self.config.cognitive_energy_weight > 0.0:
            loss_terms.append(cognitive_energy_loss)
        joint_loss = sum(loss_terms[1:], loss_terms[0]) if loss_terms else None

        return QZ1UnifiedManifoldOutput(
            logits=logits,
            loss=loss,
            joint_loss=joint_loss,
            states=base_output.states,
            power_law_states=base_output.power_law_states,
            multipole_states=multipole_states,
            hidden_states=hidden,
            control=control,
            cognitive_loss=cognitive_loss,
            cognitive_energy=cognitive_energy,
            planner_state=planner_state,
            bridge_energy=bridge_energy,
            dendritic=dendritic,
            phase_binding=phase_binding,
            sheaf_energy=sheaf_energy,
            sheaf_energy_history=sheaf_history,
            phase_edge_gates=phase_edge_gates,
            contact=contact,
            neuromodulation=neuromodulation,
            conflict_energy=conflict_energy,
        )

    def decode_and_dispatch(
        self,
        output: QZ1UnifiedManifoldOutput,
        *,
        batch_index: int = 0,
        time_index: int = -1,
        min_action_confidence: float = 0.50,
        min_instruction_confidence: float = 0.20,
    ) -> RuntimeStep:
        if not isinstance(output, QZ1UnifiedManifoldOutput):
            raise TypeError("output must be a QZ1UnifiedManifoldOutput")
        return self.runtime.decode_and_dispatch(
            output.control,
            batch_index=batch_index,
            time_index=time_index,
            min_action_confidence=min_action_confidence,
            min_instruction_confidence=min_instruction_confidence,
        )

    def inject_exact_result(
        self,
        values,
        *,
        initial_states: Optional[Sequence[Optional[Tensor]]] = None,
        initial_power_law_states: Optional[Sequence[Optional[Tensor]]] = None,
        initial_multipole_states: Optional[Sequence[Optional[Tensor]]] = None,
    ) -> QZ1ExactInjectionOutput:
        """Inject exact integers, Fractions and booleans with typed neural features."""
        if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
            raise TypeError("values must be a sequence of exact int/Fraction/bool values")
        if not values:
            raise ValueError("at least one exact ALU value is required")
        features = []
        for index, value in enumerate(values):
            if isinstance(value, bool):
                boolean_id = torch.tensor(
                    [int(value)],
                    device=self.boolean_embedding.weight.device,
                    dtype=torch.long,
                )
                feature = self.boolean_embedding(boolean_id)[0]
            elif isinstance(value, (int, Fraction)):
                if isinstance(value, bool):
                    raise AssertionError("boolean branch must be handled before integer branch")
                feature = self.base.number_encoder([value])[0]
            else:
                raise TypeError(
                    f"values[{index}] must be an exact int, fractions.Fraction, or bool"
                )
            features.append(feature)
        exact_features = torch.stack(features, dim=0)
        core_result = self.base.core.inject_exact_feature(
            exact_features,
            initial_states=initial_states,
            initial_power_law_states=initial_power_law_states,
        )
        hidden = core_result[0]
        base_states = core_result[1]
        power_states = core_result[2] if len(core_result) > 2 else None
        multipole: CayleyMultiPoleOutput = self.cayley_multipole(
            hidden.unsqueeze(1),
            initial_states=initial_multipole_states,
            return_state=True,
        )
        injected = hidden + torch.tanh(self.multipole_residual_scale) * multipole.output[:, 0]
        return QZ1ExactInjectionOutput(
            injected, base_states, power_states, multipole.states
        )

    def inject_alu_results(
        self,
        results: tuple[ExecutionResult, ...] | list[ExecutionResult],
        *,
        initial_states: Optional[Sequence[Optional[Tensor]]] = None,
        initial_power_law_states: Optional[Sequence[Optional[Tensor]]] = None,
        initial_multipole_states: Optional[Sequence[Optional[Tensor]]] = None,
    ) -> QZ1ExactInjectionOutput:
        if not isinstance(results, (tuple, list)) or not results:
            raise ValueError("results must be a non-empty sequence of ExecutionResult")
        if any(not isinstance(result, ExecutionResult) for result in results):
            raise TypeError("every result must be an ExecutionResult")
        return self.inject_exact_result(
            tuple(result.value for result in results),
            initial_states=initial_states,
            initial_power_law_states=initial_power_law_states,
            initial_multipole_states=initial_multipole_states,
        )

    def record_wake_transition(
        self, state: Tensor, action: int, reward: float, value: float, next_value: float
    ) -> None:
        """Store one model-width latent state and a valid controller action."""
        if not isinstance(state, Tensor) or tuple(state.shape) != (self.model_dim,):
            raise ValueError(f"wake replay state must have shape [{self.model_dim}]")
        action_count = self.base.controller.action_head.out_features
        if isinstance(action, bool) or not isinstance(action, int) or not 0 <= action < action_count:
            raise ValueError(f"wake replay action must be in [0, {action_count - 1}]")
        self.sleep_replay.append(state, action, reward, value, next_value)

    def sample_sleep_replay(
        self,
        batch_size: int,
        *,
        generator: Optional[torch.Generator] = None,
        device: Optional[torch.device | str] = None,
    ) -> ReverseReplayBatch:
        return self.sleep_replay.sample(batch_size, generator=generator, device=device)

    def _get_fisher_consolidator(self) -> FisherSleepConsolidator:
        if self._fisher_consolidator is None:
            self._fisher_consolidator = FisherSleepConsolidator(tuple(self.parameters()))
        return self._fisher_consolidator

    def consolidate_sleep(
        self,
        log_probability_gradients: Sequence[Tensor],
        advantages: Tensor,
        importance_weights: Tensor,
        scales: Sequence[Tensor | float],
        *,
        anchor_loss_fn: Optional[Callable[[], Tensor]] = None,
        maximum_anchor_increase: float = 0.0,
        rollback_attempts: int = 3,
        generator: Optional[torch.Generator] = None,
    ) -> SleepConsolidationReport:
        """Apply Fisher/Q5 updates, optionally guarded by anchor-loss rollback."""
        if isinstance(rollback_attempts, bool) or not isinstance(rollback_attempts, int) or rollback_attempts < 1:
            raise ValueError("rollback_attempts must be a positive integer")
        if (
            isinstance(maximum_anchor_increase, bool)
            or not isinstance(maximum_anchor_increase, (int, float))
            or not math.isfinite(float(maximum_anchor_increase))
            or maximum_anchor_increase < 0
        ):
            raise ValueError("maximum_anchor_increase must be finite and non-negative")
        consolidator = self._get_fisher_consolidator()
        if anchor_loss_fn is None:
            result = consolidator.consolidate(
                log_probability_gradients, advantages, importance_weights,
                scales, generator=generator,
            )
            return SleepConsolidationReport(result, True, 1, None, None)

        def anchor_value() -> float:
            with torch.no_grad():
                value = anchor_loss_fn()
            if not isinstance(value, Tensor) or value.numel() != 1:
                raise ValueError("anchor_loss_fn must return a scalar tensor")
            if not bool(torch.isfinite(value).all()):
                raise ValueError("anchor loss must be finite")
            return float(value.detach().cpu().item())

        before = anchor_value()
        parameters = tuple(self.parameters())
        parameter_snapshot = [parameter.detach().clone() for parameter in parameters]
        fisher_snapshot = consolidator.state_dict()
        learning_rate = consolidator.learning_rate
        latest: Optional[FisherCommitResult] = None
        after = before

        def restore_snapshot() -> None:
            with torch.no_grad():
                for parameter, saved in zip(parameters, parameter_snapshot):
                    parameter.copy_(saved)
            consolidator.load_state_dict(fisher_snapshot)

        try:
            for attempt in range(1, rollback_attempts + 1):
                if attempt > 1:
                    restore_snapshot()
                    learning_rate *= 0.5
                latest = consolidator.consolidate(
                    log_probability_gradients, advantages, importance_weights,
                    scales, learning_rate=learning_rate, generator=generator,
                )
                # Anchor evaluators are user-supplied code. Any exception or
                # invalid scalar must also roll back the just-committed update.
                after = anchor_value()
                if after <= before + float(maximum_anchor_increase):
                    return SleepConsolidationReport(latest, True, attempt, before, after)
        except Exception:
            restore_snapshot()
            raise

        restore_snapshot()
        if latest is None:
            raise RuntimeError("sleep consolidation did not execute")
        return SleepConsolidationReport(latest, False, rollback_attempts, before, after)
