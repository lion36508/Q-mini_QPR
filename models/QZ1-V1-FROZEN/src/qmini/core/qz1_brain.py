# SPDX-License-Identifier: Apache-2.0
"""Standalone non-verbal QZ1 cognitive brain.

This module composes existing recurrent and cognitive primitives behind an
environment-agnostic tensor socket. It contains no simulator, task rules,
environment imports, tokenizer, or language-model head.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from qz1.cognitive import QMiniLDLCognitiveController
from qz1.contact_gauge import ContactGaugeRefiner
from qz1.cognitive_energy import UnifiedCognitiveEnergy, UnifiedExecutivePolicy
from qz1.conflict_monitor import ACCConflictMonitor
from qz1.dendritic import TwoCompartmentPyramidalDendrite
from qz1.kuramoto_binding import KuramotoPhaseBinding
from qz1.means_ends_planner import BidirectionalMeansEndsPlanner
from qz1.model_block import QMiniLDLBlock
from qz1.neuromodulation import NeuromodulatorState, TriNeuromodulatoryGainSystem
from qz1.sheaf_consistency import CellularSheafConsistency

from .interface import BrainConfig, BrainOutput, SensoryPacket
from .state_bus import SafeRMSNorm, StateBusEncoder, sanitize_signal


_MEMORY_FORMAT = "qmini-brain-memory-v2"


def _mask_rows(value: Optional[Tensor], reset: Tensor) -> Optional[Tensor]:
    if value is None:
        return None
    keep = (~reset).reshape(
        (reset.shape[0],) + (1,) * (value.ndim - 1)
    )
    # torch.where performs a true hard reset. Multiplication by zero would
    # preserve NaN/Inf contamination because NaN * 0 is still NaN.
    return torch.where(keep, value, torch.zeros_like(value))


def _mask_neuromod(
    state: Optional[NeuromodulatorState], reset: Tensor
) -> Optional[NeuromodulatorState]:
    if state is None:
        return None
    return NeuromodulatorState(
        fast_error=_mask_rows(state.fast_error, reset),
        slow_error=_mask_rows(state.slow_error, reset),
        error_variance=_mask_rows(state.error_variance, reset),
    )


class QZ1CognitiveBrain(nn.Module):
    """Environment-agnostic recurrent brain with continuous sensory/motor I/O.

    memory_state is caller-owned and bounded with respect to sequence length.
    It contains only recurrent memory, small control statistics, and the last
    prediction needed to calculate the next observation surprise.
    """

    def __init__(self, config: BrainConfig) -> None:
        super().__init__()
        if not isinstance(config, BrainConfig):
            raise TypeError("config must be a BrainConfig")
        self.config = config
        self.state_bus = StateBusEncoder(config)
        poles = config.multi_pole_count if config.enable_multi_pole else 0
        self.blocks = nn.ModuleList(
            [
                QMiniLDLBlock(
                    model_dim=config.d_model,
                    num_heads=config.num_heads,
                    key_dim=config.key_dim,
                    value_dim=config.value_dim,
                    ffn_multiplier=config.ffn_multiplier,
                    dropout=config.dropout,
                    alpha_max=config.alpha_max,
                    alpha_init=config.alpha_init,
                    omega_max=config.omega_max,
                    debug_checks=config.debug_checks,
                    power_law_poles=poles,
                )
                for _ in range(config.num_layers)
            ]
        )

        self.dendrite = TwoCompartmentPyramidalDendrite(
            input_dim=config.d_model,
            context_dim=config.d_model,
            hidden_dim=2 * config.d_model,
            output_dim=config.d_model,
            top_k=max(1, config.d_model // 2),
            debug_checks=config.debug_checks,
        )
        self.neuromodulator = (
            TriNeuromodulatoryGainSystem(config.d_model)
            if config.enable_neuromod else None
        )
        self.conflict_monitor = ACCConflictMonitor()
        self.cognitive_controller = QMiniLDLCognitiveController(
            model_dim=config.d_model,
            register_count=config.register_count,
        )
        self.executive_policy = UnifiedExecutivePolicy(config.d_model)
        self.cognitive_energy = UnifiedCognitiveEnergy()

        self.motor_head = nn.Linear(config.d_model, config.d_act)
        self.next_obs_head = nn.Linear(config.d_model, config.d_obs)
        self.next_vitals_head = nn.Linear(config.d_model, config.d_vit)
        self.vitals_stress_norm = SafeRMSNorm(config.d_vit)
        self.vitals_stress_head = nn.Linear(config.d_vit, 1)

        self.planner = None
        self.phase_binding = None
        self.phase_projection = None
        self.sheaf = None
        self.topology_projection = None
        self.topology_residual_scale = nn.Parameter(torch.tensor(0.1))
        self.sheaf_step_size = 1.0 / 6.0
        if config.enable_topological:
            self.planner = BidirectionalMeansEndsPlanner(
                config.d_model, latent_steps=3
            )
            self.phase_binding = KuramotoPhaseBinding(
                config.d_model, max_items=4
            )
            self.phase_projection = nn.Linear(config.d_model, 1)
            self.sheaf = CellularSheafConsistency(
                num_nodes=4,
                state_dim=config.d_model,
                edge_dim=config.d_model,
                edges=((0, 1), (1, 2), (2, 3), (3, 0), (0, 2)),
            )
            self.topology_projection = nn.Linear(
                config.d_model, config.d_model, bias=False
            )

        self.contact_refiner = None
        self.contact_goal = None
        self.contact_action_projection = None
        self.contact_residual_scale = None
        self.contact_action_residual_scale = None
        if config.enable_contact_loop:
            self.contact_refiner = ContactGaugeRefiner(
                config.d_model,
                steps=config.contact_steps,
                step_size=config.contact_step_size,
                gamma_init=config.contact_gamma_init,
            )
            self.contact_goal = nn.Linear(
                config.d_model, config.d_model, bias=False
            )
            self.contact_action_projection = nn.Linear(
                1, config.d_model, bias=False
            )
            self.contact_residual_scale = nn.Parameter(torch.tensor(0.1))
            self.contact_action_residual_scale = nn.Parameter(torch.tensor(0.05))
        self.dendritic_residual_scale = nn.Parameter(torch.tensor(0.1))

    @property
    def model_dim(self) -> int:
        return self.config.d_model

    def parameter_count(self, *, trainable_only: bool = True) -> int:
        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad or not trainable_only
        )

    def initial_memory_state(
        self,
        batch_size: int,
        *,
        device: Optional[torch.device | str] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> dict[str, object]:
        """Create an empty caller-owned recurrent state for a new stream."""
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        parameter = self.motor_head.weight
        target_device = parameter.device if device is None else torch.device(device)
        target_dtype = parameter.dtype if dtype is None else dtype
        if target_device != parameter.device:
            raise ValueError("memory state must be created on the brain device")
        return {
            "format": _MEMORY_FORMAT,
            "layer_states": tuple(None for _ in self.blocks),
            "power_law_states": tuple(None for _ in self.blocks),
            "neuromod_states": tuple(None for _ in self.blocks),
            "previous_uncertainty": torch.zeros(
                batch_size, device=target_device, dtype=torch.float32
            ),
            "last_pred_next_obs": torch.zeros(
                batch_size, self.config.d_obs,
                device=target_device, dtype=target_dtype,
            ),
            "last_pred_next_vit": torch.zeros(
                batch_size, self.config.d_vit,
                device=target_device, dtype=target_dtype,
            ),
            "has_last_prediction": torch.zeros(
                batch_size, device=target_device, dtype=torch.bool
            ),
            "phase_state": torch.zeros(
                batch_size, 4, device=target_device, dtype=target_dtype
            ),
        }

    def _validate_packet(
        self, packet: SensoryPacket
    ) -> tuple[int, int, Tensor]:
        if not isinstance(packet, SensoryPacket):
            raise TypeError("forward expects a SensoryPacket")
        tensors = (packet.obs, packet.prev_action, packet.vitals)
        if any(not isinstance(item, Tensor) or item.ndim != 3 for item in tensors):
            raise ValueError("obs, prev_action and vitals must have shape [B,T,D]")
        batch, time, _ = packet.obs.shape
        if batch <= 0 or time <= 0:
            raise ValueError("sensory batch and time dimensions must be non-empty")
        expected = (
            (packet.obs, self.config.d_obs, "obs"),
            (packet.prev_action, self.config.d_act, "prev_action"),
            (packet.vitals, self.config.d_vit, "vitals"),
        )
        for value, width, name in expected:
            if value.shape != (batch, time, width):
                raise ValueError(
                    f"{name} must have shape [{batch}, {time}, {width}]"
                )
            if not torch.is_floating_point(value):
                raise TypeError(f"{name} must be floating point")
            if value.device != self.motor_head.weight.device:
                raise ValueError(
                    f"{name} and brain parameters must share a device"
                )
        if packet.alu_feedback is not None:
            alu = packet.alu_feedback
            if not isinstance(alu, Tensor) or tuple(alu.shape) != (
                batch, time, self.config.d_alu
            ):
                raise ValueError(
                    f"alu_feedback must have shape "
                    f"[{batch}, {time}, {self.config.d_alu}]"
                )
            if not torch.is_floating_point(alu) or alu.device != packet.obs.device:
                raise ValueError(
                    "alu_feedback must be floating point and share the input device"
                )
        if packet.episode_reset is not None:
            reset = packet.episode_reset
            if not isinstance(reset, Tensor) or tuple(reset.shape) != (batch, time):
                raise ValueError("episode_reset must have shape [B,T]")
            if reset.dtype != torch.bool or reset.device != packet.obs.device:
                raise TypeError(
                    "episode_reset must be boolean and share the input device"
                )
        reset = (
            packet.episode_reset
            if packet.episode_reset is not None
            else torch.zeros(
                batch, time, dtype=torch.bool, device=packet.obs.device
            )
        )
        return batch, time, reset

    def _coerce_memory_state(
        self,
        state: Optional[dict[str, object]],
        batch: int,
    ) -> dict[str, object]:
        if state is None:
            return self.initial_memory_state(batch)
        required = {
            "format", "layer_states", "power_law_states", "neuromod_states",
            "previous_uncertainty", "last_pred_next_obs", "last_pred_next_vit",
            "has_last_prediction", "phase_state",
        }
        if not isinstance(state, dict) or set(state) != required:
            raise ValueError("memory_state has an invalid schema")
        if state["format"] != _MEMORY_FORMAT:
            raise ValueError("unsupported brain memory_state format")
        for name in ("layer_states", "power_law_states", "neuromod_states"):
            value = state[name]
            if not isinstance(value, (tuple, list)) or len(value) != self.config.num_layers:
                raise ValueError(
                    f"memory_state[{name!r}] must have one entry per layer"
                )
        for name in ("previous_uncertainty", "has_last_prediction"):
            value = state[name]
            if not isinstance(value, Tensor) or tuple(value.shape) != (batch,):
                raise ValueError(f"memory_state[{name!r}] must have shape [B]")
        if state["has_last_prediction"].dtype != torch.bool:
            raise TypeError("has_last_prediction must be boolean")
        for name, width in (
            ("last_pred_next_obs", self.config.d_obs),
            ("last_pred_next_vit", self.config.d_vit),
            ("phase_state", 4),
        ):
            value = state[name]
            if not isinstance(value, Tensor) or tuple(value.shape) != (batch, width):
                raise ValueError(
                    f"memory_state[{name!r}] must have shape [B,{width}]"
                )
        for name in (
            "previous_uncertainty", "has_last_prediction",
            "last_pred_next_obs", "last_pred_next_vit", "phase_state",
        ):
            value = state[name]
            if value.device != self.motor_head.weight.device:
                raise ValueError(f"memory_state[{name!r}] is on the wrong device")
        if not torch.is_floating_point(state["previous_uncertainty"]):
            raise TypeError("previous_uncertainty must be floating point")
        if not torch.is_floating_point(state["last_pred_next_obs"]):
            raise TypeError("last_pred_next_obs must be floating point")
        if not torch.is_floating_point(state["last_pred_next_vit"]):
            raise TypeError("last_pred_next_vit must be floating point")
        if not torch.is_floating_point(state["phase_state"]):
            raise TypeError("phase_state must be floating point")
        return dict(state)

    def _reset_rows(
        self, state: dict[str, object], reset: Tensor
    ) -> dict[str, object]:
        if not bool(reset.any()):
            return state
        fast = tuple(_mask_rows(value, reset) for value in state["layer_states"])
        poles = tuple(_mask_rows(value, reset) for value in state["power_law_states"])
        neuromod = tuple(
            _mask_neuromod(value, reset) for value in state["neuromod_states"]
        )
        result = dict(state)
        result["layer_states"] = fast
        result["power_law_states"] = poles
        result["neuromod_states"] = neuromod
        result["previous_uncertainty"] = _mask_rows(
            state["previous_uncertainty"], reset
        )
        result["last_pred_next_obs"] = _mask_rows(
            state["last_pred_next_obs"], reset
        )
        result["last_pred_next_vit"] = _mask_rows(
            state["last_pred_next_vit"], reset
        )
        result["has_last_prediction"] = (
            state["has_last_prediction"] & (~reset)
        )
        result["phase_state"] = _mask_rows(state["phase_state"], reset)
        return result

    def _block_step(
        self,
        block: QMiniLDLBlock,
        hidden: Tensor,
        fast_state: Optional[Tensor],
        pole_state: Optional[Tensor],
        neuromod_state: Optional[NeuromodulatorState],
        prediction_error: Tensor,
        previous_uncertainty: Tensor,
        current_uncertainty: Tensor,
    ) -> tuple[
        Tensor, Tensor, Optional[Tensor],
        Optional[NeuromodulatorState], Tensor
    ]:
        batch = hidden.shape[0]
        one_step = hidden.unsqueeze(1)
        normalized = block.memory_norm(one_step)
        query = block.query_projection(normalized).reshape(
            batch, 1, block.num_heads, block.key_dim
        )
        key = block.key_projection(normalized).reshape(
            batch, 1, block.num_heads, block.key_dim
        )
        value = block.value_projection(normalized).reshape(
            batch, 1, block.num_heads, block.value_dim
        )

        next_neuromod_state = neuromod_state
        lyapunov = hidden.new_zeros(batch, dtype=torch.float32)
        if self.neuromodulator is not None:
            unit_key = block.memory._safe_unit(key.float(), name="key")
            gate_logits = (
                torch.einsum(
                    "bthk,hck->bthc",
                    unit_key,
                    block.memory.gate_weight.float(),
                )
                + block.memory.gate_bias.float()
            )
            base_alpha = (
                block.memory.alpha_max * torch.sigmoid(gate_logits[..., 0])
            )[:, 0]
            base_beta = (
                2.0 * torch.sigmoid(gate_logits[..., 1])
            )[:, 0]
            gain = self.neuromodulator(
                context=hidden,
                prediction_error=prediction_error.float(),
                previous_uncertainty=previous_uncertainty.float(),
                current_uncertainty=current_uncertainty.float(),
                base_alpha=base_alpha,
                base_beta=base_beta,
                state=neuromod_state,
            )
            memory_result = block.memory(
                query,
                key,
                value,
                initial_state=fast_state,
                return_state=True,
                alpha_override=gain.alpha_effective.unsqueeze(1),
                beta_override=gain.beta_effective.unsqueeze(1),
            )
            next_neuromod_state = gain.next_state
            lyapunov = torch.log(
                gain.contraction_bound.float().clamp_min(1.0e-8)
            ).mean(dim=-1)
        else:
            memory_result = block.memory(
                query,
                key,
                value,
                initial_state=fast_state,
                return_state=True,
            )

        memory_output, next_fast_state = memory_result
        hidden = one_step + block.dropout(
            block.memory_output(
                memory_output.reshape(
                    batch, 1, block.num_heads * block.value_dim
                )
            )
        )

        next_pole_state = pole_state
        if block.power_law_memory is not None:
            pole_output, next_pole_state = block.power_law_memory(
                hidden,
                initial_state=pole_state,
                return_state=True,
            )
            hidden = hidden + block.dropout(
                block.power_law_output(pole_output)
            )
        elif pole_state is not None:
            raise ValueError(
                "power-law state supplied while multi-pole memory is disabled"
            )

        gate, up = block.ffn_gate_up(block.ffn_norm(hidden)).chunk(2, dim=-1)
        hidden = hidden + block.dropout(
            block.ffn_output(F.silu(gate) * up)
        )
        return (
            hidden[:, 0],
            next_fast_state,
            next_pole_state,
            next_neuromod_state,
            lyapunov,
        )

    def forward(
        self,
        packet: SensoryPacket,
        *,
        memory_state: Optional[dict[str, object]] = None,
        latent_context: Optional[Tensor] = None,
    ) -> BrainOutput:
        batch, time, reset_mask = self._validate_packet(packet)
        state = self._coerce_memory_state(memory_state, batch)
        encoded = self.state_bus(packet)
        if latent_context is not None:
            if not isinstance(latent_context, Tensor) or tuple(latent_context.shape) != tuple(encoded.shape):
                raise ValueError(f"latent_context must have shape {tuple(encoded.shape)}")
            if not torch.is_floating_point(latent_context):
                raise TypeError("latent_context must be floating point")
            if latent_context.device != encoded.device:
                raise ValueError("latent_context and sensory inputs must share a device")
            context = torch.nan_to_num(latent_context.to(dtype=encoded.dtype), nan=0.0, posinf=1.0e4, neginf=-1.0e4).clamp(min=-1.0e4, max=1.0e4)
            encoded = encoded + context

        layer_states = list(state["layer_states"])
        pole_states = list(state["power_law_states"])
        neuromod_states = list(state["neuromod_states"])
        previous_uncertainty_state = state["previous_uncertainty"]
        last_prediction = state["last_pred_next_obs"]
        last_prediction_vitals = state["last_pred_next_vit"]
        has_prediction = state["has_last_prediction"]
        phase_state = state["phase_state"]

        names = (
            "pred_obs", "pred_vitals", "motor", "exec", "uncertainty",
            "alu_op", "alu_src1", "alu_src2", "alu_dst",
            "sheaf", "bridge", "acc", "cognitive", "contact", "surprise", "latent",
        )
        collected: dict[str, list[Tensor]] = {name: [] for name in names}

        for step in range(time):
            current_state = {
                "format": _MEMORY_FORMAT,
                "layer_states": tuple(layer_states),
                "power_law_states": tuple(pole_states),
                "neuromod_states": tuple(neuromod_states),
                "previous_uncertainty": previous_uncertainty_state,
                "last_pred_next_obs": last_prediction,
                "last_pred_next_vit": last_prediction_vitals,
                "has_last_prediction": has_prediction,
                "phase_state": phase_state,
            }
            current_state = self._reset_rows(current_state, reset_mask[:, step])
            layer_states = list(current_state["layer_states"])
            pole_states = list(current_state["power_law_states"])
            neuromod_states = list(current_state["neuromod_states"])
            previous_uncertainty_state = current_state["previous_uncertainty"]
            last_prediction = current_state["last_pred_next_obs"]
            last_prediction_vitals = current_state["last_pred_next_vit"]
            has_prediction = current_state["has_last_prediction"]
            phase_state = current_state["phase_state"]

            obs_t = sanitize_signal(
                packet.obs[:, step].to(dtype=self.motor_head.weight.dtype)
            )
            vitals_t = sanitize_signal(
                packet.vitals[:, step].to(dtype=self.motor_head.weight.dtype)
            )
            stress_features = self.vitals_stress_norm(vitals_t)
            stress = F.softplus(
                self.vitals_stress_head(stress_features)
            ).squeeze(-1)
            obs_prediction_error = (last_prediction - obs_t).abs().mean(dim=-1)
            vitals_prediction_error = (
                last_prediction_vitals - vitals_t
            ).abs().mean(dim=-1)
            observed_surprise = 0.5 * (
                obs_prediction_error + vitals_prediction_error
            )
            observed_surprise = torch.where(
                has_prediction, observed_surprise,
                torch.zeros_like(observed_surprise),
            )
            prediction_error = (
                observed_surprise + stress
            ).clamp(min=0.0, max=1.0e6)
            current_uncertainty = -torch.expm1(
                -prediction_error.clamp(max=20.0)
            )
            previous_uncertainty = previous_uncertainty_state

            hidden = encoded[:, step]
            layer_lyapunov = []
            for index, block in enumerate(self.blocks):
                (
                    hidden,
                    layer_states[index],
                    pole_states[index],
                    neuromod_states[index],
                    lyapunov,
                ) = self._block_step(
                    block,
                    hidden,
                    layer_states[index],
                    pole_states[index],
                    neuromod_states[index],
                    prediction_error,
                    previous_uncertainty,
                    current_uncertainty,
                )
                layer_lyapunov.append(lyapunov)
            first_pass = hidden

            zero = hidden.new_zeros(batch)
            bridge_energy = zero
            sheaf_energy = zero
            planner_state = hidden
            if self.planner is not None:
                plan = self.planner(hidden)
                planner_state = plan.plan_state
                bridge_energy = plan.bridge_energy

            dendritic = self.dendrite(
                hidden.unsqueeze(1),
                planner_state.unsqueeze(1),
                return_details=True,
            )
            dendritic_output = dendritic.output[:, 0]
            hidden = hidden + torch.tanh(
                self.dendritic_residual_scale
            ) * dendritic_output

            if self.phase_binding is not None:
                concepts = torch.stack(
                    (first_pass, planner_state, dendritic_output, hidden),
                    dim=1,
                )
                phase_offsets = self.phase_projection(concepts).squeeze(-1)
                phase_output = self.phase_binding(
                    concepts, phase_state + phase_offsets
                )
                phase_state = phase_output.phases
                sheaf_metrics = self.sheaf(phase_output.bound_vectors)
                diffusion = self.sheaf.diffuse(
                    phase_output.bound_vectors,
                    steps=self.config.topology_diffusion_steps,
                    step_size=self.sheaf_step_size,
                    edge_weights=sheaf_metrics.edge_weights,
                )
                sheaf_energy = sheaf_metrics.energy
                topology_context = diffusion.states.mean(dim=1)
                hidden = hidden + torch.tanh(
                    self.topology_residual_scale
                ) * self.topology_projection(topology_context)

            contact_energy = zero
            if self.contact_refiner is not None:
                if self.planner is not None:
                    contact_goal = planner_state
                else:
                    contact_goal = hidden + 0.1 * torch.tanh(
                        self.contact_goal(hidden)
                    )
                contact = self.contact_refiner(hidden, contact_goal)
                hidden = (
                    hidden
                    + torch.tanh(self.contact_residual_scale)
                    * (contact.state - hidden)
                    + torch.tanh(self.contact_action_residual_scale)
                    * self.contact_action_projection(
                        contact.action.unsqueeze(-1)
                    )
                )
                contact_energy = F.relu(
                    contact.energy_after - contact.energy_before
                )

            control = self.cognitive_controller(hidden.unsqueeze(1))
            conflict = self.conflict_monitor(
                first_pass,
                hidden,
                control.action_logits[:, 0],
            )
            acc_energy = conflict.energy
            controller_uncertainty = control.uncertainty[:, 0]
            uncertainty = (
                0.40 * controller_uncertainty
                + 0.30 * current_uncertainty
                + 0.30 * (acc_energy / 3.0)
            ).clamp(0.0, 1.0)
            residual = control.residual[:, 0]
            lyapunov_exponent = (
                torch.stack(layer_lyapunov, dim=0).mean(dim=0)
                if layer_lyapunov else zero
            )
            energy = self.cognitive_energy(
                uncertainty=uncertainty,
                residual=residual,
                sheaf_energy=sheaf_energy,
                bridge_energy=bridge_energy,
                acc_energy=acc_energy,
                lyapunov_exponent=lyapunov_exponent,
            )
            executive = self.executive_policy(
                hidden,
                energy=energy.total,
                sheaf_energy=sheaf_energy,
                lyapunov_exponent=lyapunov_exponent,
                acc_energy=acc_energy,
            )

            pred_next_obs = self.next_obs_head(hidden)
            pred_next_vitals = self.next_vitals_head(hidden)
            motor_logits = self.motor_head(hidden)
            collected["latent"].append(hidden)
            collected["pred_obs"].append(pred_next_obs)
            collected["pred_vitals"].append(pred_next_vitals)
            collected["motor"].append(motor_logits)
            collected["exec"].append(executive.probabilities)
            collected["uncertainty"].append(uncertainty)
            collected["alu_op"].append(control.opcode_logits[:, 0])
            collected["alu_src1"].append(control.src1_logits[:, 0])
            collected["alu_src2"].append(control.src2_logits[:, 0])
            collected["alu_dst"].append(control.dst_logits[:, 0])
            collected["sheaf"].append(sheaf_energy)
            collected["bridge"].append(bridge_energy)
            collected["acc"].append(acc_energy)
            collected["cognitive"].append(energy.total)
            collected["contact"].append(contact_energy)
            collected["surprise"].append(prediction_error)

            previous_uncertainty_state = uncertainty
            last_prediction = pred_next_obs.detach()
            last_prediction_vitals = pred_next_vitals.detach()
            has_prediction = torch.ones_like(
                has_prediction, dtype=torch.bool
            )

        memory_out = {
            "format": _MEMORY_FORMAT,
            "layer_states": tuple(layer_states),
            "power_law_states": tuple(pole_states),
            "neuromod_states": tuple(neuromod_states),
            "previous_uncertainty": previous_uncertainty_state,
            "last_pred_next_obs": last_prediction,
            "last_pred_next_vit": last_prediction_vitals,
            "has_last_prediction": has_prediction,
            "phase_state": phase_state,
        }
        stacked = {
            name: torch.stack(values, dim=1)
            for name, values in collected.items()
        }
        return BrainOutput(
            pred_next_obs=stacked["pred_obs"],
            pred_next_vit=stacked["pred_vitals"],
            action_logits=stacked["motor"],
            exec_policy=stacked["exec"],
            alu_cmd_logits={
                "op": stacked["alu_op"],
                "src1": stacked["alu_src1"],
                "src2": stacked["alu_src2"],
                "dst": stacked["alu_dst"],
            },
            uncertainty=stacked["uncertainty"],
            latent_state=stacked["latent"],
            memory_state=memory_out,
            aux_losses={
                "sheaf_energy": stacked["sheaf"],
                "bridge_energy": stacked["bridge"],
                "acc_energy": stacked["acc"],
                "cognitive_energy": stacked["cognitive"],
                "contact_energy": stacked["contact"],
                "prediction_surprise": stacked["surprise"],
            },
        )

    def compute_self_supervised_loss(
        self,
        output: BrainOutput,
        next_obs: Tensor,
        next_vitals: Tensor,
    ) -> Tensor:
        """Pure forward-prediction loss without task or world-specific logic."""
        if not isinstance(output, BrainOutput):
            raise TypeError("output must be a BrainOutput")
        if not isinstance(next_obs, Tensor) or next_obs.shape != output.pred_next_obs.shape:
            raise ValueError(
                f"next_obs must have shape {tuple(output.pred_next_obs.shape)}"
            )
        if not isinstance(next_vitals, Tensor) or next_vitals.shape != output.pred_next_vit.shape:
            raise ValueError(
                f"next_vitals must have shape {tuple(output.pred_next_vit.shape)}"
            )
        if not torch.is_floating_point(next_obs) or not torch.is_floating_point(next_vitals):
            raise TypeError("causal targets must be floating point")
        if next_obs.device != output.pred_next_obs.device or next_vitals.device != output.pred_next_vit.device:
            raise ValueError("causal targets and predictions must share devices")
        obs_target = sanitize_signal(
            next_obs.to(dtype=output.pred_next_obs.dtype)
        )
        vitals_target = sanitize_signal(
            next_vitals.to(dtype=output.pred_next_vit.dtype)
        )
        return (
            F.smooth_l1_loss(output.pred_next_obs, obs_target)
            + F.smooth_l1_loss(output.pred_next_vit, vitals_target)
        )

    def compute_sequence_self_supervised_loss(
        self,
        output: BrainOutput,
        packet: SensoryPacket,
        *,
        valid_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """Align each prediction at t with the observed state at t+1.

        Transitions whose target begins a new episode are excluded. An optional
        [B,T] boolean mask can additionally exclude padding or caller-invalid
        observations. No rewards, task labels, or environment rules are used.
        """
        if not isinstance(output, BrainOutput):
            raise TypeError("output must be a BrainOutput")
        batch, time, reset = self._validate_packet(packet)
        if tuple(output.pred_next_obs.shape) != tuple(packet.obs.shape):
            raise ValueError("pred_next_obs must match packet.obs shape")
        if tuple(output.pred_next_vit.shape) != tuple(packet.vitals.shape):
            raise ValueError("pred_next_vit must match packet.vitals shape")
        if output.pred_next_obs.device != packet.obs.device or output.pred_next_vit.device != packet.vitals.device:
            raise ValueError("predictions and packet must share a device")
        if valid_mask is None:
            valid = torch.ones(
                batch, time, dtype=torch.bool, device=packet.obs.device
            )
        else:
            if not isinstance(valid_mask, Tensor) or tuple(valid_mask.shape) != (batch, time):
                raise ValueError("valid_mask must have shape [B,T]")
            if valid_mask.dtype != torch.bool or valid_mask.device != packet.obs.device:
                raise TypeError("valid_mask must be boolean and share the packet device")
            valid = valid_mask
        if time < 2:
            return (
                output.pred_next_obs.sum() * 0.0
                + output.pred_next_vit.sum() * 0.0
            )
        transitions = valid[:, :-1] & valid[:, 1:] & (~reset[:, 1:])
        if not bool(transitions.any()):
            return (
                output.pred_next_obs.sum() * 0.0
                + output.pred_next_vit.sum() * 0.0
            )

        obs_target = sanitize_signal(
            packet.obs[:, 1:].to(dtype=output.pred_next_obs.dtype)
        )
        vitals_target = sanitize_signal(
            packet.vitals[:, 1:].to(dtype=output.pred_next_vit.dtype)
        )
        obs_error = F.smooth_l1_loss(
            output.pred_next_obs[:, :-1], obs_target, reduction="none"
        ).mean(dim=-1)
        vitals_error = F.smooth_l1_loss(
            output.pred_next_vit[:, :-1], vitals_target, reduction="none"
        ).mean(dim=-1)
        per_transition = obs_error + vitals_error
        weights = transitions.to(dtype=per_transition.dtype)
        return (per_transition * weights).sum() / weights.sum().clamp_min(1.0)
