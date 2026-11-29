# SPDX-License-Identifier: Apache-2.0
"""Conversation-oriented inference API for QZ1 Brain + Internal Memory."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping, Optional, Sequence

import torch

from .brain_memory_40m import (
    QZ1BrainMemory40M,
    QZ1BrainMemoryState,
)
from .conversation_tokenizer import ByteConversationTokenizer, SPECIAL_TOKEN_IDS
from .v4 import QMiniLDLV4Config
from .package_integrity import sha256_file, verify_package_integrity
from .generation import (
    GenerationConfig,
    QMiniLDLV4Generator,
)


def load_qz1_model_from_package(
    package_dir: str | Path,
    *,
    checkpoint_path: Optional[str | Path] = None,
) -> tuple[QZ1BrainMemory40M, ByteConversationTokenizer, dict[str, object]]:
    """Load a verified QZ1 package and its trusted initial or trained weights.

    A trained checkpoint is a pickle-backed PyTorch artifact; only load
    checkpoints from a trusted package or training run. With no explicit
    checkpoint, this returns the step-zero model marked as untrained.
    """
    package = Path(package_dir).expanduser().resolve()
    if not package.is_dir():
        raise FileNotFoundError(package)
    integrity = verify_package_integrity(package)
    manifest = json.loads((package / "manifest.json").read_text(encoding="utf-8"))
    if (
        not isinstance(manifest, dict)
        or manifest.get("package_name") != "QZ1-Brain-Memory-40M"
        or manifest.get("components", {}).get("environment", {}).get("included") is not False
    ):
        raise ValueError("invalid or non-environment-free QZ1 model package")
    tokenizer = ByteConversationTokenizer.load(package / "tokenizer.json")
    config_payload = json.loads(
        (package / "model_config.json").read_text(encoding="utf-8")
    )
    model_config = QMiniLDLV4Config(**config_payload["model_config"])
    model = QZ1BrainMemory40M(model_config)
    parameter_count = model.parameter_count(trainable_only=False)
    if config_payload.get("actual_parameters") != parameter_count:
        raise ValueError("package architecture parameter count does not match model")
    if parameter_count != config_payload.get("target_parameters") and not (
        39_900_000 <= parameter_count <= 40_100_000
    ):
        raise ValueError("model parameter count is outside the approved 40M budget")

    if checkpoint_path is None:
        source = package / "initial_checkpoint.pt"
        payload = torch.load(source, map_location="cpu", weights_only=True)
        if (
            not isinstance(payload, dict)
            or payload.get("format") != "qz1-brain-memory-initial-checkpoint-v1"
            or payload.get("trained") is not False
            or payload.get("global_step") != 0
        ):
            raise ValueError("package initial checkpoint is not a clean step-zero model")
        trained = False
        step = 0
        expected_fingerprint = payload.get("tokenizer_fingerprint")
        model_state = payload.get("model_state")
        expected_config = payload.get("model_config")
        expected_count = payload.get("parameter_count")
    else:
        source = Path(checkpoint_path).expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(source)
        # weights_only=False is necessary for the saved Python RNG tuple.
        # Never load checkpoint files received from an untrusted source.
        payload = torch.load(source, map_location="cpu", weights_only=False)
        if (
            not isinstance(payload, dict)
            or payload.get("format") != "qz1-conversation-training-checkpoint-v1"
        ):
            raise ValueError("unsupported trained conversation checkpoint")
        trained = True
        step = payload.get("step")
        expected_fingerprint = payload.get("tokenizer_fingerprint")
        model_state = payload.get("model_state")
        expected_config = payload.get("model_config")
        expected_count = payload.get("parameter_count")
        if isinstance(step, bool) or not isinstance(step, int) or step <= 0:
            raise ValueError("trained checkpoint must have a positive optimizer step")

    if expected_fingerprint != tokenizer.fingerprint:
        raise ValueError("checkpoint tokenizer fingerprint mismatch")
    if expected_config != asdict(model.config):
        raise ValueError("checkpoint architecture configuration mismatch")
    if expected_count != parameter_count:
        raise ValueError("checkpoint parameter count mismatch")
    if not isinstance(model_state, dict):
        raise ValueError("checkpoint model state is missing or invalid")
    model.load_state_dict(model_state, strict=True)
    model.eval()
    training_status_path = package / "training_status.json"
    training_status = None
    if training_status_path.is_file():
        training_status = json.loads(
            training_status_path.read_text(encoding="utf-8")
        )
        if (
            not isinstance(training_status, dict)
            or training_status.get("format") != "qz1-training-status-v1"
        ):
            raise ValueError("unsupported training_status.json")
    checkpoint_digest = sha256_file(source)
    session_fingerprint = hashlib.sha256(
        (checkpoint_digest + ":" + tokenizer.fingerprint).encode("ascii")
    ).hexdigest()
    model.session_fingerprint = session_fingerprint
    validated = False
    validation_loss = None
    if trained and training_status is not None:
        best_relative = training_status.get("best_checkpoint")
        best_digest = training_status.get("best_checkpoint_sha256")
        latest_digest = training_status.get("latest_checkpoint_sha256")
        latest_relative = training_status.get("latest_checkpoint")
        source_is_best = (
            isinstance(best_relative, str)
            and source == (package / best_relative).resolve()
        )
        source_is_latest = (
            isinstance(latest_relative, str)
            and source == (package / latest_relative).resolve()
        )
        if source_is_best:
            if (
                not isinstance(best_digest, str)
                or checkpoint_digest != best_digest
            ):
                raise ValueError("best-validation checkpoint SHA-256 mismatch")
            validated = True
            candidate_loss = training_status.get("best_validation_loss")
            validation_loss = (
                float(candidate_loss)
                if isinstance(candidate_loss, (int, float))
                and not isinstance(candidate_loss, bool)
                and math.isfinite(float(candidate_loss))
                else None
            )
        elif source_is_latest:
            if (
                not isinstance(latest_digest, str)
                or checkpoint_digest != latest_digest
            ):
                raise ValueError("latest training checkpoint SHA-256 mismatch")
            last_validation = training_status.get("last_validation")
            validated = (
                isinstance(last_validation, dict)
                and last_validation.get("global_step") == step
            )
            if validated:
                candidate_loss = last_validation.get("loss")
                validation_loss = (
                    float(candidate_loss)
                    if isinstance(candidate_loss, (int, float))
                    and not isinstance(candidate_loss, bool)
                    and math.isfinite(float(candidate_loss))
                    else None
                )
    metadata = {
        "trained": trained,
        "validated": validated,
        "validation_loss": validation_loss,
        "step": step,
        "parameter_count": parameter_count,
        "integrity": integrity,
        "checkpoint_sha256": checkpoint_digest,
        "session_fingerprint": session_fingerprint,
        "checkpoint": str(source),
        "package_status": (
            training_status.get("status")
            if training_status is not None
            else manifest.get("package_status")
        ),
        "tokenizer_fingerprint": tokenizer.fingerprint,
    }
    return model, tokenizer, metadata


@dataclass(frozen=True)
class QZ1ChatResult:
    """One assistant response and the next conversation memory state."""

    text: str
    generated_token_ids: tuple[int, ...]
    prompt_token_count: int
    finished: bool
    memory_state: QZ1BrainMemoryState


class QZ1BrainMemoryGenerator:
    """Format chat messages and run recurrent autoregressive generation.

    This inference boundary is independent of any Environment. It does not
    execute ALU calls or external actions. Cognitive controller dispatch is
    deliberately disabled here until those heads have been trained and
    independently verified with Stage-2 traces.
    """

    def __init__(
        self,
        model: QZ1BrainMemory40M,
        tokenizer: Optional[ByteConversationTokenizer] = None,
    ) -> None:
        if not isinstance(model, QZ1BrainMemory40M):
            raise TypeError("model must be a QZ1BrainMemory40M instance")
        if tokenizer is None:
            tokenizer = ByteConversationTokenizer()
        if not isinstance(tokenizer, ByteConversationTokenizer):
            raise TypeError("tokenizer must be a ByteConversationTokenizer")
        if model.config.vocab_size != tokenizer.vocab_size:
            raise ValueError("model and tokenizer vocabulary sizes do not match")
        self.model = model
        self.tokenizer = tokenizer
        self._generator = QMiniLDLV4Generator(model)

    @torch.no_grad()
    def generate_reply(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        memory_state: Optional[QZ1BrainMemoryState] = None,
        max_new_tokens: int = 128,
        do_sample: bool = False,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 1.0,
    ) -> QZ1ChatResult:
        """Generate one assistant reply and return its explicit fast memory."""
        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be a positive integer")
        if memory_state is None:
            memory_state = self.model.initial_memory_state(batch_size=1)
        if not isinstance(memory_state, QZ1BrainMemoryState):
            raise TypeError("memory_state must be a QZ1BrainMemoryState")
        if memory_state.format != self.model.MEMORY_STATE_FORMAT:
            raise ValueError("unsupported Brain+Memory state format")
        if memory_state.model_fingerprint != self.model.session_fingerprint:
            raise ValueError(
                "conversation memory belongs to a different checkpoint/tokenizer"
            )
        if memory_state.batch_size not in (None, 1):
            raise ValueError("chat generation supports exactly one conversation per state")
        continuing_stream = any(
            state is not None for state in memory_state.layer_states
        )
        prompt_ids = self.tokenizer.encode_prompt(
            messages,
            add_bos=not continuing_stream,
        )
        device = next(self.model.parameters()).device
        memory_state = memory_state.to(device)
        input_ids = torch.tensor(
            [prompt_ids], dtype=torch.long, device=device
        )
        config = GenerationConfig(
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            eos_token_id=SPECIAL_TOKEN_IDS["message_end"],
            pad_token_id=SPECIAL_TOKEN_IDS["pad"],
            allowed_token_ids=tuple(range(256)) + (
                SPECIAL_TOKEN_IDS["message_end"],
            ),
        )

        was_training = self.model.training
        self.model.eval()
        try:
            result = self._generator.generate(
                input_ids,
                config,
                initial_states=memory_state.layer_states,
            )
        finally:
            self.model.train(was_training)

        ids = tuple(int(value) for value in result.new_tokens[0].detach().cpu().tolist())
        next_state = QZ1BrainMemoryState(
            format=self.model.MEMORY_STATE_FORMAT,
            batch_size=1,
            layer_states=tuple(result.states),
            model_fingerprint=self.model.session_fingerprint,
        )
        if not bool(result.finished[0].item()):
            # Max-token truncation must not leave the recurrent stream inside
            # an unfinished assistant message. Close the message in memory;
            # the forced delimiter is not shown as generated natural text.
            closing = torch.tensor(
                [[SPECIAL_TOKEN_IDS["message_end"]]],
                dtype=torch.long,
                device=device,
            )
            closed = self.model.forward_with_memory_state(
                closing,
                next_state,
            )
            next_state = closed.memory_state
        text = self.tokenizer.decode(ids, skip_special_tokens=True)
        return QZ1ChatResult(
            text=text,
            generated_token_ids=ids,
            prompt_token_count=len(prompt_ids),
            finished=bool(result.finished[0].item()),
            memory_state=next_state,
        )


__all__ = [
    "load_qz1_model_from_package",
    "QZ1BrainMemoryGenerator",
    "QZ1ChatResult",
]
