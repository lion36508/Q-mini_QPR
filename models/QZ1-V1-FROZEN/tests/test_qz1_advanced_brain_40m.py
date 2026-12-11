# SPDX-License-Identifier: Apache-2.0
"""Correctness tests for the integrated advanced QZ1 Brain wrapper."""
from __future__ import annotations

import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    from qz1.advanced_brain_40m import (
        CausalBytePatchEncoder,
        QZ1AdvancedBrain40M,
    )
    from qz1.brain_memory_40m import QZ1BrainMemory40M
    from qz1.v4 import QMiniLDLV4Config


@unittest.skipIf(torch is None, "optional PyTorch extra is not installed")
class QZ1AdvancedBrainTests(unittest.TestCase):
    def small_brain(self):
        config = QMiniLDLV4Config(
            vocab_size=272,
            model_dim=32,
            num_layers=1,
            num_heads=2,
            key_dim=8,
            value_dim=8,
            ffn_multiplier=2.0,
            register_count=4,
            numeric_max_digits=8,
            power_law_poles=0,
            tie_embeddings=True,
        )
        return QZ1BrainMemory40M(config, enforce_40m_budget=False)

    def test_byte_patch_is_causal_and_preserves_shape(self):
        encoder = CausalBytePatchEncoder(32, vocab_size=272, byte_dim=8)
        tokens = torch.tensor([[65, 66, 67, 68, 69, 70, 256, 71]], dtype=torch.long)
        features = encoder(tokens)
        self.assertEqual(tuple(features.shape), (1, 8, 32))
        self.assertEqual(float(features[:, :4].abs().sum()), 0.0)
        self.assertGreater(float(features[:, 4:6].abs().sum()), 0.0)
        self.assertEqual(float(features[:, 7].abs().sum()), 0.0)

        first_features, tail = encoder(tokens[:, :4], return_state=True)
        second_features, final_tail = encoder(
            tokens[:, 4:], tail, return_state=True
        )
        torch.testing.assert_close(
            torch.cat((first_features, second_features), dim=1), features
        )
        self.assertEqual(tuple(final_tail.shape), (1, 4))
        torch.testing.assert_close(final_tail, tokens[:, -4:])

        changed_future = tokens.clone()
        changed_future[:, 7] = 72
        changed_features = encoder(changed_future)
        torch.testing.assert_close(features[:, :7], changed_features[:, :7])

    def test_byte_tail_ignores_right_padding_for_each_batch_item(self):
        encoder = CausalBytePatchEncoder(32, vocab_size=272, byte_dim=8)
        tokens = torch.tensor([
            [65, 66, 67, 68, 256, 256],
            [70, 71, 72, 256, 256, 256],
        ], dtype=torch.long)
        mask = torch.tensor([
            [True, True, True, True, False, False],
            [True, True, True, False, False, False],
        ])
        _, tail = encoder(tokens, valid_mask=mask, return_state=True)
        torch.testing.assert_close(
            tail,
            torch.tensor([
                [65, 66, 67, 68],
                [272, 70, 71, 72],
            ], dtype=torch.long),
        )
        next_bytes = torch.tensor([[73], [73]], dtype=torch.long)
        next_features = encoder(next_bytes, tail)
        self.assertGreater(float(next_features.abs().sum()), 0.0)

    def test_integrated_brain_runs_all_memory_paths_and_returns_state(self):
        model = QZ1AdvancedBrain40M(
            self.small_brain(),
            sparse_banks=4,
            active_banks=2,
            powerlaw_poles=2,
            hopfield_capacity=8,
            latent_steps=3,
        )
        token_ids = torch.tensor([
            [257, 65, 66, 67, 68, 69],
            [257, 70, 71, 72, 73, 74],
        ], dtype=torch.long)
        labels = token_ids.clone()
        mask = torch.ones_like(token_ids, dtype=torch.bool)
        state = model.initial_memory_state(2, device="cpu")
        image_input = torch.rand(2, 3, 32, 32)
        audio_input = torch.randn(2, 256) * 0.05
        first = model.forward_with_memory_state(
            token_ids, state, labels=labels, attention_mask=mask,
            images=image_input, audio_waveform=audio_input,
        )
        self.assertEqual(tuple(first.output.logits.shape), (2, 6, 272))
        self.assertTrue(torch.isfinite(first.output.loss))
        self.assertEqual(first.memory_state.step, 1)
        self.assertEqual(tuple(first.memory_state.byte_tail.shape), (2, 4))
        torch.testing.assert_close(first.memory_state.byte_tail, token_ids[:, -4:])
        self.assertEqual(tuple(first.memory_state.sparse_state.shape), (2, 4, 2, 8, 8))
        self.assertEqual(tuple(first.memory_state.powerlaw_state.shape), (2, 2, 2, 8, 8))
        self.assertEqual(tuple(first.memory_state.hopfield_state.keys.shape), (2, 8, 32))
        self.assertEqual(tuple(first.output.conflict.energy.shape), (2,))
        self.assertEqual(tuple(first.output.plan.plan_state.shape), (2, 32))
        self.assertEqual(tuple(first.output.environment_action_logits.shape), (2, 5))
        self.assertEqual(tuple(first.output.environment_value.shape), (2,))
        self.assertEqual(tuple(first.output.thought_steps.shape), (2,))
        self.assertTrue(bool((first.output.thought_steps >= 3).all()))
        self.assertTrue(bool((first.output.thought_steps <= 8).all()))
        self.assertEqual(tuple(first.output.modality_flags.shape), (2, 2))

        first.output.loss.backward()
        self.assertIsNotNone(model.sparse_memory.router.weight.grad)
        self.assertIsNotNone(model.powerlaw_memory.output_projection.weight.grad)
        self.assertIsNotNone(model.planner.bridge_projection.weight.grad)
        self.assertIsNotNone(model.byte_patch.projection.weight.grad)
        self.assertIsNotNone(model.image_sensor.encoder[0].weight.grad)
        self.assertIsNotNone(model.audio_sensor.encoder[0].weight.grad)

        second = model.forward_with_memory_state(
            token_ids, first.memory_state.detach(), labels=labels, attention_mask=mask
        )
        self.assertEqual(second.memory_state.step, 2)
        self.assertTrue(torch.isfinite(second.output.logits).all())

    def test_migration_builder_preserves_base_weights_and_serializes_advanced_state(self):
        import hashlib
        import json
        import sys
        import tempfile
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        sys.path.insert(0, str(root / "scripts"))
        try:
            from upgrade_qz1_40m_advanced_package import _create_advanced_checkpoint
        finally:
            sys.path.pop(0)

        config = QMiniLDLV4Config(
            vocab_size=272,
            model_dim=32,
            num_layers=1,
            num_heads=2,
            key_dim=8,
            value_dim=8,
            ffn_multiplier=2.0,
            register_count=4,
            numeric_max_digits=8,
            power_law_poles=0,
            tie_embeddings=True,
        )
        base = QZ1BrainMemory40M(config, enforce_40m_budget=False)
        fingerprint = "a" * 64
        with tempfile.TemporaryDirectory() as temporary:
            package = Path(temporary) / "model"
            training = Path(temporary) / "training"
            package.mkdir()
            training.mkdir()
            source = package / "initial_checkpoint.pt"
            torch.save({
                "format": "qz1-brain-memory-initial-weights-v1",
                "architecture": "QZ1-Brain-Memory-40M",
                "model_config": config.__dict__,
                "parameter_count": base.parameter_count(trainable_only=False),
                "tokenizer_fingerprint": fingerprint,
                "model_state": base.state_dict(),
            }, source)
            before = hashlib.sha256(source.read_bytes()).hexdigest()
            result = _create_advanced_checkpoint(package, training, 123, "b" * 64)
            payload = torch.load(
                package / "advanced_initial_checkpoint.pt",
                map_location="cpu",
                weights_only=True,
            )
            migrated = QZ1AdvancedBrain40M(
                QZ1BrainMemory40M(config, enforce_40m_budget=False)
            )
            migrated.load_state_dict(payload["model_state"], strict=True)
            self.assertEqual(result["base_parameter_count"], base.parameter_count(trainable_only=False))
            self.assertGreater(result["advanced_parameter_count"], result["base_parameter_count"])
            self.assertEqual(payload["base_training_step"], 0)
            self.assertEqual(payload["tokenizer_fingerprint"], fingerprint)
            self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), before)

    def test_migration_uses_latest_hash_authenticated_stage1_checkpoint(self):
        import hashlib
        import json
        import sys
        import tempfile
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        sys.path.insert(0, str(root / "scripts"))
        try:
            from upgrade_qz1_40m_advanced_package import _create_advanced_checkpoint
        finally:
            sys.path.pop(0)

        config = QMiniLDLV4Config(
            vocab_size=272,
            model_dim=32,
            num_layers=1,
            num_heads=2,
            key_dim=8,
            value_dim=8,
            ffn_multiplier=2.0,
            register_count=4,
            numeric_max_digits=8,
            power_law_poles=0,
            tie_embeddings=True,
        )
        base = QZ1BrainMemory40M(config, enforce_40m_budget=False)
        trained_state = {name: value.detach().clone() + 0.001 for name, value in base.state_dict().items()}
        fingerprint = "c" * 64
        with tempfile.TemporaryDirectory() as temporary:
            root_dir = Path(temporary)
            package = root_dir / "model"
            training = root_dir / "training"
            package.mkdir()
            training.mkdir()
            torch.save({
                "format": "qz1-brain-memory-initial-weights-v1",
                "architecture": "QZ1-Brain-Memory-40M",
                "model_config": config.__dict__,
                "parameter_count": base.parameter_count(trainable_only=False),
                "tokenizer_fingerprint": fingerprint,
                "model_state": base.state_dict(),
            }, package / "initial_checkpoint.pt")
            (training / "checkpoints").mkdir()
            checkpoint_path = training / "checkpoints" / "latest_checkpoint.pt"
            torch.save({
                "format": "qz1-conversation-training-checkpoint-v1",
                "model_config": config.__dict__,
                "parameter_count": base.parameter_count(trainable_only=False),
                "tokenizer_fingerprint": fingerprint,
                "step": 7,
                "model_state": trained_state,
            }, checkpoint_path)
            checkpoint_digest = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
            (training / "training_status.json").write_text(json.dumps({
                "format": "qz1-training-status-v1",
                "model_package_manifest_sha256": "d" * 64,
                "global_step": 7,
                "latest_checkpoint": "checkpoints/latest_checkpoint.pt",
                "latest_checkpoint_sha256": checkpoint_digest,
            }), encoding="utf-8")
            result = _create_advanced_checkpoint(
                package, training, 321, "d" * 64
            )
            payload = torch.load(
                package / "advanced_initial_checkpoint.pt",
                map_location="cpu",
                weights_only=True,
            )
            self.assertEqual(result["base_training_step"], 7)
            self.assertEqual(payload["base_training_step"], 7)
            self.assertEqual(
                payload["base_checkpoint_sha256"], checkpoint_digest
            )
            for name, value in trained_state.items():
                torch.testing.assert_close(
                    payload["model_state"][f"base.{name}"], value
                )

    def test_legacy_stage1_launcher_rejects_advanced_package(self):
        import sys
        import tempfile
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        sys.path.insert(0, str(root / "scripts"))
        try:
            from run_qz1_40m_cpu_stage1 import _assert_base_40m_package
        finally:
            sys.path.pop(0)
        with tempfile.TemporaryDirectory() as temporary:
            package = Path(temporary)
            (package / "advanced_initial_checkpoint.pt").write_bytes(b"advanced")
            with self.assertRaisesRegex(RuntimeError, "legacy base-only"):
                _assert_base_40m_package({}, package)
            with self.assertRaisesRegex(RuntimeError, "legacy base-only"):
                _assert_base_40m_package({"advanced_integration": {}}, package / "missing")

    def test_terminal_experience_is_preserved_in_advanced_replay_state(self):
        model = QZ1AdvancedBrain40M(
            self.small_brain(),
            sparse_banks=4,
            active_banks=2,
            powerlaw_poles=2,
            hopfield_capacity=8,
            latent_steps=3,
        )
        model.record_experience(
            torch.ones(32), 2, 1.0, 0.0, 0.0, terminal=True
        )
        replay = model.replay_state_dict()
        self.assertEqual(replay["format"], "qz1-reverse-swr-v2")
        self.assertTrue(replay["items"][0]["terminal"])
        restored = QZ1AdvancedBrain40M(
            self.small_brain(),
            sparse_banks=4,
            active_banks=2,
            powerlaw_poles=2,
            hopfield_capacity=8,
            latent_steps=3,
        )
        restored.load_replay_state_dict(replay)
        returns, _, _ = restored.replay_targets()
        self.assertTrue(torch.equal(returns, torch.tensor([1.0])))

    def test_memory_state_moves_devices_and_resets_without_changing_weights(self):
        model = QZ1AdvancedBrain40M(
            self.small_brain(),
            sparse_banks=4,
            active_banks=2,
            powerlaw_poles=2,
            hopfield_capacity=8,
            latent_steps=3,
        )
        before = {name: value.detach().clone() for name, value in model.state_dict().items()}
        state = model.initial_memory_state(1, device="cpu")
        reset = model.reset_memory_state(1, device="cpu")
        self.assertEqual(reset.step, 0)
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, before[name])
        restored = state.to("cpu")
        self.assertEqual(restored.hopfield_state.keys.shape, state.hopfield_state.keys.shape)
        torch.testing.assert_close(restored.byte_tail, state.byte_tail)
        self.assertEqual(restored.base_state.format, state.base_state.format)


if __name__ == "__main__":
    unittest.main()
