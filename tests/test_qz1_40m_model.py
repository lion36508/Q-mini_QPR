# SPDX-License-Identifier: Apache-2.0
import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    from qz1.brain_memory_40m import (
        EXPECTED_PARAMETER_COUNT,
        MAXIMUM_PARAMETERS,
        MINIMUM_PARAMETERS,
        QZ1BrainMemory40M,
        build_qz1_40m_model,
        qz1_40m_config,
    )
    from qz1.v4 import QMiniLDLV4Config


@unittest.skipIf(torch is None, "optional PyTorch extra is not installed")
class QZ1BrainMemory40MTests(unittest.TestCase):
    def test_default_model_is_approximately_40m_and_tied(self):
        model = build_qz1_40m_model(seed=99)
        count = model.parameter_count()
        self.assertTrue(all(parameter.device.type == "cpu" for parameter in model.parameters()))
        self.assertTrue(all(parameter.dtype == torch.float32 for parameter in model.parameters()))
        self.assertGreaterEqual(count, MINIMUM_PARAMETERS)
        self.assertLessEqual(count, MAXIMUM_PARAMETERS)
        self.assertEqual(count, EXPECTED_PARAMETER_COUNT)
        self.assertIs(model.core.token_embedding.weight, model.core.lm_head.weight)
        self.assertEqual(model.config.model_dim, 512)
        self.assertEqual(model.config.num_layers, 16)
        self.assertGreater(model.memory_state_bytes_per_stream_fp32, 0)
        self.assertFalse(model.component_manifest()["environment"]["included"])

    def test_builder_forces_cpu_even_when_global_default_device_is_not_cpu(self):
        if not hasattr(torch, "set_default_device"):
            self.skipTest("this PyTorch version has no set_default_device")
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
            tie_embeddings=True,
        )
        original_device = torch.get_default_device()
        try:
            torch.set_default_device("meta")
            model = build_qz1_40m_model(
                seed=901,
                config=config,
                enforce_40m_budget=False,
            )
            self.assertTrue(all(
                parameter.device.type == "cpu"
                for parameter in model.parameters()
            ))
        finally:
            torch.set_default_device(original_device)

    def test_memory_state_is_explicit_and_resettable(self):
        config = QMiniLDLV4Config(
            vocab_size=272,
            model_dim=32,
            num_layers=2,
            num_heads=2,
            key_dim=8,
            value_dim=8,
            ffn_multiplier=2.0,
            register_count=4,
            numeric_max_digits=8,
            tie_embeddings=True,
        )
        model = QZ1BrainMemory40M(config, enforce_40m_budget=False)
        state = model.initial_memory_state(batch_size=1)
        self.assertEqual(state.format, model.MEMORY_STATE_FORMAT)
        self.assertEqual(state.batch_size, 1)
        self.assertEqual(state.layer_states, (None, None))
        self.assertEqual(model.reset_memory_state(batch_size=1).layer_states, (None, None))

        input_ids = torch.tensor([[257, 259, 263, 72]], dtype=torch.long)
        run = model.forward_with_memory_state(input_ids, state)
        output = run.output
        self.assertEqual(tuple(output.logits.shape), (1, 4, 272))
        self.assertEqual(len(output.states), 2)
        self.assertEqual(run.memory_state.format, model.MEMORY_STATE_FORMAT)
        self.assertEqual(run.memory_state.batch_size, 1)
        snapshot = run.memory_state.state_dict()
        restored_state = type(state).from_state_dict(snapshot)
        self.assertEqual(restored_state.format, model.MEMORY_STATE_FORMAT)
        self.assertEqual(restored_state.batch_size, 1)
        for actual, restored in zip(
            run.memory_state.layer_states, restored_state.layer_states
        ):
            torch.testing.assert_close(actual.cpu(), restored)
        for layer_state in run.memory_state.layer_states:
            self.assertEqual(tuple(layer_state.shape), (1, 2, 8, 8))
        self.assertEqual(model.memory_state_bytes_per_stream_fp32, 2 * 2 * 8 * 8 * 4)
        with self.assertRaisesRegex(ValueError, 'unsupported Brain\+Memory state format'):
            model.forward_with_memory_state(
                input_ids,
                type(state)(format='old-state', batch_size=1, layer_states=(None, None)),
            )

    def test_builder_is_deterministic_without_mutating_global_rng(self):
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
            tie_embeddings=True,
        )
        torch.manual_seed(1701)
        expected = torch.rand(4)
        torch.manual_seed(1701)
        first = build_qz1_40m_model(seed=88, config=config, enforce_40m_budget=False)
        actual = torch.rand(4)
        second = build_qz1_40m_model(seed=88, config=config, enforce_40m_budget=False)
        self.assertTrue(torch.equal(expected, actual))
        for name, value in first.state_dict().items():
            torch.testing.assert_close(value, second.state_dict()[name])

    def test_memory_state_snapshot_round_trip_and_rejects_non_finite_values(self):
        config = QMiniLDLV4Config(
            vocab_size=272,
            model_dim=32,
            num_layers=2,
            num_heads=2,
            key_dim=8,
            value_dim=8,
            ffn_multiplier=2.0,
            register_count=4,
            numeric_max_digits=8,
            tie_embeddings=True,
        )
        model = QZ1BrainMemory40M(config, enforce_40m_budget=False)
        token_ids = torch.tensor([[257, 259, 262, 72]], dtype=torch.long)
        first = model.forward_with_memory_state(
            token_ids, model.initial_memory_state(batch_size=1)
        )
        payload = first.memory_state.state_dict()
        restored = type(first.memory_state).from_state_dict(payload)
        self.assertEqual(restored.format, model.MEMORY_STATE_FORMAT)
        second = model.forward_with_memory_state(token_ids, restored)
        self.assertEqual(tuple(second.output.logits.shape), (1, 4, 272))

        corrupt = dict(payload)
        corrupt["layer_states"] = list(payload["layer_states"])
        corrupt["layer_states"][0] = torch.full_like(
            corrupt["layer_states"][0], float("nan")
        )
        with self.assertRaisesRegex(ValueError, "contains NaN or Inf"):
            type(first.memory_state).from_state_dict(corrupt)

    def test_memory_state_is_bound_to_exact_checkpoint_identity(self):
        config = QMiniLDLV4Config(
            vocab_size=272,
            model_dim=32,
            num_layers=2,
            num_heads=2,
            key_dim=8,
            value_dim=8,
            ffn_multiplier=2.0,
            register_count=4,
            numeric_max_digits=8,
            tie_embeddings=True,
        )
        first = QZ1BrainMemory40M(config, enforce_40m_budget=False)
        second = QZ1BrainMemory40M(config, enforce_40m_budget=False)
        first.session_fingerprint = "a" * 64
        second.session_fingerprint = "b" * 64
        state = first.initial_memory_state(batch_size=1)
        self.assertEqual(state.model_fingerprint, "a" * 64)
        with self.assertRaisesRegex(ValueError, "different model checkpoint"):
            second.forward_with_memory_state(
                torch.tensor([[257, 259, 262, 72]], dtype=torch.long),
                state,
            )

        restored = type(state).from_state_dict(state.state_dict())
        self.assertEqual(restored.model_fingerprint, "a" * 64)

    def test_config_has_no_optional_power_law_or_environment_component(self):
        config = qz1_40m_config()
        self.assertEqual(config.power_law_poles, 0)
        self.assertFalse(config.debug_checks)
        model = QZ1BrainMemory40M(config)
        self.assertFalse(any("environment" in name.lower() for name, _ in model.named_modules()))


if __name__ == "__main__":
    unittest.main()
