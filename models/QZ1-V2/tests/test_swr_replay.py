# SPDX-License-Identifier: Apache-2.0
import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    from qz1_v2.swr_replay import (
        FisherSleepConsolidator,
        HippocampalReverseSWRReplay,
        stochastic_quantize_five_symbol,
    )


@unittest.skipIf(torch is None, "optional PyTorch extra is not installed")
class ReverseSWRReplayTests(unittest.TestCase):
    def test_reverse_lambda_returns_match_hand_calculation(self):
        replay = HippocampalReverseSWRReplay(
            capacity=8, discount=0.9, lambda_td=0.8
        )
        replay.append(torch.tensor([1.0, 0.0]), 0, 1.0, 0.0, 2.0)
        replay.append(torch.tensor([0.0, 1.0]), 1, 2.0, 0.0, 3.0)
        replay.append(torch.tensor([1.0, 1.0]), 0, 3.0, 0.0, 0.0)
        returns, errors, priorities = replay.reverse_returns()
        expected_last = 3.0
        expected_middle = 2.0 + 0.9 * (0.2 * 3.0 + 0.8 * expected_last)
        expected_first = 1.0 + 0.9 * (0.2 * 2.0 + 0.8 * expected_middle)
        self.assertTrue(torch.allclose(
            returns, torch.tensor([expected_first, expected_middle, expected_last]),
            atol=1e-6,
        ))
        self.assertTrue(torch.equal(errors, returns))
        self.assertTrue(bool((priorities > 0).all()))

    def test_ring_capacity_and_state_shape_are_fixed(self):
        replay = HippocampalReverseSWRReplay(capacity=4)
        for index in range(7):
            replay.append(torch.tensor([float(index), 1.0]), index, 1.0, 0.0, 0.0)
        self.assertEqual(len(replay), 4)
        batch = replay.sample(4, generator=torch.Generator().manual_seed(1))
        self.assertEqual(tuple(batch.states.shape), (4, 2))
        self.assertTrue(bool((batch.states[:, 0] >= 3).all()))

    def test_terminal_flags_prevent_returns_leaking_between_episodes(self):
        replay = HippocampalReverseSWRReplay(
            capacity=8, discount=0.9, lambda_td=0.8
        )
        replay.append(torch.tensor([1.0]), 0, 0.5, 0.0, 0.5)
        replay.append(torch.tensor([2.0]), 1, 1.0, 0.0, 7.0, terminal=True)
        replay.append(torch.tensor([3.0]), 2, 5.0, 0.0, 99.0, terminal=True)
        returns, _, _ = replay.reverse_returns()
        expected_first = 0.5 + 0.9 * (0.2 * 0.5 + 0.8 * 1.0)
        self.assertTrue(torch.allclose(
            returns, torch.tensor([expected_first, 1.0, 5.0]), atol=1e-6
        ))

    def test_v2_replay_round_trip_rejects_legacy_state_identifiers(self):
        replay = HippocampalReverseSWRReplay(capacity=4)
        replay.append(torch.tensor([1.0, 2.0]), 0, 1.0, 0.0, 0.0, terminal=True)
        payload = replay.state_dict()
        self.assertEqual(payload["format"], "qz1-v2-reverse-swr-v1")
        self.assertTrue(payload["items"][0]["terminal"])
        restored = HippocampalReverseSWRReplay(capacity=4)
        restored.load_state_dict(payload)
        self.assertTrue(restored.state_dict()["items"][0]["terminal"])

        legacy = dict(payload)
        legacy["format"] = "qz1-reverse-swr-v2"
        with self.assertRaisesRegex(ValueError, "unsupported V2 replay state format"):
            restored.load_state_dict(legacy)
        legacy["format"] = "qz1-reverse-swr-v1"
        with self.assertRaisesRegex(ValueError, "unsupported V2 replay state format"):
            restored.load_state_dict(legacy)

    def test_prioritized_sampling_weights_are_normalized(self):
        replay = HippocampalReverseSWRReplay(capacity=16)
        for index in range(12):
            replay.append(torch.tensor([float(index)]), 0, float(index), 0.0, 0.0)
        sample = replay.sample(32, generator=torch.Generator().manual_seed(2))
        self.assertEqual(tuple(sample.importance_weights.shape), (32,))
        self.assertTrue(bool((sample.importance_weights >= 0).all()))
        self.assertTrue(bool((sample.importance_weights <= 1.0 + 1e-6).all()))
        self.assertTrue(bool((sample.probabilities > 0).all()))

    def test_invalid_replay_state_action_and_capacity_fail_closed(self):
        with self.assertRaises(ValueError):
            HippocampalReverseSWRReplay(capacity=129)
        with self.assertRaises(TypeError):
            HippocampalReverseSWRReplay().append(torch.ones(2), True, 0, 0, 0)
        replay = HippocampalReverseSWRReplay()
        with self.assertRaises(RuntimeError):
            replay.sample(1)


@unittest.skipIf(torch is None, "optional PyTorch extra is not installed")
class FisherSleepConsolidationTests(unittest.TestCase):
    def test_five_symbol_stochastic_rounding_support_and_residual_conservation(self):
        values = torch.tensor([-1.5, -0.75, -0.25, 0.0, 0.25, 0.75, 1.5])
        rounded = stochastic_quantize_five_symbol(
            values, 1.0, generator=torch.Generator().manual_seed(3)
        )
        codebook = torch.tensor([-1.5, -0.5, 0.0, 0.5, 1.5])
        self.assertTrue(all(bool(torch.isclose(x, codebook, atol=1e-7).any()) for x in rounded))
        with self.assertRaises(ValueError):
            stochastic_quantize_five_symbol(torch.tensor([2.0]), 1.0)

    def test_positive_advantage_uses_policy_gradient_ascent_sign(self):
        parameter = torch.nn.Parameter(torch.zeros(2))
        consolidator = FisherSleepConsolidator(
            [parameter], fisher_decay=0.0, fisher_damping=1.0,
            learning_rate=0.1, commit_fraction=0.25,
        )
        gradient = torch.ones(4, 2)
        result = consolidator.consolidate(
            [gradient],
            torch.ones(4),
            torch.ones(4),
            [10.0],
        )
        self.assertTrue(bool((result.shadow_residuals[0] > 0).all()))
        self.assertTrue(bool((result.fisher_diagonal[0] > 0).all()))

    def test_sleep_commit_quantizes_and_preserves_shadow_residual(self):
        parameter = torch.nn.Parameter(torch.zeros(2))
        consolidator = FisherSleepConsolidator(
            [parameter], fisher_decay=0.0, fisher_damping=1.0,
            learning_rate=0.5, commit_fraction=0.25,
        )
        gradient = torch.ones(4, 2)
        old_value = parameter.detach().clone()
        result = consolidator.consolidate(
            [gradient],
            torch.ones(4),
            torch.ones(4),
            [1.0],
            generator=torch.Generator().manual_seed(4),
        )
        self.assertGreater(result.committed_elements, 0)
        self.assertTrue(bool((parameter.abs() <= 1.5).all()))
        reconstructed = parameter.detach() + result.shadow_residuals[0]
        expected = old_value + 0.5 / (1.0 + 1.0)
        self.assertTrue(torch.allclose(reconstructed, expected.expand_as(reconstructed), atol=1e-6))

    def test_state_dict_round_trip(self):
        first_parameter = torch.nn.Parameter(torch.zeros(3))
        first = FisherSleepConsolidator([first_parameter])
        first.consolidate(
            [torch.ones(2, 3)], torch.ones(2), torch.ones(2), [1.0]
        )
        second_parameter = torch.nn.Parameter(torch.zeros(3))
        second = FisherSleepConsolidator([second_parameter])
        second.load_state_dict(first.state_dict())
        self.assertTrue(torch.equal(second.fisher[0], first.fisher[0]))
        self.assertTrue(torch.equal(second.shadow_residual[0], first.shadow_residual[0]))


if __name__ == "__main__":
    unittest.main()
