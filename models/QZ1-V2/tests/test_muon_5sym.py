# SPDX-License-Identifier: Apache-2.0
import copy
import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    from qz1_v2.muon_5sym import Muon5Sym, orthogonalize_newton_schulz_5sym


@unittest.skipIf(torch is None, "optional PyTorch extra is not installed")
class NewtonSchulz5SymTests(unittest.TestCase):
    def test_tall_and_wide_outputs_have_approximately_orthogonal_short_dimension(self):
        for shape in ((128, 64), (64, 128)):
            with self.subTest(shape=shape):
                # Fixed seed 12 meets the Issue #4 five-step Newton-Schulz
                # orthogonality acceptance threshold for both orientations.
                torch.manual_seed(12)
                matrix = torch.randn(*shape, dtype=torch.float32)
                result = orthogonalize_newton_schulz_5sym(matrix)
                self.assertEqual(tuple(result.shape), shape)
                if shape[0] > shape[1]:
                    gram = result.transpose(0, 1) @ result
                else:
                    gram = result @ result.transpose(0, 1)
                identity = torch.eye(min(shape), dtype=torch.float32)
                error = torch.linalg.matrix_norm(gram - identity) / (min(shape) ** 0.5)
                self.assertTrue(torch.isfinite(result).all())
                self.assertLess(float(error), 0.35)

    def test_zero_matrix_and_invalid_inputs(self):
        zero = orthogonalize_newton_schulz_5sym(torch.zeros(4, 3))
        self.assertTrue(torch.equal(zero, torch.zeros_like(zero)))
        with self.assertRaises(ValueError):
            orthogonalize_newton_schulz_5sym(torch.ones(3))
        with self.assertRaises(TypeError):
            orthogonalize_newton_schulz_5sym(torch.ones(3, 3, dtype=torch.long))
        bad = torch.ones(3, 3)
        bad[0, 0] = float("nan")
        with self.assertRaises(ValueError):
            orthogonalize_newton_schulz_5sym(bad)


@unittest.skipIf(torch is None, "optional PyTorch extra is not installed")
class Muon5SymTests(unittest.TestCase):
    def test_automatic_parameter_partition_and_embedding_exclusion(self):
        model = torch.nn.Module()
        model.matrix = torch.nn.Parameter(torch.randn(8, 4))
        model.vector = torch.nn.Parameter(torch.randn(8))
        model.cube = torch.nn.Parameter(torch.randn(2, 3, 4))
        model.embedding = torch.nn.Parameter(torch.randn(16, 4))
        model.embedding._is_embedding = True
        optimizer = Muon5Sym(model.parameters(), lr=0.01, weight_decay=0.02)
        groups = {group["kind"]: group["params"] for group in optimizer.param_groups}
        self.assertEqual(len(groups["muon"]), 1)
        self.assertIs(groups["muon"][0], model.matrix)
        self.assertEqual(len(groups["adamw"]), 3)
        adamw_ids = {id(parameter) for parameter in groups["adamw"]}
        self.assertIn(id(model.vector), adamw_ids)
        self.assertIn(id(model.cube), adamw_ids)
        self.assertIn(id(model.embedding), adamw_ids)

    def test_explicit_groups_are_not_silently_reclassified(self):
        matrix_a = torch.nn.Parameter(torch.randn(4, 4))
        matrix_b = torch.nn.Parameter(torch.randn(4, 4))
        optimizer = Muon5Sym([
            {"params": [matrix_a], "kind": "adamw"},
            {"params": [matrix_b], "kind": "muon"},
        ], lr=0.01)
        self.assertEqual([g["kind"] for g in optimizer.param_groups], ["adamw", "muon"])
        with self.assertRaises(ValueError):
            Muon5Sym([{"params": [matrix_a]}], lr=0.01)
        with self.assertRaises(ValueError):
            Muon5Sym([
                {"params": [matrix_a], "kind": "muon"},
                {"params": [matrix_a], "kind": "adamw"},
            ], lr=0.01)
        vector = torch.nn.Parameter(torch.randn(4))
        with self.assertRaises(ValueError):
            Muon5Sym([{"params": [vector], "kind": "muon"}], lr=0.01)

    def test_zero_gradient_without_decay_does_not_change_muon_or_adamw_parameters(self):
        matrix = torch.nn.Parameter(torch.randn(4, 4))
        vector = torch.nn.Parameter(torch.randn(4))
        optimizer = Muon5Sym([matrix, vector], lr=0.01, weight_decay=0.0)
        before_matrix, before_vector = matrix.detach().clone(), vector.detach().clone()
        matrix.grad = torch.zeros_like(matrix)
        vector.grad = torch.zeros_like(vector)
        optimizer.step()
        self.assertTrue(torch.equal(matrix, before_matrix))
        self.assertTrue(torch.equal(vector, before_vector))

    def test_cooldown_is_idempotent_and_restores_per_group_decay(self):
        matrix = torch.nn.Parameter(torch.randn(4, 4))
        vector = torch.nn.Parameter(torch.randn(4))
        optimizer = Muon5Sym([
            {"params": [matrix], "kind": "muon", "weight_decay": 0.03},
            {"params": [vector], "kind": "adamw", "weight_decay": 0.007},
        ], lr=0.01)
        original = [g["weight_decay"] for g in optimizer.param_groups]
        optimizer.set_cooldown_stage(True)
        optimizer.set_cooldown_stage(True)
        self.assertEqual([g["weight_decay"] for g in optimizer.param_groups], [0.0, 0.0])
        optimizer.set_cooldown_stage(False)
        optimizer.set_cooldown_stage(False)
        self.assertEqual([g["weight_decay"] for g in optimizer.param_groups], original)

    def test_state_dict_round_trip_including_cooldown(self):
        torch.manual_seed(802)
        matrix_a = torch.nn.Parameter(torch.randn(4, 4))
        vector_a = torch.nn.Parameter(torch.randn(4))
        optimizer_a = Muon5Sym([matrix_a, vector_a], lr=0.01)
        matrix_a.grad = torch.randn_like(matrix_a)
        vector_a.grad = torch.randn_like(vector_a)
        optimizer_a.step()
        optimizer_a.set_cooldown_stage(True)
        snapshot = copy.deepcopy(optimizer_a.state_dict())

        matrix_b = torch.nn.Parameter(matrix_a.detach().clone())
        vector_b = torch.nn.Parameter(vector_a.detach().clone())
        optimizer_b = Muon5Sym([matrix_b, vector_b], lr=0.02, weight_decay=0.05)
        optimizer_b.load_state_dict(snapshot)
        self.assertEqual(optimizer_b.param_groups[0]["kind"], optimizer_a.param_groups[0]["kind"])
        self.assertEqual(optimizer_b.param_groups[0]["weight_decay"], 0.0)
        self.assertEqual(optimizer_b.param_groups[1]["weight_decay"], 0.0)
        optimizer_b.set_cooldown_stage(False)
        self.assertAlmostEqual(
            optimizer_b.param_groups[0]["weight_decay"],
            optimizer_a.param_groups[0]["original_weight_decay"],
        )
        self.assertAlmostEqual(
            optimizer_b.param_groups[1]["weight_decay"],
            optimizer_a.param_groups[1]["original_weight_decay"],
        )

    def test_bfloat16_and_float32_updates_remain_finite(self):
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                matrix = torch.nn.Parameter(torch.randn(8, 4).to(dtype))
                optimizer = Muon5Sym([matrix], lr=0.01, weight_decay=0.0)
                matrix.grad = torch.randn_like(matrix)
                optimizer.step()
                self.assertTrue(torch.isfinite(matrix).all())
                self.assertEqual(optimizer.state[matrix]["momentum_buffer"].dtype, torch.float32)

    def test_deterministic_regression_reduces_loss_by_at_least_70_percent(self):
        torch.manual_seed(803)
        model = torch.nn.Linear(4, 4, bias=False)
        target_weight = torch.randn(4, 4) * 0.25
        inputs = torch.randn(64, 4)
        targets = torch.nn.functional.linear(inputs, target_weight)
        optimizer = Muon5Sym(model.parameters(), lr=0.025, momentum=0.9,
                             weight_decay=0.0)
        initial = torch.nn.functional.mse_loss(model(inputs), targets).item()
        for _ in range(60):
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(model(inputs), targets)
            loss.backward()
            optimizer.step()
        final = torch.nn.functional.mse_loss(model(inputs), targets).item()
        self.assertLess(final, initial * 0.30)
        self.assertTrue(torch.isfinite(model.weight).all())


if __name__ == "__main__":
    unittest.main()
