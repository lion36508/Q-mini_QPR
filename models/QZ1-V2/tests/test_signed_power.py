# SPDX-License-Identifier: Apache-2.0
import unittest

import torch

from qz1_v2.memory.signed_power import signed_power_readout


class SignedPowerReadoutTests(unittest.TestCase):
    def test_sign_symmetry_and_exact_zero(self):
        x = torch.tensor([-2.0, -0.5, 0.0, 0.5, 2.0], dtype=torch.float64)
        y = signed_power_readout(x)
        torch.testing.assert_close(y, torch.tensor([-4.0, -0.25, 0.0, 0.25, 4.0], dtype=torch.float64))
        torch.testing.assert_close(signed_power_readout(-x), -y)
        self.assertEqual(float(y[2]), 0.0)

    def test_power_parameter_and_finite_gradients(self):
        x = torch.tensor([-1.5, -0.2, 0.0, 0.4, 2.0], dtype=torch.float64, requires_grad=True)
        output = signed_power_readout(x, power=3.0)
        output.sum().backward()
        self.assertTrue(torch.isfinite(output).all())
        self.assertTrue(torch.isfinite(x.grad).all())
        torch.testing.assert_close(x.grad, 3.0 * x.detach().abs().pow(2.0))

    def test_deterministic_signal_noise_example(self):
        signal = torch.tensor([2.0, -2.0], dtype=torch.float32)
        noise = torch.tensor([0.1, -0.1], dtype=torch.float32)
        sharpened_signal = signed_power_readout(signal)
        sharpened_noise = signed_power_readout(noise)
        self.assertGreater(float(sharpened_signal.abs().mean()), float(sharpened_noise.abs().mean()))
        self.assertAlmostEqual(float(sharpened_signal.abs().mean()), 4.0, places=6)
        self.assertAlmostEqual(float(sharpened_noise.abs().mean()), 0.01, places=6)

    def test_rejects_invalid_power_and_nonfinite_input(self):
        with self.assertRaises(ValueError):
            signed_power_readout(torch.ones(2), power=0.5)
        with self.assertRaises(ValueError):
            signed_power_readout(torch.tensor([float("inf")]))


if __name__ == "__main__":
    unittest.main()
