# SPDX-License-Identifier: Apache-2.0
import unittest
from fractions import Fraction

from qz1_v2.math_parser import (
    ArithmeticPromptError,
    execute_arithmetic_prompt,
    parse_arithmetic_prompt,
)
from qz1_v2.scratchpad import (
    ALUInstruction,
    DivisionByZeroError,
    RegisterRef,
    ResourceLimitError,
)

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    from qz1.runtime import QMiniLDLV4Runtime
else:
    QMiniLDLV4Runtime = None


class ArithmeticPromptParserTests(unittest.TestCase):
    def test_precedence_and_english_operator_phrases(self):
        result = execute_arithmetic_prompt("What is 12 plus 5 times 2?")
        self.assertEqual(result.value, 22)
        self.assertTrue(result.instructions)
        self.assertTrue(all(isinstance(item, ALUInstruction) for item in result.instructions))
        self.assertEqual(result.trace[-1].value, 22)

    def test_exact_decimal_fraction_and_negative_arithmetic(self):
        result = execute_arithmetic_prompt("compute -3/4 divided by 0.5")
        self.assertEqual(result.value, Fraction(-3, 2))
        fractional = execute_arithmetic_prompt("calculate (0.1 plus 0.2) times 10")
        self.assertEqual(fractional.value, 3)

    def test_large_integer_beyond_float_exact_range(self):
        value = 2**100 + 123
        result = execute_arithmetic_prompt(f"what is {value} plus 1")
        self.assertEqual(result.value, value + 1)
        self.assertIsInstance(result.value, int)

    def test_parentheses_and_left_associative_subtraction(self):
        self.assertEqual(execute_arithmetic_prompt("(10 minus 3) times 4").value, 28)
        self.assertEqual(execute_arithmetic_prompt("20 minus 5 minus 3").value, 12)

    def test_fail_closed_on_unknown_words_and_code_like_input(self):
        for prompt in (
            "__import__('os').system('id')",
            "12 plus open file",
            "What is 3 plus 2; delete everything",
            "3 ** 4",
        ):
            with self.subTest(prompt=prompt), self.assertRaises(ArithmeticPromptError):
                parse_arithmetic_prompt(prompt)


    def test_integer_and_fraction_pipeline_preserves_exactness_without_float(self):
        large = 2**120 + 17
        result = execute_arithmetic_prompt(f"compute {large} plus 1")
        self.assertEqual(result.value, large + 1)
        decimal = execute_arithmetic_prompt("calculate 0.1 plus 0.2")
        self.assertEqual(decimal.value, Fraction(3, 10))
        self.assertTrue(all(isinstance(item, ALUInstruction) for item in decimal.instructions))

    def test_boolean_and_code_execution_requests_are_rejected(self):
        for prompt in ("run python 2 plus 2", "__import__('os').system('id')", "delete all files"):
            with self.subTest(prompt=prompt), self.assertRaises(ArithmeticPromptError):
                parse_arithmetic_prompt(prompt)

    def test_division_by_zero_is_reported_by_the_exact_alu(self):
        with self.assertRaises(DivisionByZeroError):
            execute_arithmetic_prompt("what is 8 divided by (3 minus 3)")

    def test_numeric_and_resource_limits_fail_closed(self):
        with self.assertRaises(ResourceLimitError):
            parse_arithmetic_prompt("123456789", max_literal_digits=4)
        with self.assertRaises(ArithmeticPromptError):
            parse_arithmetic_prompt("1 plus 2", max_chars=4)
        with self.assertRaises(ResourceLimitError):
            execute_arithmetic_prompt("1 plus 2 plus 3 plus 4", register_count=1)
        with self.assertRaises(ResourceLimitError):
            execute_arithmetic_prompt("1 plus 2 times 3", max_program_steps=2)


if __name__ == "__main__":
    unittest.main()
