# SPDX-License-Identifier: Apache-2.0
import unittest
from fractions import Fraction

from qz1_v2.scratchpad import (
    ALUInstruction,
    ALUOp,
    DivisionByZeroError,
    ExactScratchpad,
    InexactOperationError,
    RegisterRef,
    ResourceLimitError,
    UninitializedRegisterError,
)


def ins(op, left, dst, right=None):
    return ALUInstruction(opcode=op, src1=left, src2=right, dst=dst)


class ExactScratchpadTests(unittest.TestCase):
    def test_exact_integer_and_rational_arithmetic(self):
        pad = ExactScratchpad()
        pad.execute(ins(ALUOp.SET, 10**12, RegisterRef(0)))
        pad.execute(ins(ALUOp.SET, 3, RegisterRef(1)))
        mul = pad.execute(ins(ALUOp.MUL, RegisterRef(0), RegisterRef(2), RegisterRef(1)))
        div = pad.execute(ins(ALUOp.DIV, RegisterRef(0), RegisterRef(3), RegisterRef(1)))
        self.assertEqual(mul.value, 3 * 10**12)
        self.assertEqual(div.value, Fraction(10**12, 3))
        self.assertEqual(pad.read(RegisterRef(3)), Fraction(10**12, 3))

    def test_comparison_and_boolean_logic_are_typed(self):
        pad = ExactScratchpad()
        pad.execute(ins("SET", True, RegisterRef(0)))
        pad.execute(ins("SET", False, RegisterRef(1)))
        result = pad.execute(ins("AND", RegisterRef(0), RegisterRef(2), RegisterRef(1)))
        self.assertIs(result.value, False)
        with self.assertRaises(TypeError):
            pad.execute(ins("ADD", RegisterRef(0), RegisterRef(3), RegisterRef(1)))

    def test_square_root_is_exact_or_fails_closed(self):
        pad = ExactScratchpad()
        exact = pad.execute(ins("SQRT", Fraction(9, 16), RegisterRef(0)))
        self.assertEqual(exact.value, Fraction(3, 4))
        before = pad.snapshot()
        with self.assertRaises(InexactOperationError):
            pad.execute(ins("SQRT", 2, RegisterRef(0)))
        self.assertEqual(pad.snapshot(), before)

    def test_divide_by_zero_does_not_mutate_register_file(self):
        pad = ExactScratchpad()
        pad.execute(ins("SET", 9, RegisterRef(0)))
        before = pad.snapshot()
        with self.assertRaises(DivisionByZeroError):
            pad.execute(ins("DIV", RegisterRef(0), RegisterRef(1), 0))
        self.assertEqual(pad.snapshot(), before)

    def test_failed_program_rolls_back_every_instruction(self):
        pad = ExactScratchpad()
        pad.execute(ins("SET", 7, RegisterRef(0)))
        pad.execute(ins("SET", 5, RegisterRef(1)))
        before = pad.snapshot()
        program = (
            ins("ADD", RegisterRef(0), RegisterRef(2), RegisterRef(1)),
            ins("DIV", RegisterRef(0), RegisterRef(3), 0),
        )
        with self.assertRaises(DivisionByZeroError):
            pad.execute_program(program)
        self.assertEqual(pad.snapshot(), before)

    def test_program_commits_once_and_later_instruction_reads_earlier_write(self):
        pad = ExactScratchpad()
        results = pad.execute_program((
            ins("SET", 12, RegisterRef(0)),
            ins("MUL", RegisterRef(0), RegisterRef(1), 4),
            ins("ADD", RegisterRef(1), RegisterRef(2), 2),
        ))
        self.assertEqual([item.value for item in results], [12, 48, 50])
        self.assertEqual(pad.version, 1)
        self.assertEqual(results[-1].version, 1)

    def test_power_and_program_limits(self):
        pad = ExactScratchpad(max_integer_bits=16, max_program_steps=2)
        with self.assertRaises(ResourceLimitError):
            pad.execute(ins("POW", 2, RegisterRef(0), 100))
        with self.assertRaises(ResourceLimitError):
            pad.execute_program((
                ins("SET", 1, RegisterRef(0)),
                ins("SET", 2, RegisterRef(1)),
                ins("SET", 3, RegisterRef(2)),
            ))

    def test_rejects_float_and_uninitialized_register(self):
        pad = ExactScratchpad()
        with self.assertRaises(TypeError):
            pad.execute(ins("SET", 1.25, RegisterRef(0)))
        with self.assertRaises(UninitializedRegisterError):
            pad.execute(ins("COPY", RegisterRef(1), RegisterRef(0)))

    def test_integer_division_modulo_and_negative_operands(self):
        pad = ExactScratchpad()
        floor_result = pad.execute(ins("IDIV", -17, RegisterRef(0), 5))
        mod_result = pad.execute(ins("MOD", -17, RegisterRef(1), 5))
        self.assertEqual(floor_result.value, -4)
        self.assertEqual(mod_result.value, 3)


    def test_state_dict_uses_v2_identity_and_round_trips_exact_fraction(self):
        pad = ExactScratchpad()
        pad.execute(ins("SET", Fraction(10**30 + 1, 7), RegisterRef(0)))
        state = pad.state_dict()
        self.assertEqual(state["format"], "qz1-v2-exact-scratchpad-v1")
        clone = ExactScratchpad()
        clone.load_state_dict(state)
        self.assertEqual(clone.snapshot(), pad.snapshot())

    def test_state_restore_rejects_v1_format_identity(self):
        pad = ExactScratchpad()
        state = pad.state_dict()
        state["format"] = "qz1-exact-scratchpad-v1"
        before = pad.snapshot()
        with self.assertRaisesRegex(ValueError, "unsupported scratchpad state format"):
            pad.load_state_dict(state)
        self.assertEqual(pad.snapshot(), before)

    def test_exact_integer_beyond_float64_and_float_rejection(self):
        pad = ExactScratchpad()
        value = 2**100 + 987654321
        result = pad.execute(ins("ADD", value, RegisterRef(0), 1))
        self.assertEqual(result.value, value + 1)
        with self.assertRaises(TypeError):
            pad.execute(ins("SET", float(value), RegisterRef(1)))

    def test_unknown_opcode_and_bad_register_are_rejected(self):
        pad = ExactScratchpad()
        with self.assertRaises(Exception):
            pad.execute(ins("EXEC", 1, RegisterRef(0)))
        with self.assertRaises(IndexError):
            pad.execute(ins("SET", 1, RegisterRef(32)))


if __name__ == "__main__":
    unittest.main()
