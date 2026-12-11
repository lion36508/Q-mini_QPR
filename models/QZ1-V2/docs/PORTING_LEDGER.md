# V1-to-V2 technology porting ledger

Every port is independently implemented under `qz1_v2`; V2 has no runtime
imports from legacy `qz1`, `qmini` or `qz1_training`.

| V1 source path | Source commit | V2 implementation | Decision | Independent tests | Evidence |
|---|---|---|---|---|---|
| `src/qz1/affine_scan.py` | `7b260b805b5f5c874763a0c38fc98fe0fe88fb97` | `src/qz1_v2/affine_scan.py` | Ported as independent reference | `tests/test_affine_scan.py` | Chronological affine prefix oracle; O(T log T), not optimized. |
| `src/qz1/delta_memory.py` + `src/qz1/affine_scan.py` | `7b260b805b5f5c874763a0c38fc98fe0fe88fb97` | `src/qz1_v2/delta_scan.py` | New exact affine adapter | `tests/test_delta_scan.py` | Full Delta gate range, EOS-before-current-write reset, chunk continuation and gradient parity. No optimized GPU/TPU kernel claim. |
| `src/qz1/scratchpad.py` | `7b260b805b5f5c874763a0c38fc98fe0fe88fb97` | `src/qz1_v2/scratchpad.py` | Independently namespaced exact ALU; checkpoint format changed to V2 ID | `tests/test_scratchpad.py` | Exact integer/Fraction arithmetic, typed booleans, bounded operations, rollback and strict V2 state schema. |
| `src/qz1/math_parser.py` | `7b260b805b5f5c874763a0c38fc98fe0fe88fb97` | `src/qz1_v2/math_parser.py` | Ported narrow, fail-closed arithmetic grammar | `tests/test_math_parser.py` | Typed prompt-to-ALU trace, exact decimals/large integers, malformed/code-like input rejection and resource-limit tests. Not a general natural-language parser. |

A port is not considered an integrated model capability until it is wired
through V2 model/controller APIs and evaluated on held-out tasks.
