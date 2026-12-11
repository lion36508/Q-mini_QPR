# V1-to-V2 technology porting ledger

V2's initial independent correctness port is recorded below.

| V1 source path | Source commit | V2 implementation | Decision | Independent tests | Evidence |
|---|---|---|---|---|---|
| `src/qz1/affine_scan.py` | `7b260b805b5f5c874763a0c38fc98fe0fe88fb97` | `src/qz1_v2/affine_scan.py` | Ported as an independent reference; no V1 import | `tests/test_affine_scan.py` (ported) | Chronological affine prefix oracle; O(T log T), not optimized.\n| `src/qz1/delta_memory.py` + `src/qz1/affine_scan.py` | `7b260b805b5f5c874763a0c38fc98fe0fe88fb97` | `src/qz1_v2/delta_scan.py` | New exact affine adapter | `tests/test_delta_scan.py` | Full Delta gate range, EOS-before-current-write reset, chunk continuation and gradient parity. No optimized GPU/TPU kernel claim. |

Every port must be recorded here before it is treated as a V2 dependency.
