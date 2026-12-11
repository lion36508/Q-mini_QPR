# QZ1 V2 CI report

## Commit `bac5285319fafb77eea33ea8f3616d9e86ddbf04`

GitHub Actions run **#6**: [run 48780805972](https://github.com/lion36508/Q-mini_QPR/actions/runs/48780805972).

| Python | Result | Tests |
|---|---|---:|
| 3.10 | success | 15 passed |
| 3.11 | success | 15 passed |
| 3.12 | success | 15 passed |
| 3.13 | success | 15 passed |

The run installed the independent `models/QZ1-V2` package and ran its
`pytest` suite. The suite covered the V2 namespace boundary, affine
chronological composition, every-prefix parity, chunk continuation,
forward/gradient parity, Delta recurrence parity, alpha/beta boundary values,
EOS reset semantics, invalid inputs and empty sequences.

The first run emitted PyTorch's warning that NumPy was not installed; the next
V2 test extra includes NumPy to remove that warning. The code remains a
correctness reference: Hillis-Steele has O(T log T) work and no optimized
CUDA/TPU/ARM kernel is claimed.

This run validates only the initial V2 correctness slice. It does not validate
a full V2 language model, training quality, ZAME-6 integration, quantized
inference, or edge-device deployment.
