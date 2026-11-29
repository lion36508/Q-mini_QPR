# Contributing to Q-miu QZ1

Thank you for considering a contribution to Q-miu QZ1 / Q-Mini-LDL.

## 1. Before opening a change

- Read the project charter in docs/PROJECT_CHARTER.md.
- Read the system specification in docs/SYSTEM_SPECIFICATION.md.
- Check the architecture decision log in docs/DECISION_LOG.md.
- Search existing issues and pull requests.
- For architecture or mathematical changes, include equations, tensor shapes, assumptions, and a reference implementation/test plan.

## 2. Contribution rules

1. Keep pull requests focused and reviewable.
2. Never mix a model-architecture change with an unrelated formatting or dependency upgrade.
3. Add or update tests for every behavior change.
4. Report commands actually run and their result; do not write “tested” when a test was not run.
5. Keep external datasets, checkpoints, tokenizer files, and copied code under their own license terms.
6. Do not commit credentials, local paths, caches, raw private data, or unlicensed corpora.
7. Preserve backward compatibility or document a versioned migration.
8. Do not add paid services or non-free dependencies as mandatory project requirements.

## 3. Required evidence by contribution type

| Change | Required evidence |
|---|---|
| Quantizer / packer | Boundary tests, exhaustive code-triplet tests, round-trip, MSE/SQNR protocol |
| Delta memory | Sequential reference tests, overwrite and interference tests, state stability tests |
| Model layer | Shape tests, causal tests, gradient tests, parameter count |
| Training | Tiny reproducible run, loss/gradient checks, checkpoint/resume test |
| Dataset | Source, revision, license, SHA-256, filtering and split manifest |
| Runtime | Clean CPU install, smoke test, memory/latency measurement |
| Benchmark | Exact command, dataset revision, seed, hardware, raw outputs, baseline |
| Documentation | Links verified; claims labelled as observed/reported/derived/hypothesis |

## 4. Pull request checklist

- [ ] The purpose and scope are explained.
- [ ] Related issue or work-package ID is linked.
- [ ] Tests were added or the reason no test applies is stated.
- [ ] All tests listed in the PR body were actually run.
- [ ] Dependency and dataset license impacts were reviewed.
- [ ] No unverified benchmark claim was introduced.
- [ ] Config, archive, architecture, and tokenizer versions were updated if needed.
- [ ] README/model card/docs are consistent with the code.

## 5. Review standard

A change can be rejected when:
- equations or tensor dimensions are inconsistent;
- a benchmark is not reproducible;
- a data source or license is unclear;
- tests rely on random behavior without fixed seeds;
- a loader silently guesses or partially loads an artifact;
- a claimed performance improvement has no matched baseline;
- a change silently modifies the baseline architecture or checkpoint format.

## 6. License

By contributing, you agree that your original contribution is submitted under the repository's Apache-2.0 license, unless the contribution is explicitly identified as third-party material with its own compatible terms. Do not submit material you do not have rights to contribute.


## Running the reference implementation checks

Use Python 3.10 or later. The current reference package has no runtime
dependencies.

~~~bash
python -m compileall -q src tests
python -m unittest discover -s tests -v
python -m pip install --no-deps .
~~~

The CI workflow runs these commands on Python 3.10, 3.11, 3.12 and 3.13.
New numerical kernels must include deterministic boundary tests, shape and
finite-value validation, and a simple reference implementation before an
optimized backend is proposed.

Do not claim compatibility with the historical QMA archive unless a known-good
binary fixture and the original format contract are available. Keep speculative
architecture changes behind explicit versioned APIs and configuration.
