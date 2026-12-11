# V2 import and code-ownership policy

## Runtime isolation

The V2 package must remain importable without placing the repository-root
`src/` directory on `PYTHONPATH`. V2 modules may import only:

- the Python standard library;
- explicitly declared V2 dependencies;
- modules under `qz1_v2`.

Imports from legacy `qz1`, `qmini`, `qz1_training`, or root-level
legacy scripts are prohibited in V2 runtime, training, tests and packaging.

## Porting a V1 component

A deliberate port must include all of the following in the same change:

1. A record in `docs/PORTING_LEDGER.md` with V1 source path and immutable
   source commit `7b260b805b5f5c874763a0c38fc98fe0fe88fb97`.
2. A V2-owned implementation under `src/qz1_v2/`; no symlink or runtime
   import back into V1.
3. A written mathematical and tensor/interface contract.
4. Independent unit, gradient, causality, reset and numerical tests as
   relevant to the component.
5. A benchmark/ablation showing whether the port is retained, redesigned
   or removed.

A copied implementation is not automatically correct, compatible, faster or
more capable. Keep attribution and applicable source licensing intact.
