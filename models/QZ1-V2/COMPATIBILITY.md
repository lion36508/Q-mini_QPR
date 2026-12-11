# V1 / V2 compatibility boundary

V1 and V2 are distinct model generations with separate package namespaces,
configuration schemas, tokenizer identities, runtime-state formats and
checkpoint identities.

- V1 namespace: `qz1`, `qmini`, `qz1_training`
- V2 namespace: `qz1_v2`
- V2 checkpoint family: `qz1-v2` (reserved; no checkpoint exists yet)
- V2 runtime-state family: `qz1-v2-state` (reserved; no state schema exists yet)

Never infer compatibility from matching tensor names or shapes. V2 loaders
must reject unknown model-family IDs, schema versions, tokenizer hashes,
configuration fingerprints, missing tensors and unexpected tensors.

A future V1-to-V2 migration must be a standalone opt-in command that:
- enumerates every mapped, skipped and newly initialized tensor;
- checks shapes, dtypes, quantization metadata and hashes;
- never mutates the source checkpoint;
- writes to a new V2 destination;
- emits a machine-readable migration report;
- is covered by positive and negative fixtures.

Until that tool and its tests exist, V1 checkpoints are not V2 checkpoints.
