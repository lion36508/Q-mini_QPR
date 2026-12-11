# QZ1 V1 — Frozen source snapshot

**Status:** FROZEN REFERENCE — do not develop here.  
**Snapshot date:** 2026-12-11  
**Source branch:** `main`  
**Source commit:** `7b260b805b5f5c874763a0c38fc98fe0fe88fb97`  
**Source root tree:** `40be82a170168caa9ad6ead76620d81840871c9a`  
**Archive branch:** `archive/qz1-v1-frozen-2026-12-11`  
**Mirror location:** `models/QZ1-V1-FROZEN/`

## What is frozen

The complete tracked repository tree at the source commit is mounted below
`models/QZ1-V1-FROZEN/` without rewriting its files. This includes the
existing Q-Mini-LDL/QZ1 source, QZ1 Brain and training packages, scripts,
Colab notebooks, docs, tests, CI metadata, and project metadata.

The archive branch points directly to the source commit. The nested folder is
a source mirror for convenient side-by-side work. The original root-level
paths are retained unchanged for backwards compatibility.

## Freeze rules

1. Do not commit feature work, fixes, refactors, formatting changes, or new
   dependencies to the V1 archive branch or the V1 mirror.
2. V2 must not import V1 packages at runtime. A component may be ported only
   after its source path and source-commit hash are recorded, its interface is
   reviewed, and V2-owned tests are added.
3. Do not load a V1 checkpoint as V2 by renaming files or changing metadata.
   Any future migration must be an explicit, strict, separately tested tool.
4. V1 bug fixes, where still needed for reproducibility, belong in a clearly
   named maintenance branch; never silently alter this frozen snapshot.

## Evidence boundary

This is a source-code snapshot, not a claim that V1 is trained or production
ready. The source documentation at this commit describes experimental
research components and states that no completed trained checkpoint or
validated production benchmark is included in the repository.

The archive branch is kept at the exact source commit. GitHub branch
protection has not been changed by this setup, so maintainers should also
enable protection or restrict write access for this archive branch in the
repository settings if hard server-side enforcement is required.
