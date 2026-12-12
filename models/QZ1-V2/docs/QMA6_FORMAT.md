# QMA6 — QZ1 V2 binary archive format

## Identity

- Magic: `QMA6`
- Format ID: `qmini-ldl-5sym-v2`
- API: `qz1_v2.qma_v2.save_qma_v2` and `load_qma_v2`
- Q5 group size: exactly 64
- Kinds: `q5_g64_csd`, `q5_g64_fp16`, `fp16`

QMA6 is a new V2 format, not a historical `.qma` decoder. The loader never
unpickles or executes embedded Python.

## Binary layout

1. Four magic bytes `QMA6`.
2. Header length as little-endian uint32.
3. Minified UTF-8 JSON header.
4. CRC32 of the uncompressed body as little-endian uint32.
5. Raw body or zlib level-9 body, compressed only when smaller.

The body begins with tokenizer bytes. Tensors are sorted by name and each
contributes weight bytes followed by scale bytes.

## Tensor payloads

- `q5_g64_csd`: five-symbol codes packed three per byte using Base-5;
  four six-bit CSD scales packed into three bytes.
- `q5_g64_fp16`: same Base-5 weights; one little-endian FP16 scale/group.
- `fp16`: full tensor flattened as little-endian FP16.

Q5 rows are padded to group-size 64 using zero-symbol code ID 2. The reader
validates padding then crops back to the original shape. The CSD6 scale grid
tops out at 14 although the unconstrained candidate scale can reach 16; the
stored scale code and reconstructed tensor reflect that saturation.

## Validation and safety

The reader validates magic, UTF-8/JSON schema, duplicate JSON keys, size
limits, tensor names/shapes/counts, kind-specific lengths, decompressor
termination, CRC32 and canonical Q5 padding. It uses raw numeric bytes only.
The writer uses a temporary file plus atomic replace.

The report separates file/header/weight/scale/tokenizer bytes and includes
all file overhead in bits per parameter.

## Limits

This is a serialization reference, not a model package integration. No
historical archive compatibility or production packed inference kernel is
claimed.
