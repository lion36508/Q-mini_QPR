# Data, checkpoint, and licensing policy

**Project:** Q-miu QZ1  
**Status:** Required policy for all future data/model contributions

## 1. Separation of licenses

The repository's Apache-2.0 license covers original project source and documentation unless a file explicitly states otherwise.

It does not automatically apply to:
- third-party datasets;
- pretrained weights;
- tokenizer files from another project;
- copied code;
- benchmark tasks or evaluation corpora;
- generated datasets derived from restricted source material.

Every third-party asset must keep its original license, attribution, and redistribution conditions. If redistribution permission is unclear, do not commit the asset; commit a manifest with its source and retrieval instructions only when those instructions are lawful and permitted.

## 2. Dataset admission checklist

Before any corpus is used for training, record:

| Field | Required value |
|---|---|
| Dataset name | Exact upstream name |
| Source | Canonical URL/repository |
| Revision | Immutable version, commit, or release |
| Retrieval date | ISO-8601 UTC |
| License | Exact identifier and source text/link |
| Redistribution | Allowed / restricted / unclear |
| File inventory | Relative path and byte size |
| Integrity | SHA-256 per file |
| Format | Text/JSONL/Parquet/etc. and schema |
| Language | Measured or source-documented |
| Filtering | Exact transformation/version |
| Deduplication | Algorithm and report |
| Split | Document-level train/validation/test rule |
| Privacy review | Personal-data/secret screening outcome |
| Tokenizer | Name, revision, and hash |

No source without a known license and provenance is approved by default.

## 3. Data quality pipeline

The planned pipeline must process records in a reproducible order:

1. Inventory files, encodings, sizes, and checksums.
2. Parse records with strict schema validation.
3. Reject empty, corrupt, malformed, and non-finite metadata records.
4. Normalize only with a versioned, documented transformation.
5. Detect exact duplicates before splitting.
6. Detect near duplicates across train/validation/test to prevent leakage.
7. Apply quality filters with counts and examples of rejected categories.
8. Run language and script distribution checks.
9. Run privacy and secret screening; quarantine uncertain records.
10. Split by document/conversation/source group before chunking.
11. Build tokenized shards with tokenizer revision and source-record mapping.
12. Save a final manifest and audit report.

Every stage must be resumable without silently reusing an old output. A manifest must identify the source hashes and transformation version.

## 4. Training split rules

- Never split adjacent chunks from the same source document across training and validation.
- Conversation datasets must be split by conversation/thread or source group, not message row.
- Deduplicate before split and run leakage checks again after normalization.
- Hold out an external evaluation corpus not used for tuning.
- Do not select hyperparameters on the final test set.
- Keep synthetic algorithmic task generators and test seeds/templates separate from their training seeds/templates.

## 5. Data safety and privacy

Do not commit passwords, API tokens, private user conversations, personal identifiers, private emails, phone numbers, physical addresses, or private keys. Dataset processing must detect and remove or quarantine personal information where lawful and appropriate.

Do not use private user conversations as training data by default. Explicit consent, source rights, privacy review, and documented deletion/retention rules are prerequisites.

## 6. Checkpoint provenance

Every checkpoint manifest must include:
- model architecture/version;
- config hash;
- tokenizer hash;
- dataset manifest hash;
- source commit;
- global step and token count;
- optimizer/scheduler state identifiers;
- seed and RNG-state metadata;
- precision and quantization mode;
- dependency versions;
- validation metrics and selected checkpoint criterion;
- archive hash and tensor manifest hash.

A checkpoint with missing or incompatible provenance must not be silently resumed or published as reproducible.

## 7. Dataset cards and model cards

Each released dataset/model requires a card stating:
- intended purpose and excluded use cases;
- collection/training methodology;
- known limitations and bias risks;
- geographic/language/domain coverage where known;
- evaluation methodology and metrics;
- license and attribution;
- contact/reporting route;
- exact revision of the artifact and code used.

A card must distinguish training data from evaluation data and state when content cannot be redistributed.
