# Q-Mini-LDL supervised trace data format

The trace dataset is local JSONL. Each non-empty line is one independent
training sequence with token-aligned cognitive labels. The loader is strict:
it rejects malformed alignment and never truncates a sequence silently.

## Record schema

Required fields:

- input_ids: integer token IDs, length at least 2.
- actions: one label per token: 0 = THINK, 1 = CALL_ALU,
  2 = EMIT, or -100 to ignore an action position.

Optional fields:

- labels: next-token language-model targets aligned to the input
  positions. It defaults to input_ids; use -100 for ignored positions.
- opcodes, src1, src2, dst: one integer per input token.
  The opcode integer indexes ALU_OPCODES in qz1.scratchpad.
  Register indices must be in [0, register_count). Non-ALU positions use
  -100 for all four fields.
- uncertainty: optional per-token values in [0, 1] or JSON null.
- residual: optional per-token non-negative values or JSON null.

At a CALL_ALU position, the opcode, src1, and dst must be valid. Binary
operations also require src2. Unary operations must have src2 = -100.
Boolean opcodes use boolean-typed scratchpad registers; the dataset does not
infer operand types from token text.

## Example

The integer opcode ID for ADD is 2 in the current ALU_OPCODES ordering.
This row is illustrative; token IDs must belong to the tokenizer artifact used
to train the model.

~~~json
{
  "input_ids": [1, 41, 87, 9, 2],
  "labels": [1, 41, 87, 9, 2],
  "actions": [0, 0, 1, 2, 2],
  "opcodes": [-100, -100, 2, -100, -100],
  "src1": [-100, -100, 0, -100, -100],
  "src2": [-100, -100, 1, -100, -100],
  "dst": [-100, -100, 2, -100, -100],
  "uncertainty": [0.8, 0.6, 0.2, null, null],
  "residual": [1.0, 0.5, 0.0, null, null]
}
~~~

## Loading

~~~python
from torch.utils.data import DataLoader
from qz1.data import QMiniLDLTraceDataset
from qz1.tokenizer import QMiniLDLTokenizer

tokenizer = QMiniLDLTokenizer.load("artifacts/tokenizer.json")
dataset = QMiniLDLTraceDataset(
    "data/verified_traces.jsonl",
    vocab_size=tokenizer.vocab_size,
    register_count=32,
    pad_token_id=tokenizer.pad_token_id,
    max_sequence_length=4096,
)
loader = DataLoader(
    dataset,
    batch_size=8,
    shuffle=True,
    collate_fn=dataset.collate_fn,
)
~~~

The dataset indexes byte offsets and validates each record during
initialization. Its SHA-256 fingerprint binds the source bytes, schema
version, vocabulary size, register count, pad ID, sequence limit, and opcode
ordering. The collator pads input IDs with the tokenizer's PAD ID and pads
language/action/ALU targets with -100. Uncertainty and residual regression
targets have separate boolean masks; absent labels and padding do not
contribute to those losses.

## Trace provenance requirements

Do not create action labels by guessing from ordinary text. CALL_ALU traces
must come from a deterministic trace generator, a verified execution log,
or carefully reviewed annotations. Store the exact instruction that ran,
the register values supplied to it, and the exact result in your data
generation pipeline. The present schema stores instruction targets; it does
not yet carry full pre/post register snapshots or a cryptographic proof.

The loader does not download data, infer licenses, or make training data
available. Dataset selection, license review, personal-data removal, and
train/validation/test separation remain responsibilities of the dataset
owner. Keep test data out of training and checkpoint-resume streams.
