# Architecture and engineering decision log

Decisions are versioned here so that future contributors do not silently change the research premise.

## ADR-001 — Preserve the five-symbol baseline as a distinct reference

**Status:** Accepted for baseline reproduction  
**Decision:** The reported codebook {-1.5, -0.5, 0, +0.5, +1.5} remains the baseline quantization scheme.  
**Reason:** It is the defining property of the supplied Q-Mini proof of concept.  
**Consequence:** Alternative codebooks must be separate experiment IDs and cannot overwrite the baseline decoder.

## ADR-002 — Group-64 is a new quantization mode, not an assumed old archive feature

**Status:** Accepted  
**Decision:** Group-64 scale quantization is evaluated as a proposed LDL mode.  
**Reason:** The supplied report describes per-tensor baseline scales and proposes Group-64 as an upgrade.  
**Consequence:** Old archive decoding and new Group-64 archive encoding use explicit, separate format identifiers.

## ADR-003 — CPU sequential delta memory is the correctness oracle

**Status:** Accepted  
**Decision:** Implement and validate a simple sequential recurrence before chunk-parallel/GPU kernels.  
**Reason:** The recurrence is small enough to test directly; parallel optimization should not define correctness.  
**Consequence:** Every optimized kernel must match sequential outputs and gradients within a declared tolerance.

## ADR-004 — Fast state is session-local

**Status:** Accepted  
**Decision:** Delta state and recurrent state are allocated per inference session and reset by default for a new conversation.  
**Reason:** Prevents accidental cross-session leakage and makes tests reproducible.  
**Consequence:** Persistent memory requires an explicit separate feature, API, and user-controlled retention policy.

## ADR-005 — Q-Mini-LDL is attention-free

**Status:** Accepted  
**Decision:** No self-attention, cross-attention, or GQA modules are permitted in the Q-Mini-LDL model graph.  
**Reason:** The defining architecture is recurrent/liquid computation with delta fast memory, not a Transformer hybrid.  
**Consequence:** Transformer models may be external evaluation baselines only. They are not fallback layers or optional hidden paths inside Q-Mini-LDL.

## ADR-006 — Structured Cayley transport precedes dense rotation optimization

**Status:** Accepted for the first trainable prototype  
**Decision:** Use content-conditioned 2x2 pairwise Cayley blocks as the trainable rotation path; keep dense Cayley as a mathematical reference.  
**Reason:** The pairwise form avoids a dense d_k-by-d_k solve at every token and preserves orthogonality by construction.  
**Consequence:** It restricts direct mixing between channel pairs. Dense/low-rank alternatives require separate experiments and parity tests.

## ADR-007 — Fixed-depth controls are mandatory for adaptive depth

**Status:** Accepted  
**Decision:** Compare fixed 1/2/4/8/16 iterations against learned halting under matched compute.  
**Reason:** Extra loops can revise correct predictions into incorrect ones.  
**Consequence:** Log correct-to-wrong and wrong-to-correct changes, not just final accuracy.

## ADR-008 — Small model begins with dense FFN comparison

**Status:** Accepted  
**Decision:** Establish a dense FFN baseline before enabling top-k channel sparsity or routed experts.  
**Reason:** Sparse routing may fragment a very small parameter budget and may not produce hardware speed-up.  
**Consequence:** Sparsity is accepted only when measured accuracy/latency improves.

## ADR-009 — Tokenizer changes are versioned model changes

**Status:** Accepted  
**Decision:** Preserve the 264-entry reported byte tokenizer as a baseline revision and evaluate BPE as a separate tokenizer revision.  
**Reason:** A tokenizer change alters IDs, sequence lengths, embedding/output shapes, and checkpoint compatibility.  
**Consequence:** No tokenizer substitution is allowed when loading old weights.

## ADR-010 — Training targets are shifted by one token

**Status:** Accepted  
**Decision:** Causal language-model training uses input x[0:T-1] and target x[1:T], with padding/ignore masks.  
**Reason:** Same-position identity targets would train copying rather than next-token prediction.  
**Consequence:** Unit tests assert target shift and inspect nonzero gradients.

## ADR-011 — Random recurrent initialization is experimental

**Status:** Accepted  
**Decision:** Compare zero, learned, and bounded random initial state; do not assume random state is required.  
**Reason:** Random initialization may reduce path reproducibility and can inject variance.  
**Consequence:** The choice is based on held-out task and stability results.

## ADR-012 — No unsupported benchmark or hardware claims

**Status:** Accepted  
**Decision:** Mark theoretical values, synthetic simulations, source-reported values, and device measurements separately.  
**Reason:** ALU energy, end-to-end energy, packed bytes, and runtime RAM are different quantities.  
**Consequence:** Release claims require raw outputs, commands, hardware/software metadata, and matched baselines.

## ADR-013 — Model, archive, and tokenizer versions are independent

**Status:** Accepted  
**Decision:** Use separate compatibility identifiers for architecture, archive container, and tokenizer.  
**Reason:** Each can change independently and has different migration risk.  
**Consequence:** Any incompatible change must fail closed unless a versioned migration exists.


## ADR-014 — PyTorch is an optional model-development dependency

**Status:** Accepted  
**Decision:** Keep the standard-library reference package importable without PyTorch; place differentiable training modules behind the optional `torch` extra.  
**Reason:** The codec and mathematical oracle stay lightweight while model development uses an established open-source autograd framework.  
**Consequence:** CI has a core dependency-free matrix and a separate CPU PyTorch test job.
