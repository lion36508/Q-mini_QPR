# Research references and claim mapping

This bibliography supports the research directions discussed in the Q-Mini-LDL specification. A cited paper motivates a design component; it does not validate Q-Mini-LDL's own performance claims.

## 1. Gated delta-rule memory

**Yang, Songlin; Kautz, Jan; Hatamizadeh, Ali.** “Gated Delta Networks: Improving Mamba2 with Delta Rule.” ICLR 2025.  
- Official proceedings: https://proceedings.iclr.cc/paper_files/paper/2025/hash/4904fad153f6434a7bcf04465d4be2cc-Abstract-Conference.html
- NVIDIA Research: https://research.nvidia.com/publication/2025-04_gated-delta-networks-improving-mamba2-delta-rule
- Supports the combination of input-dependent forgetting and targeted delta updates, plus a chunkwise-parallel training algorithm.
- Does not establish that the proposed Q-Mini dimensions, quantization, or performance targets are optimal.

## 2. State tracking and negative eigenvalues

**Grazzi et al.** “Unlocking State-Tracking in Linear RNNs Through Negative Eigenvalues.” ICLR 2025.  
https://proceedings.iclr.cc/paper_files/paper/2025/hash/5a0ce3abb720b740419e193c87afd080-Abstract-Conference.html

- Studies limits of finite-precision linear recurrent networks with positive-eigenvalue transition matrices.
- Establishes theoretical results for negative-eigenvalue transitions and regular-language/state-tracking capability under specified matrix-product conditions.
- Those results do not mean every trained delta-rule language model will solve parity, modulo counting, or code reasoning without task-specific tests.

## 3. Recurrent depth / latent computation

**Geiping et al.** “Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach.” NeurIPS 2025, Main Conference.  
- Official proceedings: https://proceedings.neurips.cc/paper_files/paper/2025/hash/3b01972cf31e6fa0fe29e4b8b5c2a0a1-Abstract-Conference.html
- Preprint: https://arxiv.org/abs/2502.05171

- Provides the prelude–recurrent-core–coda pattern and experiments with increasing test-time recurrent depth.
- The supplied report's effective-depth/FLOP analogies should be reproduced from the paper and clearly distinguished from dense-parameter equivalence.

**Lu et al.** “Latent Chain-of-Thought? Decoding the Depth-Recurrent Transformer.” 2025.  
https://arxiv.org/abs/2507.02199

- Offers a cautionary investigation of latent-state interpretability in a depth-recurrent model.
- Recurrence should not be described as human-readable latent chain-of-thought without evidence.

## 4. Selective latent iteration

**Fu et al.** “Think-at-Hard: Dynamic Looped Transformers for Improved Reasoning.” ICML 2026, PMLR 306, pp. 32129–32154. The earlier arXiv title was “Think-at-Hard: Selective Latent Iterations to Improve Reasoning Language Models” (arXiv:2511.08577).  
- arXiv: https://arxiv.org/abs/2511.08577
- PMLR: https://proceedings.mlr.press/v306/fu26t.html
- Supports investigating selective iteration and latent-overthinking mitigation.
- Its results use its own model, training setup, LoRA and evaluation suite; percentages cannot be transferred directly to Q-Mini-LDL.

**Sun et al.** “Learning to (Learn at Test Time): RNNs with Expressive Hidden States.” ICML 2025, PMLR 267, pp. 57503–57522 (initial arXiv submission in 2024).
- Official PMLR proceedings: https://proceedings.mlr.press/v267/sun25h.html
- Preprint: https://arxiv.org/abs/2407.04620
- Studies TTT-Linear and TTT-MLP at 125M–1.3B scale; its memory update mechanism is distinct from the Q-Mini-LDL delta-rule state.

## 5. Test-time neural memory

**Behrouz, Zhong, Mirrokni.** “Titans: Learning to Memorize at Test Time.” NeurIPS 2025.  
- NeurIPS proceedings: https://proceedings.neurips.cc/paper_files/paper/2025/hash/a4ca07aa108036f80cbb5b82285fd4b1-Abstract-Conference.html
- Google Research: https://research.google/pubs/titans-learning-to-memorize-at-test-time-2/
- Motivates neural long-term memory alongside attention.
- It is a different memory mechanism; Q-Mini-LDL's delta state must be evaluated independently.

## 6. Extremely low-bit quantization

**Liu et al.** “ParetoQ: Improving Scaling Laws in Extremely Low-bit LLM Quantization.” NeurIPS 2025.  
https://proceedings.neurips.cc/paper_files/paper/2025/hash/83b17fb3369b1effa97ca5409526b02e-Abstract-Conference.html

- Reports a learning-regime transition between 2-bit and 3-bit quantization and evaluates 1-, 1.58-, 2-, 3-, and 4-bit settings.
- Motivates QAT and equal-budget comparisons; does not prove that a five-symbol codebook is better for Q-Mini.

**Ma et al.** “BitNet b1.58 2B4T Technical Report.” 2025.  
https://arxiv.org/abs/2504.12285

- Reports a native ternary 2B model trained on 4T tokens and provides a distinct low-bit model/runtime reference.
- Its scale, data budget, architecture, and hardware are not comparable to a 1.89M proof-of-concept without a controlled experiment.

**Wang et al.** “Q-Sparse: All Large Language Models can be Fully Sparsely-Activated.” 2024.  
https://arxiv.org/abs/2407.10969

- Introduces top-k activation sparsification with straight-through estimation and reports inference efficiency experiments.
- Does not guarantee the same sparsity/quality trade-off at Nano scale.

## 7. Native-gate activation sparsity

**Yin and Li.** “SGA-Sparse: Training Native SwiGLU Gates for Activation-Sparse and Low-Bit LLMs.” arXiv:2611.11223, November 2026.  
https://arxiv.org/abs/2611.11223

- Reports native SwiGLU gate training for fixed-budget activation sparsity on 1B–8B LLaMA models.
- The supplied report's 75–85% figures belong to those experimental conditions and must not be presented as achieved Nano-2M/Edge-35M results.

## 8. External hybrid-attention architectures (comparison context only)

**Qwen team.** “Qwen3-Next.” Technical blog / model announcement.  
https://qwen.ai/blog?id=qwen3-next

- Describes a hybrid Gated DeltaNet + gated-attention architecture and reports a 3:1 layer mixture in that model family.
- This is a product/model-specific finding, not proof that the same ratio is best for every model. Q-Mini-LDL explicitly excludes self-attention/GQA from its model graph; this citation is retained only as external comparison context.

## 9. Sliding-window variants of delta memory

**Song and Chen.** “One Token, Many Lessons: Sliding-Window Attention within Gated Delta Networks.” arXiv:2611.33257, November 2026.  
https://arxiv.org/abs/2611.33257

- Investigates content-dependent local aggregation for Gated DeltaNet variants.
- Treat its findings as a recent preprint until venue status and full experimental details are checked; do not cite it as proof of an already validated Q-Mini design.

## 10. Research hygiene

When this document is updated:
- record the paper version/date reviewed;
- prefer official proceedings, arXiv, or author/institution pages;
- distinguish peer-reviewed proceedings from preprints and product blogs;
- verify claims against the paper body, not only an abstract;
- preserve the model/data scale and evaluation conditions for every quoted result.
