# Colab Pro Root-Cause Fix & Pre-Norm Transformer Base Results

This report documents the root-cause diagnosis of the original 50,000-step failure and two controlled training experiments executed on Google Colab Pro (**NVIDIA L4, 22 GB VRAM, `bfloat16`**) using the explicit from-scratch Transformer in [`src/models/transformer.py`](../../../src/models/transformer.py).

## 1. Root-Cause Diagnosis of the Original Baseline

The original local baseline (RTX 3060 Laptop 6 GB, 3+3 Post-Norm layers, `d_model=256`, UN Parallel Corpus) reached **6.1951 validation NLL** and **20.02% teacher-forced token accuracy** after 50,000 updates, yet failed all seven diagnostic prompts. Code inspection isolated five compounding causes:

1. **Embedding Initialization Scale Mismatch (`src/models/transformer.py`)**: PyTorch initializes `nn.Embedding` with unit variance (`N(0, 1)`). Multiplying by `sqrt(d_model)` (`16` for width 256) produced initial token vectors an order of magnitude larger than `SinusoidalPositionalEncoding` (`[-1, 1]`), drowning out positional information and causing early FP16 AMP overflows.
2. **Untied Embeddings & Output Projection**: With 32,000 subwords and three separate vocab matrices (`encoder.word_embedding`, `decoder.word_embedding`, `decoder.fc_out`), **81.6%** of the model's 30.1M parameters sat in duplicated vocabulary tables instead of Transformer blocks.
3. **Under-Scaled Batch & Collapsed Learning Rate**: Training with `batch_size=8` (~265 target tokens/step, ~100x smaller than Vaswani et al.) and `warmup_steps=100` decayed the inverse-square-root LR to `1.3e-5` after exposing only **2.87% of a single epoch**.
4. **Single-Domain Corpus**: Training exclusively on formal UN resolutions prevented generalization to everyday phrases and greetings.
5. **Decoding & Evaluation Limits**: Greedy-only decoding without BLEU/chrF tracking masked autoregressive quality issues.

## 2. Controlled Ablation (Original Baseline vs. Run 1 vs. Run 2)

Both new runs verified architectural correctness first with a 16-pair overfit sanity check (`loss -> 0.0004`, exact autoregressive matches) and kept 100% of existing unit tests green (`tie_weights=False, pre_norm=False` remain backward-compatible defaults).

| Aspect / Metric | Original SIYAQ (50k steps) | Colab Pro Run 1 (Post-Norm, 15k) | **Colab Pro Run 2 (Pre-Norm, 20k)** |
| --- | --- | --- | --- |
| **Architecture** | 3+3 Post-Norm, `d=256`, FFN `1024` | 6+6 Post-Norm, `d=512`, FFN `2048` | **6+6 Pre-Norm + Final LayerNorm, `d=512`, FFN `2048`** |
| **Initialization & Tying** | Default `N(0,1)`, untied (30.1M) | Xavier + `N(0, d^-0.5)`, tied (52.3M) | **Xavier + `N(0, d^-0.5)`, tied + FFN dropout (56.4M)** |
| **Dataset & Vocab** | UN Corpus (2.87% of 1 ep), 32K BPE | `opus-100` (500k), 16K BPE | **Strict-cleaned `opus-100` (908,949 pairs), 24K BPE** |
| **Effective Batch & LR** | `8`, `warmup=100`, peak `3e-4` | `256`, Noam `warmup=2500` | **`384` (`128x3`), Cosine `1.2e-3 -> 2e-5`, `warmup=1500`** |
| **Decoding** | Greedy only | Beam (`k=4, alpha=0.6`, early stop) | **Fixed Beam Search (`k=4, alpha=0.8`)** |
| **Best Validation NLL** | `6.1951` | `4.0271` | **`2.2999`** |
| **Validation Token Acc** | `20.02%` | `29.97%` | **`55.49%`** |
| **Held-Out SacreBLEU (300)** | N/A | `1.80` (`ratio=0.704`) | **`17.47`** (`ratio=0.944`, `BP=0.943`) |
| **Held-Out chrF (300)** | N/A | `17.88` | **`45.35`** |
| **SIYAQ 7 Prompts** | **0 / 7** | 4 / 7 | **7 / 7 passing** |

![Run 2 Pre-Norm Training and Validation Curves](../../assets/run2-training-curves.png)

## 3. Why Run 2 Outperformed Run 1 by Nearly 10x in BLEU

1. **Pre-Norm Residual Blocks (`pre_norm=True`, Xiong et al., 2020)**: Switching from Post-Norm to Pre-Norm with final LayerNorm eliminated gradient bottlenecks across the 6+6 stack, lowering validation NLL from `4.0271` to `2.2999` and lifting token accuracy from `29.97%` to `55.49%`.
2. **Strict Multi-Domain Corpus Cleaning**: Removing subtitle markup tags (`{...}`), leading UN paragraph numbers, Arabic diacritics/tatweel, and misaligned pairs across all 1M `opus-100` rows yielded **908,949** clean training pairs covering both everyday conversation and formal institutional prose.
3. **Larger Effective Batch & Cosine Schedule**: Scaling to `128 x 3 = 384` pairs/step on `bfloat16` increased throughput by +55% (`~18.6k tok/s` on L4) and exposed the model to ~9 full epochs.
4. **Fixed Beam Search Stopping (`src/evaluation/decoding.py`)**: Replacing premature termination with an upper-bound active-beam check raised the hypothesis-to-reference length ratio from `0.704` to `0.944`, resolving truncation on longer sentences.

## 4. Recorded Evidence & Reproducibility

- Exact Arabic outputs for all seven SIYAQ diagnostic prompts and four live demo prompts are preserved in [`colab_pro_run2_evidence.json`](colab_pro_run2_evidence.json).
- Step-by-step training and validation telemetry is recorded in [`colab_pro_run2_history.json`](colab_pro_run2_history.json).
- The exact model and training settings live in [`configs/colab_pro_prenorm.json`](../../../configs/colab_pro_prenorm.json), and the reproducible end-to-end notebook lives in [`colab/siyaq_colab_pro.ipynb`](../../../colab/siyaq_colab_pro.ipynb).
