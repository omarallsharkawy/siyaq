# SIYAQ

From-scratch PyTorch implementation of the Transformer architecture from [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762) for **English-to-Arabic neural machine translation**, complete with explicit attention math, a memory-bounded data pipeline, a paper-to-code walkthrough, and a reproducible Google Colab Pro training workflow that achieves **7/7** on the project's diagnostic prompts and **17.47 SacreBLEU / 45.35 chrF** on held-out multi-domain test pairs.

[Architecture walkthrough](notebooks/03_transformer.ipynb) · [Paper Summary PDF](docs/Transformer_and_DFlash_Paper_Summary.pdf) · [Trained weights (Hugging Face)](https://huggingface.co/rassmos/siyaq-transformer-en-ar) · [Colab Pro notebook](colab/siyaq_colab_pro.ipynb) · [Pre-Norm results](docs/phases/model-development/colab-pro-prenorm-results.md) · [Local setup & training](docs/guides/local-training.md) · [Documentation](docs/README.md)

---

## Architecture

Multi-head scaled dot-product attention, sinusoidal positional encodings, residual connections, encoder/decoder stacks, and beam search are implemented explicitly in [`src/models/transformer.py`](src/models/transformer.py) and [`src/evaluation/decoding.py`](src/evaluation/decoding.py) — with **no `nn.Transformer`, no `nn.MultiheadAttention`, and no pretrained weights**.

<p align="center">
  <a href="notebooks/assets/paper/figure-1-transformer.png">
    <img src="notebooks/assets/paper/figure-1-transformer.png" alt="Original Transformer encoder-decoder architecture from Attention Is All You Need, Figure 1" width="340">
  </a>
</p>

<p align="center"><sub>Vaswani et al. (2017), Figure 1. <a href="notebooks/assets/paper/README.md">Source and attribution</a> · Click to enlarge.</sub></p>

Our upgraded **Transformer Base** configuration (`configs/colab_pro_prenorm.json`) uses **6 encoder + 6 decoder blocks**, model width **512**, **8 attention heads** (`d_head = 64`), a **2,048-unit FFN** with dropout `0.1`, **Pre-Norm residuals** with final LayerNorm, **Xavier + scaled-embedding initialization**, and **tied weights** (Section 3.4) over a shared **24,000-token SentencePiece BPE** vocabulary (**56.4M parameters**). The constructor defaults (`tie_weights=False, pre_norm=False`) remain fully backward-compatible with the original post-norm checkpoints and regression suite.

<details>
<summary>Scaled dot-product and multi-head attention (Figure 2)</summary>

<p align="center">
  <a href="notebooks/assets/paper/figure-2-attention.png">
    <img src="notebooks/assets/paper/figure-2-attention.png" alt="Scaled dot-product and multi-head attention from Attention Is All You Need, Figure 2" width="520">
  </a>
</p>

<p align="center"><sub>Vaswani et al. (2017), Figure 2. <a href="notebooks/assets/paper/README.md">Source and attribution</a>.</sub></p>

`SelfAttention.forward` computes `softmax(QK^T / sqrt(d_head))V` with Boolean masking (`True = blocked`) before softmax, guards fully masked rows against `NaN` gradients, concatenates all heads, and applies the output projection. In cross-attention, queries come from the Arabic decoder state while keys and values come from the English encoder memory.

</details>

See the [paper-to-code guide](docs/features/transformer/paper-to-code.md) for a block-by-block mapping of equations, masks, and tensor shapes.

---

## Results: From Baseline Failure to Working Translator

The initial laptop-budget baseline (RTX 3060 6 GB, 3+3 post-norm blocks, `batch_size=8`, `warmup=100`, UN Corpus only) reached `6.1951` validation NLL after 50,000 updates (2.87% of one epoch) and failed all seven diagnostic prompts.

Diagnosing and fixing the root causes — embedding initialization scaling (`N(0, 1/sqrt(d_model))`), Section 3.4 weight tying, Pre-Norm residual placement (Xiong et al., 2020), strict multi-domain cleaning on `Helsinki-NLP/opus-100` (`908,949` pairs), Cosine LR with effective batch `384`, and proper beam-search stopping (`beam_size=4, length_penalty=0.8`) — produced a **nearly 10x BLEU jump** and **7/7 passing diagnostic translations** on a single Colab Pro **NVIDIA L4** GPU (`bfloat16`):

| Experiment | Model & Norm | Dataset / Vocab | Updates (Eff. Batch) | Val NLL | Token Acc | Held-Out BLEU (300) | Held-Out chrF | SIYAQ 7 Prompts |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Original Baseline** | 3+3 Post-Norm, `d=256`, untied (30.1M) | UN Corpus (2.87% of 1 ep), 32K BPE | 50,000 (`8`) | `6.1951` | `20.02%` | N/A | N/A | `0 / 7` |
| **Colab Pro Run 1** | 6+6 Post-Norm, `d=512`, tied (52.3M) | `opus-100` (500k), 16K BPE | 15,000 (`256`) | `4.0271` | `29.97%` | `1.80` | `17.88` | `4 / 7` |
| **Colab Pro Run 2** | **6+6 Pre-Norm, `d=512`, tied (56.4M)** | **Strict-cleaned `opus-100` (909k), 24K BPE** | **20,000 (`384`)** | **`2.2999`** | **`55.49%`** | **`17.47`** | **`45.35`** | **`7 / 7`** |

<p align="center">
  <img src="docs/assets/run2-training-curves.png" alt="Run 2 Pre-Norm Transformer Base training loss, validation NLL, and token accuracy curves" width="760">
</p>

All seven diagnostic prompts — covering greetings, questions, informal slang (`"how are u"`), and formal institutional sentences (`"The committee approved the resolution."`, `"The meeting will begin tomorrow."`) — now produce accurate, fluent Arabic translations. Full ablation details and exact Arabic outputs are recorded in the [Colab Pro Pre-Norm results report](docs/phases/model-development/colab-pro-prenorm-results.md) and [`colab_pro_run2_evidence.json`](docs/phases/model-development/colab_pro_run2_evidence.json). Historical baseline measurements remain archived in [extended results](docs/phases/model-development/extended-training-results.md).

---

## Quick Start

### Option A: Train & Evaluate on Google Colab Pro (Recommended)

Open [`colab/siyaq_colab_pro.ipynb`](colab/siyaq_colab_pro.ipynb) on Google Colab with an **L4** or **A100** GPU and run all cells in order:

1. Clones `siyaq` and installs lightweight dependencies without overwriting Colab's PyTorch/CUDA build.
2. Verifies the explicit Transformer implementation with unit tests and a 16-pair overfit sanity check (`loss -> 0.0004`).
3. Downloads, strictly cleans, deduplicates, and BPE-encodes `Helsinki-NLP/opus-100` (`ar-en`, 908,949 training pairs, 24K shared BPE).
4. Trains the 56.4M Pre-Norm Transformer Base (`bfloat16`, Cosine LR, auto-resume, `best.pt` + `last.pt` retention only).
5. Plots training curves, runs Beam Search (`k=4, alpha=0.8`), computes SacreBLEU & chrF, and runs live translation demos.

### Option B: Local Setup & UN Corpus Pipeline

For full local reproduction (Python 3.12, `venv`, streaming 20M-pair UN Parallel Corpus pipeline, stateful resume, and FastAPI serving), follow the [local manual](docs/guides/local-training.md):

```bash
source .venv/bin/activate
python scripts/train.py --fresh --config configs/efficient_training.json
```

See the [UN corpus pipeline guide](docs/features/un-corpus/resource-efficient-pipeline.md), [training tools guide](docs/features/training/efficient-training.md), and [FastAPI serving guide](docs/features/inference/local-api.md) for details.

---

## Interactive Notebooks

1. [Explore the corpus](notebooks/01_data_exploration.ipynb) — source distributions and cleaning policy.
2. [Prepare model inputs](notebooks/02_data_preparation.ipynb) — BPE tokenization, target shifting, and masks.
3. [Build the Transformer](notebooks/03_transformer.ipynb) — explicit attention, sinusoidal positions, residuals, FFN, and curves.
4. [Run inference](notebooks/04_inference.ipynb) — checkpoint loading, decoding, and recorded outputs.
5. [Train on Colab Pro](colab/siyaq_colab_pro.ipynb) — end-to-end Pre-Norm Transformer Base training, Beam Search, and BLEU/chrF evaluation.
6. [DFlash speculative decoding](colab/siyaq_dflash_colab.ipynb) — experimental 9.2M block-diffusion drafter (`100%` lossless match, `1.71x` fewer target passes, `1.61x` GPU speedup).

Saved outputs are preserved in `notebooks/`; see [notebook requirements](notebooks/README.md).

---

## Repository Layout

```text
app/          FastAPI gateway, model worker, routes, and HTTP contracts
colab/        End-to-end Google Colab Pro training and evaluation notebook
configs/      Data preparation, local training, and Colab Pro Pre-Norm configs
src/
  data/       Streaming, cleaning, tokenization, and dynamic-padded batching
  models/     Explicit PyTorch Transformer (Post-Norm / Pre-Norm, optional weight tying)
  training/   Token-weighted training engine, AMP, and checkpoint state
  evaluation/ Greedy & beam-search decoding, inference service, and offline evaluation
scripts/      Runnable CLI entry points
notebooks/    Narrated walkthroughs, diagrams, and historical evidence snapshots
tests/        Regression and contract test suite
docs/         Guides, paper-to-code map, and experiment reports
```

Run commands from the repository root. Local datasets, checkpoints, logs, and `.venv/` are Git-ignored.

## References

- Vaswani et al. (2017), [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762). Original figures reproduced with [attribution and provenance](notebooks/assets/paper/README.md).
- Xiong et al. (2020), [*On Layer Normalization in the Transformer Architecture*](https://arxiv.org/abs/2002.04745) (Pre-Norm residual stability).
- Tiedemann (2012) & Zhang et al. (2020), [*OPUS-100*](https://huggingface.co/datasets/Helsinki-NLP/opus-100) multilingual parallel corpus (`ar-en`).
- Ziemski, Junczys-Dowmunt, and Pouliquen (2016), *The United Nations Parallel Corpus v1.0*. [Source record](docs/phases/data-preparation/overview.md).
