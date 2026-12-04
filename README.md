# Swedish Grammaticality Scorer

A fast, reproducible Swedish grammaticality scoring model (`< 1.3B` parameters) that assigns a continuous score in `[0, 1]` to Swedish text, where well-formed Swedish scores higher than text with grammatical, morphological, syntactic, or orthographic errors.

## Repository Structure

```text
.
├── predict.py              # Submission CLI: python predict.py --input ... --output ...
├── local_evaluate.py       # End-to-end evaluator (Spearman, ROC-AUC, Samples/min)
├── requirements.txt        # Pinned dependencies for exact reproducibility
├── PAPER.md                # Short ~2-page technical report
└── src/
    ├── config.py           # Global seed (42), paths, and device selection
    ├── corruptions.py      # Swedish linguistic error generators & continuous scoring
    ├── build_dataset.py    # Builds DaLAJ + Wikipedia synthetic dataset (and pushes to HF Hub)
    ├── train.py            # Fine-tunes encoder with soft BCE + pairwise ranking loss
    ├── eval_baseline.py    # Frozen mean-pooled encoder + SVR baseline
    └── error_analysis.py   # Per-source metrics and failure-mode inspection
```

## Setup

Python `3.11` is recommended. Install exact pinned dependencies:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Inference (`predict.py`)

```bash
python predict.py --input test.jsonl --output scores.jsonl
```

- **Input JSONL**: `{"id": ..., "text": "..."}` per line.
- **Output JSONL**: `{"id": ..., "score": <float in [0, 1]>}` per line, preserving input order.
- By default, `predict.py` resolves `HF_MODEL_ID` (once set in `predict.py`), `SWEDISH_GRAMMAR_MODEL` env var, or the local checkpoint at `outputs/kb-bert-swedish-grammaticality`. You can also pass `--model <hf-id-or-path>` and `--device auto|cpu|mps|cuda`.

## Reproducing Training From Scratch

All random seeds are fixed (`SEED = 42` across `random`, `numpy`, and `torch`).

1. **Build the dataset** (combines `sprakbanken-se/superlim-2` `dalaj-ged-superlim` with clean Swedish Wikipedia paragraphs from `wikimedia/wikipedia` `20231101.sv` and graded synthetic corruptions):

```bash
python -m src.build_dataset
```

To publish the dataset to Hugging Face Hub at the same time:

```bash
hf auth login
python -m src.build_dataset --push-to-hub <your-hf-username>/swedish-grammaticality-mix
```

2. **Train the model** (`KB/bert-base-swedish-cased`, ~124.9M parameters):

```bash
python -m src.train \
  --model-name KB/bert-base-swedish-cased \
  --output-dir outputs/kb-bert-swedish-grammaticality \
  --epochs 2 \
  --batch-size 16 \
  --grad-accum 2 \
  --max-length 256 \
  --max-train-samples 32000 \
  --pairwise-weight 0.35
```

To push the trained checkpoint to Hugging Face Hub:

```bash
python -m src.train \
  --model-name KB/bert-base-swedish-cased \
  --output-dir outputs/kb-bert-swedish-grammaticality \
  --epochs 2 \
  --batch-size 16 \
  --grad-accum 2 \
  --max-length 256 \
  --max-train-samples 32000 \
  --pairwise-weight 0.35 \
  --push-to-hub <your-hf-username>/kb-bert-swedish-grammaticality
```

After pushing, set `HF_MODEL_ID = "<your-hf-username>/kb-bert-swedish-grammaticality"` at the top of `predict.py` so evaluators can run `python predict.py --input test.jsonl --output scores.jsonl` directly from Hugging Face Hub.

3. **Evaluate end-to-end**:

```bash
python local_evaluate.py \
  --input data_processed/test_120_input.jsonl \
  --labels data_processed/test_120_labels.jsonl
```

Or run the interviewer starter repo's `evaluate.py --repo /path/to/this/repo`.
