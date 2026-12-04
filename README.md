# Swedish Grammaticality Scorer

A compact Swedish grammaticality scoring model that assigns a continuous score in `[0, 1]` to Swedish text: well-formed Swedish scores high, text with grammatical, morphological, syntactic or orthographic errors scores lower.

| Resource | Link |
| --- | --- |
| Source code | https://github.com/vemulayagnitha05/swedish-grammar-score |
| Model (Hugging Face) | [`vemulayagnitha05/swedish-grammar-score`](https://huggingface.co/vemulayagnitha05/swedish-grammar-score) |
| Training dataset (Hugging Face) | [`vemulayagnitha05/swedish-grammar-score-data`](https://huggingface.co/datasets/vemulayagnitha05/swedish-grammar-score-data) |
| Technical report | [`PAPER.md`](PAPER.md) |

- **Model:** `KB/bert-base-swedish-cased` fine-tuned with a single-output regression head (`BertForSequenceClassification`, `num_labels=1`, sigmoid at inference). **124,691,713 parameters** (limit: 1.3B).
- **Headline result** (held-out test split of the published dataset, 7,085 rows): Spearman `0.7524`, ROC-AUC `0.9433`, MAE `0.0932`. See `PAPER.md` for baselines, ablations and limitations.

## Repository structure

```text
.
├── predict.py              # Inference CLI: python predict.py --input ... --output ...
├── local_evaluate.py       # End-to-end evaluator (Spearman, ROC-AUC, samples/min)
├── requirements.txt        # Pinned dependencies
├── PAPER.md                # ~2-page technical report
├── data_processed/
│   ├── test_120_input.jsonl   # 120-row sample of the test split ({"id", "text"})
│   └── test_120_labels.jsonl  # Gold scores/labels for that sample
└── src/
    ├── config.py           # Global seed (42), paths, device selection
    ├── corruptions.py      # Rule-based Swedish error generators + synthetic target scores
    ├── build_dataset.py    # Builds the DaLAJ + Wikipedia dataset (optionally pushes to the Hub)
    ├── train.py            # Fine-tuning with soft BCE + in-batch pairwise ranking loss
    ├── eval_baseline.py    # Frozen mean-pooled encoder + SVR baseline
    └── error_analysis.py   # Per-source metrics and worst-error inspection
```

Model checkpoints (`outputs/`) and the full generated dataset (`data_processed/*`) are not committed; they are published on Hugging Face (links above).

## Setup

Python **3.11** is required (tested with 3.11.9 on Windows and 3.11.16 on macOS).

**Linux / macOS**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Windows (PowerShell)**

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Note: on Windows, the PyPI `torch==2.15.0` wheel is CPU-only, which is sufficient for inference. For GPU training on Windows or Linux, install the matching CUDA build of `torch==2.15.0` from https://pytorch.org before installing the remaining requirements.

## Inference

```bash
python predict.py --input test.jsonl --output scores.jsonl
```

- **Input JSONL:** one `{"id": ..., "text": "..."}` object per line. UTF-8, with or without BOM. Blank lines are skipped; malformed lines, missing `id`/`text`, or non-string `text` abort with an error that names the line.
- **Output JSONL:** one `{"id": ..., "score": <float in [0, 1]>}` per input record, in input order.
- **Model resolution order:** `--model <hf-id-or-path>` → `SWEDISH_GRAMMAR_MODEL` env var → `HF_MODEL_ID` in `predict.py` (`vemulayagnitha05/swedish-grammar-score`, downloaded from the Hub on first run, ~500 MB) → local `outputs/kb-bert-swedish-grammaticality`.
- **Options:** `--device auto|cpu|cuda|mps` (default `auto`), `--batch-size N`.
- **Long inputs:** texts longer than 510 subword tokens are split into overlapping windows and aggregated as `0.65 * mean + 0.35 * min`. Note that training used inputs truncated to 256 tokens, so behaviour on very long documents is less validated.

## Evaluation

```bash
python local_evaluate.py --input data_processed/test_120_input.jsonl --labels data_processed/test_120_labels.jsonl
```

This runs `predict.py` as a subprocess (timing includes Python start-up and model loading) and prints Spearman, ROC-AUC, wall time and samples/min. Expected metrics on this 120-row sample: Spearman `0.773`, ROC-AUC `0.944`. Throughput depends on hardware.

To evaluate on the full test split, use `src.error_analysis` (per-source breakdown and worst errors) after obtaining the dataset as described below.

## Reproducing training from scratch

All randomness is seeded with `SEED = 42` (`src/config.py`: Python `random`, NumPy and PyTorch, including CUDA/MPS generators). Dataset construction uses its own `random.Random(42)` and an MD5-based article split. Dependencies are pinned in `requirements.txt`.

### 1. Obtain the dataset

Either download the published dataset (recommended; identical to the data used for the reported results):

```bash
python -c "from datasets import load_dataset; load_dataset('vemulayagnitha05/swedish-grammar-score-data').save_to_disk('data_processed/hf_dataset')"
```

or rebuild it from the original sources (`sprakbanken-se/superlim-2`, config `dalaj-ged-superlim`, and `wikimedia/wikipedia`, shard `20231101.sv/train-00000-of-00005.parquet`):

```bash
python -m src.build_dataset
```

The rebuild is deterministic given the same upstream data. The upstream datasets are not pinned to a revision, so a future upstream change could alter the rebuilt data.

### 2. Train

```bash
python -m src.train --model-name KB/bert-base-swedish-cased --output-dir outputs/kb-bert-swedish-grammaticality --epochs 2 --batch-size 16 --grad-accum 2 --eval-batch-size 32 --max-length 256 --max-train-samples 32000 --pairwise-weight 0.35
```

The best epoch (by validation `0.5*Spearman + 0.5*ROC-AUC`) is saved together with `training_summary.json`. The reported model was trained on an Apple M5 (MPS, bfloat16 autocast) in about 15 minutes. Training on other hardware (CUDA, CPU) uses the same seeds but is not guaranteed to be bit-identical, because GPU kernels and mixed precision are not fully deterministic across platforms.

### 3. Baselines, ablations and error analysis

```bash
# Frozen encoder + SVR baselines (6,000 training samples)
python -m src.eval_baseline --model-name KB/bert-base-swedish-cased --output outputs/baseline_kb_bert.json --max-train 6000
python -m src.eval_baseline --model-name AI-Sweden-Models/ModernBERT-base --output outputs/baseline_modernbert.json --max-train 6000

# Equal-budget (12,000-sample) ablations
python -m src.train --source-filter dalaj_only --max-train-samples 12000 --output-dir outputs/ablation_dalaj_only
python -m src.train --source-filter synth_only --max-train-samples 12000 --output-dir outputs/ablation_synth_only
python -m src.train --source-filter all --pairwise-weight 0.0 --max-train-samples 12000 --output-dir outputs/ablation_no_pairwise
python -m src.train --source-filter all --pairwise-weight 0.35 --max-train-samples 12000 --output-dir outputs/ablation_all_12k

# Error analysis on the test split
python -m src.error_analysis --model outputs/kb-bert-swedish-grammaticality --split test
```

Run all commands from the repository root.

### 4. Optional: publish your own copies

```bash
hf auth login
python -m src.build_dataset --push-to-hub <hf-username>/<dataset-name>
python -m src.train ... --push-to-hub <hf-username>/<model-name>
```

## Data sources and licensing

- **DaLAJ-GED-Superlim 2.0** (Språkbanken Text, University of Gothenburg), licensed CC BY 4.0. Citation: Volodina & Mohammed (2025), DaLAJ-GED-Superlim 2.0, doi:[10.23695/kxvz-tx42](https://doi.org/10.23695/kxvz-tx42). Accessed via `sprakbanken-se/superlim-2`.
- **Swedish Wikipedia** (`wikimedia/wikipedia`, dump `20231101.sv`). Text licensed under CC BY-SA (and GFDL); see https://dumps.wikimedia.org/legal.html.
- **Synthetic corruptions** are derived from the Wikipedia text above and inherit its share-alike terms.
- **Base model:** `KB/bert-base-swedish-cased` (National Library of Sweden / KBLab). Its model card does not declare a license.

No license has yet been chosen for this repository's source code.
