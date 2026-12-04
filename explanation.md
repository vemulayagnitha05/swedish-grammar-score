# Project Walkthrough & Submission Guide

This document explains the solution in plain terms so you can understand every design decision, talk through it confidently in an interview, reproduce everything from scratch, and complete the final submission steps before **December 4, 23:59 CET**.

---

## 1. How the Approach Works (and Why We Chose It)

### Goal
Given any Swedish text (a single sentence or a multi-sentence paragraph), output a continuous grammaticality score between `0` and `1` where clean, natural Swedish scores close to `1.0` and text with grammatical, morphological, syntactic, or spelling errors scores lower.

### Why Fine-Tune `KB/bert-base-swedish-cased`?
- **Why not the frozen embedding + SVR baseline?**
  The starter baseline passes each text through a frozen `ModernBERT-large` model, averages all token vectors, and trains an SVR. Averaging token vectors washes out 1–3 local grammar mistakes inside an otherwise valid paragraph. Fine-tuning an encoder end-to-end lets attention layers focus directly on agreement mismatches, missing words, and word-order errors.
- **Why not a ~1B parameter LLM?**
  The constraint allows `< 1.3B` parameters, **but evaluation also grades speed (`samples/min`) including model loading time**. `KB/bert-base-swedish-cased` has **124.7M parameters** (~500 MB), was pretrained by the National Library of Sweden (KBLab) on ~15–20 GB of diverse Swedish text with whole-word masking, loads in ~2 seconds, and runs **~4x faster** than the `ModernBERT-large` baseline while dramatically outperforming frozen embeddings.

### How the Training Data Was Built
No single dataset covers both authentic Swedish learner mistakes and graded multi-sentence errors, so [src/build_dataset.py](src/build_dataset.py) combines two disjoint sources into **67,187 train / 7,371 validation / 7,085 test** rows (`~50/50` `good`/`poor` balance):

1. **Real human learner errors (`sprakbanken-se/superlim-2`, `dalaj-ged-superlim`)**
   - Clean sentences (`label=0`) are scored `0.96`.
   - Erroneous sentences (`label=1`) are mapped by `meta.error_label` severity (`0.68` for punctuation-only `P`, `0.40–0.50` for single syntactic/morphological/lexical/orthographic tags `S/M/L/O`, `0.28` for multi-tag errors).
   - We also concatenate 2–3 sentences within the same split (`dalaj_paragraph`) with interpolated scores so the model sees real learner mistakes embedded in multi-sentence inputs.
2. **Clean Swedish Wikipedia + Graded Corruptions (`wikimedia/wikipedia`, `20231101.sv`)**
   - Articles are hashed deterministically by ID into disjoint `train`/`validation`/`test` splits so no article ever leaks across splits.
   - Clean paragraphs (8–160 words) receive scores in `[0.95, 0.99]`.
   - [src/corruptions.py](src/corruptions.py) injects **1 to 4 Swedish-specific errors** across seven families:
     - **Agreement & determiners**: `en`/`ett`, `den`/`det`/`de`, `ny`/`nytt`/`nya`, `sin`/`sitt`/`sina`, etc.
     - **Verb morphology**: modal/`att` + finite verb (`kan kommer` instead of `kan komma`) or dropped `-er`/`-ar`.
     - **Noun inflection**: definiteness/plural suffix mismatches.
     - **Word order / V2 violations**: swapping adjacent words inside clauses.
     - **Obligatory function-word deletion & duplication**: dropping/repeating `att`, `som`, `är`, `var`, `har`, `hade`, `inte`, `en`, `ett`, `med`, `från`, `det`, `till`.
     - **Preposition/pronoun confusions**: `i`/`på`, `till`/`för`, `från`/`av`, `sig`/`den`, `var`/`vart`, etc.
     - **Character typos**: single-letter drops, swaps, or doublings.
   - Corrupted texts receive a smooth density-based score in `[0.06, 0.88]` (more errors in shorter text → lower score).

### Important Lesson Learned (Good Interview Talking Point!)
Initially, we tried to reconstruct clean pairs from DaLAJ by splicing `meta.confusion_pair.correction` into erroneous sentences (`dalaj_reconstructed`). Running [src/error_analysis.py](src/error_analysis.py) revealed that when a SweLL learner sentence has multiple errors, DaLAJ emits one row per error span—so fixing just one span left the other errors intact while falsely labeling the sentence `0.96` (`good`). Removing `dalaj_reconstructed` and preventing `delete_func` from dropping `den` before dates (where *"31 december 1987"* is still grammatical) jumped test **Spearman from `0.6596` → `0.7524`** and **ROC-AUC from `0.8951` → `0.9433`**.

### Loss Function & Inference Optimization
- **Training ([src/train.py](src/train.py))**:
  $$\mathcal{L} = \text{BCEWithLogitsLoss}(\hat{z}, y) + 0.35 \cdot \text{PairwiseMarginLoss}(\sigma(\hat{z}))$$
  - Soft BCE keeps predicted probabilities smoothly calibrated in `(0, 1)`.
  - Vectorized in-batch pairwise ranking pushes any higher-scored sample above any lower-scored sample ($\Delta y \ge 0.15$) in the batch, directly optimizing **Spearman** and **ROC-AUC**.
- **Inference ([predict.py](predict.py))**:
  - Imports only `argparse`, `json`, `os`, `pathlib`, `torch`, and `transformers` for minimal startup latency.
  - Sorts inputs by token length before dynamic padding, runs under `torch.inference_mode()`, then restores exact input order.
  - For inputs exceeding 512 tokens, splits into overlapping chunks and aggregates via `0.65 * mean + 0.35 * min` so a single broken section still lowers the document score.

---

## 2. Measured Results Summary (Apple M5, 16 GB)

| Model / Variant | Train Samples | Spearman | ROC-AUC | MAE |
| --- | ---: | ---: | ---: | ---: |
| Frozen `ModernBERT-base` + SVR | 6,000 | 0.4506 | 0.7696 | 0.1848 |
| Frozen `KB-BERT` + SVR | 6,000 | 0.6177 | 0.8576 | 0.1554 |
| Fine-tuned `KB-BERT` (`synth_only`, $\lambda=0.35$) | 12,000 | 0.6155 | 0.8551 | 0.1377 |
| Fine-tuned `KB-BERT` (`dalaj_only`, $\lambda=0.35$) | 12,000 | 0.6659 | 0.8948 | 0.1250 |
| Fine-tuned `KB-BERT` (`all`, $\lambda=0.0$) | 12,000 | 0.7358 | 0.9314 | 0.1020 |
| Fine-tuned `KB-BERT` (`all`, $\lambda=0.35$) | 12,000 | 0.7412 | 0.9305 | 0.1031 |
| **Fine-tuned `KB-BERT` (`all`, $\lambda=0.35$)** | **32,000** | **0.7524** | **0.9433** | **0.0932** |

- **Prompt sanity check**: Poor Swedish example scored **`0.3242`** (expected `~0.3`); clean Swedish example scored **`0.9572`** (expected `~0.98`).
- **End-to-end `predict.py` speed (including startup + model loading)**:
  - `120` samples via `local_evaluate.py`: **`2.5s`** (**`2,881 samples/min`**), Spearman `0.773`, ROC-AUC `0.944` (`2.68s` / `2,688 samples/min` forced on CPU).
  - `7,085` test samples: **`23.5s`** (**`18,096 samples/min`**).

---

## 3. What Must Be Done Before Submission (Checklist)

Complete these steps using **your own** Hugging Face and GitHub accounts before **December 4 at 23:59 CET**:

1. **Log into Hugging Face** (create a free account + a `Write` access token at `huggingface.co/settings/tokens` if needed):
   ```bash
   .venv/bin/hf auth login
   ```
2. **Publish the training dataset to Hugging Face Hub**:
   ```bash
   .venv/bin/python -c "from datasets import load_from_disk; load_from_disk('data_processed/hf_dataset').push_to_hub('<your-hf-username>/swedish-grammaticality-mix')"
   ```
3. **Publish the trained model to Hugging Face Hub**:
   ```bash
   .venv/bin/python -c "from transformers import AutoModelForSequenceClassification, AutoTokenizer; m=AutoModelForSequenceClassification.from_pretrained('outputs/kb-bert-swedish-grammaticality'); t=AutoTokenizer.from_pretrained('outputs/kb-bert-swedish-grammaticality'); m.push_to_hub('<your-hf-username>/kb-bert-swedish-grammaticality'); t.push_to_hub('<your-hf-username>/kb-bert-swedish-grammaticality')"
   ```
4. **Update `HF_MODEL_ID` in `predict.py` (line 14)**:
   Change:
   ```python
   HF_MODEL_ID = ""
   ```
   to:
   ```python
   HF_MODEL_ID = "<your-hf-username>/kb-bert-swedish-grammaticality"
   ```
   *(Critical: When the interviewer runs `python predict.py --input test.jsonl --output scores.jsonl`, `outputs/` will NOT exist in the GitHub repo, so `predict.py` MUST pull your model from Hugging Face Hub via `HF_MODEL_ID`.)*
5. **Test `predict.py` against the interviewer's starter `evaluate.py`**:
   Clone the interviewer's starter repository alongside this folder and run:
   ```bash
   python evaluate.py --repo /path/to/swedish_grammer_score
   ```
   Verify it downloads your model from Hugging Face Hub, prints the Markdown metrics table cleanly, and passes all format checks. *(Optionally include the starter `data/test.jsonl` result in `PAPER.md` before finalizing.)*
6. **Push the code to your GitHub repository**:
   `.gitignore` already excludes `.venv/`, `data_processed/`, and `outputs/` so only clean source code, `requirements.txt`, `README.md`, `PAPER.md`, and `explanation.md` are pushed (or remove `explanation.md` if you prefer only `README.md` and `PAPER.md` in the public repo):
   ```bash
   git init
   git add .
   git commit -m "Swedish grammaticality scoring model"
   git branch -M main
   git remote add origin https://github.com/<your-github-username>/<your-repo>.git
   git push -u origin main
   ```
7. **Prepare the final 2-page paper (`PAPER.md`)**:
   Review `PAPER.md` (export to PDF if preferred) and add your GitHub URL, Hugging Face model ID, and Hugging Face dataset ID.
8. **Send all 4 items to the interviewer**:
   - GitHub repository link
   - Hugging Face model ID (`<your-hf-username>/kb-bert-swedish-grammaticality`)
   - Hugging Face dataset ID (`<your-hf-username>/swedish-grammaticality-mix`)
   - The ~2-page paper (`PAPER.md` / PDF)

---

## 4. How to Reproduce Everything From Scratch

All random seeds are fixed (`SEED = 42` in `src/config.py`) and all 55 dependencies are pinned in `requirements.txt`.

### Step 1: Create environment & install pinned packages
```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Step 2: Rebuild the dataset deterministically
```bash
python -m src.build_dataset
```
*(Optional: add `--push-to-hub <your-hf-username>/swedish-grammaticality-mix` to upload directly after building.)*

### Step 3: Train the final model from scratch
```bash
python -m src.train \
  --model-name KB/bert-base-swedish-cased \
  --output-dir outputs/kb-bert-swedish-grammaticality \
  --epochs 2 \
  --batch-size 16 \
  --grad-accum 2 \
  --eval-batch-size 32 \
  --max-length 256 \
  --max-train-samples 32000 \
  --pairwise-weight 0.35
```
*(Optional: add `--push-to-hub <your-hf-username>/kb-bert-swedish-grammaticality` to upload directly after training.)*

### Step 4: Run inference & evaluation
```bash
# Score any JSONL file matching {"id": ..., "text": "..."}
python predict.py --input data_processed/test_120_input.jsonl --output scores.jsonl

# Benchmark Spearman, ROC-AUC, and Samples/min end-to-end
python local_evaluate.py \
  --input data_processed/test_120_input.jsonl \
  --labels data_processed/test_120_labels.jsonl
```

### Step 5 (Optional): Reproduce baselines & ablations
```bash
# Frozen encoder + SVR baselines
python -m src.eval_baseline --model-name KB/bert-base-swedish-cased --output outputs/baseline_kb_bert.json --max-train 6000
python -m src.eval_baseline --model-name AI-Sweden-Models/ModernBERT-base --output outputs/baseline_modernbert.json --max-train 6000

# 12k equal-budget ablations
python -m src.train --source-filter dalaj_only --max-train-samples 12000 --output-dir outputs/ablation_dalaj_only
python -m src.train --source-filter synth_only --max-train-samples 12000 --output-dir outputs/ablation_synth_only
python -m src.train --source-filter all --pairwise-weight 0.0 --max-train-samples 12000 --output-dir outputs/ablation_no_pairwise
python -m src.train --source-filter all --pairwise-weight 0.35 --max-train-samples 12000 --output-dir outputs/ablation_all_12k

# Error analysis on test split
python -m src.error_analysis --model outputs/kb-bert-swedish-grammaticality --split test
```
