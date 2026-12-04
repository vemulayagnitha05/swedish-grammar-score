# Grammaticality Scoring for Swedish Text with a Compact Fine-Tuned Encoder

**Code:** https://github.com/vemulayagnitha05/swedish-grammar-score · **Model:** https://huggingface.co/vemulayagnitha05/swedish-grammar-score · **Dataset:** https://huggingface.co/datasets/vemulayagnitha05/swedish-grammar-score-data

## 1. Objective and Approach

The goal is a model that assigns Swedish text a continuous score in $[0, 1]$, with well-formed text scoring higher than text with grammatical, morphological, syntactic or orthographic errors. We treat this as scalar regression with a fine-tuned Swedish encoder, `KB/bert-base-swedish-cased` (124.7M parameters, well below the 1.3B limit), topped with a single linear output (`num_labels=1`) and a sigmoid. The training objective is soft binary cross-entropy against continuous targets $y \in [0, 1]$, plus an in-batch pairwise margin loss ($\lambda = 0.35$) over pairs whose targets differ by at least $0.15$ (margin $\min(0.5\,\Delta y, 0.4)$ on predicted probabilities). Soft BCE keeps outputs graded rather than binary; the pairwise term targets rank order, which Spearman and ROC-AUC measure.

We preferred a fine-tuned 125M encoder over (i) frozen mean-pooled embeddings with a regressor, because averaging token vectors dilutes one to three localized errors across a paragraph, and (ii) larger encoders or LLMs, because end-to-end throughput, including model loading, is also evaluated. At inference (`predict.py`), inputs are sorted by length for dynamic padding and run under `torch.inference_mode()`. Inputs longer than 510 subword tokens are split into overlapping windows, aggregated as `0.65 * mean + 0.35 * min`.

## 2. Data

No single public Swedish dataset covers both authentic learner errors and graded multi-sentence degradation, so we combined two sources into 67,187 train / 7,371 validation / 7,085 test rows (46% / 51% / 50% labelled `good`).

1. **Learner sentences: DaLAJ-GED-Superlim 2.0** (`sprakbanken-se/superlim-2`, CC BY 4.0). The official train/dev/test splits are kept. Correct sentences get target 0.96. Erroneous sentences are mapped by error tag: 0.68 for punctuation-only (`P`), 0.40/0.44/0.48/0.50 for single `S`/`M`/`L`/`O` tags, and 0.28 for multiple tags. We also build 2–3-sentence paragraphs from sentences of the same split (`dalaj_paragraph`): clean paragraphs get 0.97, mixed ones an interpolated score in $[0.15, 0.75]$.
2. **Graded Wikipedia corruptions** (`wikimedia/wikipedia`, `20231101.sv`, first of five shards; CC BY-SA). One clean 8–160-word paragraph is taken per article. Articles are assigned to splits by a seeded MD5 hash of the article ID, so no article spans splits. Clean paragraphs get targets drawn uniformly from $[0.95, 0.99]$. Corrupted copies receive one to four rule-based errors from seven operator families: confusion sets (`en`/`ett`, `den`/`det`/`de`, adjective agreement such as `ny`/`nytt`/`nya`, and prepositions such as `i`/`på`), verb form after modals/`att`, noun suffix changes, adjacent-word swaps, function-word deletion, duplication, and character typos. Targets decay with severity-weighted error density, $0.95\exp(-1.18\,w/n^{0.38})$, clamped to $[0.06, 0.88]$.

## 3. Experiments

All runs used seed 42, AdamW (lr $3\times10^{-5}$, weight decay 0.01, cosine schedule with 6% warmup), effective batch size 32 (16 × 2 gradient accumulation), maximum length 256, two epochs, and selection of the best epoch by validation $0.5\,\rho + 0.5\,\text{AUC}$. Training ran on an Apple M5 (MPS, bfloat16 autocast). We compare:

- **Frozen baselines:** mean-pooled `KB/bert-base-swedish-cased` and `AI-Sweden-Models/ModernBERT-base` embeddings with an SVR (6,000 training samples).
- **Equal-budget ablations (12,000 samples):** synthetic-only, DaLAJ-only, all data without pairwise loss ($\lambda = 0$), and all data with it ($\lambda = 0.35$).
- **Scaling:** all data, $\lambda = 0.35$, 32,000 samples (the released model; about half of the training split).

**What did not work.** An earlier dataset version built "corrected" DaLAJ sentences (`dalaj_reconstructed`) by splicing the annotated correction into an erroneous sentence. Error analysis showed that multi-error learner sentences appear as one DaLAJ row per error span. Fixing one span therefore left other errors in place, under a 0.96 "good" target (e.g., *"Jag tackar alla lärare på Sfi som hjälper oss för att vi kunna bli bättre..."*). We removed these rows. We measured a test Spearman of 0.6596 (ROC-AUC 0.8951) before the change, against 0.7524 (0.9433) for the final model. This comparison is not controlled: the test split itself changed when the dataset was rebuilt, the earlier run was not logged, and the decision was informed by test-set results.

## 4. Results

Table 1 reports results on the held-out test split. All values are taken from the saved run summaries (`training_summary.json`, `baseline_*.json`).

| Model / Variant | Train Samples | Spearman | ROC-AUC | MAE |
| --- | ---: | ---: | ---: | ---: |
| Frozen `ModernBERT-base` + SVR | 6,000 | 0.4506 | 0.7696 | 0.1848 |
| Frozen `KB-BERT` + SVR | 6,000 | 0.6177 | 0.8576 | 0.1554 |
| Fine-tuned `KB-BERT`, synthetic only, $\lambda=0.35$ | 12,000 | 0.6155 | 0.8551 | 0.1377 |
| Fine-tuned `KB-BERT`, DaLAJ only, $\lambda=0.35$ | 12,000 | 0.6659 | 0.8948 | 0.1250 |
| Fine-tuned `KB-BERT`, all, $\lambda=0.0$ | 12,000 | 0.7358 | 0.9314 | 0.1020 |
| Fine-tuned `KB-BERT`, all, $\lambda=0.35$ | 12,000 | 0.7412 | 0.9305 | 0.1031 |
| **Fine-tuned `KB-BERT`, all, $\lambda=0.35$ (released)** | **32,000** | **0.7524** | **0.9433** | **0.0932** |

Fine-tuning clearly beats frozen embeddings. Combining learner and synthetic data outperforms either source alone at equal budget (+0.075 to +0.126 Spearman), and more data helps (+0.011). The pairwise loss changed Spearman by +0.005 and ROC-AUC by −0.001. With a single seed, this is within run-to-run noise, so we do not claim a benefit from it. Baselines used fewer training samples than the fine-tuned models.

**End-to-end `predict.py` runs** (including Python start-up and model loading), re-measured on an Intel Core 7 150U CPU (16 GB RAM, Windows, Python 3.11.9). On the 120-row test sample: Spearman 0.773, ROC-AUC 0.944, 10.3 s (701 samples/min). On the full 7,085-row test split: Spearman 0.752, ROC-AUC 0.943, 182 s (2,333 samples/min). The published Hub checkpoint produced identical scores to the local one. The author also measured 120-row runs on the Apple M5 of about 2.7 s (CPU) and 2.8 s (MPS); these were not logged.

## 5. Limitations

1. **Constructed targets.** Scores are hand-designed constants (seven values for erroneous DaLAJ rows) or formulas, not human ratings. Clean texts get 0.96, 0.97 or a random value in $[0.95, 0.99]$ depending on source. A perfect good/poor classifier would reach only Spearman 0.88 against these targets. Reported Spearman therefore partly measures agreement with our labelling scheme and may not transfer to differently scored data.
2. **Shortcuts.** Erroneous DaLAJ sentences are longer than correct ones (mean 20.8 vs. 13.3 words in training). Text length alone reaches ROC-AUC 0.68 on the DaLAJ test rows, so the model may partly rely on length.
3. **Synthetic label noise.** Some corruptions remain grammatical. Swedish permits omitting `har` in subordinate clauses and often `att`/`som`; `i`/`på` and `till`/`för` are frequently interchangeable; some adjacent swaps are valid. The rules also have known defects: the verb-form rule truncates any word ending in *-er*/*-ar* (including nouns), the roman numeral *I* can be rewritten as *På*, and later operations can overwrite earlier ones, so in up to 13% of corrupted rows the target counts more errors than are visible.
4. **Evaluation protocol.** Results come from a single seed, on a test split produced by the same pipeline as the training data. Some dataset design decisions were made after inspecting test results. No external, independently annotated benchmark was used.
5. **Observed failure modes.** (a) Semantic or collocational errors in otherwise well-formed sentences get high scores, e.g. *"Vi körde bil dit, men många människor använder buss och tåg"* (predicted 0.966, target 0.480). (b) Typos in rare proper nouns go undetected (*"George Maniaecs"*, 0.967). (c) Isolated sentences whose acceptability depends on discourse context are hard to judge. A few DaLAJ rows labelled correct contain errors (e.g., *"Det finns storfamiljer och en små familjer"*, which the model scored 0.394).
6. **Long inputs.** Training truncated inputs to 256 tokens, while inference uses windows of up to 510 tokens. All data here is at most 160 words, so behaviour on long documents is untested.

**Future work:** human-rated evaluation data; length-matched sampling; part-of-speech-aware corruptions; pair-aware batching that exploits the clean/corrupted pairs; multiple seeds.

**Data and licensing.** DaLAJ-GED-Superlim 2.0: Volodina & Mohammed (2025), Språkbanken Text, doi:10.23695/kxvz-tx42, CC BY 4.0. Swedish Wikipedia text: CC BY-SA. The base model `KB/bert-base-swedish-cased` is from KBLab, National Library of Sweden.
