# Grammaticality Scoring for Swedish Text with a Compact Fine-Tuned Encoder

## 1. Approach

We formulate Swedish grammaticality scoring as continuous scalar regression in $(0, 1)$ using a fine-tuned Swedish encoder (`KB/bert-base-swedish-cased`, 124.7M parameters—well below the 1.3B limit) topped with a single linear projection (`num_labels=1`) and a sigmoid output. We train with a composite objective combining soft binary cross-entropy against continuous target scores $y \in [0, 1]$ and an in-batch pairwise margin ranking loss ($\lambda = 0.35$) over sample pairs whose target scores differ by at least $0.15$. Soft BCE preserves smooth calibration across error severities rather than collapsing to $\{0, 1\}$, while the pairwise term directly optimizes rank order (aligned with Spearman correlation and ROC-AUC).

We chose a 125M Swedish-native BERT encoder over two main alternatives: (i) frozen mean-pooled embeddings paired with a support vector regressor (as in the starter baseline), because averaging token vectors dilutes 1–3 localized grammar mistakes across a paragraph; and (ii) larger causal LLMs or `large` encoders (~400M–1.2B parameters), because evaluation measures end-to-end throughput (`samples/min`) including model loading time. At inference (`predict.py`), we minimize imports, sort sequences by length before dynamic padding, run under `torch.inference_mode()`, and aggregate overlapping windows (`0.65 * mean + 0.35 * min`) only when inputs exceed 512 tokens.

## 2. Data

Because no single public Swedish dataset spans both authentic learner errors and graded multi-sentence degradation, we constructed a combined corpus (`67,187` train / `7,371` validation / `7,085` test; `~50/50` good/poor balance) from two disjoint sources:

1. **Real learner sentences (`sprakbanken-se/superlim-2`, `dalaj-ged-superlim`)**: We keep the official `train`/`dev`/`test` splits intact. Clean examples (`label=0`) receive score `0.96`; erroneous examples (`label=1`) are mapped by `meta.error_label` severity (`0.68` for punctuation-only `P`, `0.40–0.50` for single syntactic/morphological/lexical/orthographic tags `S/M/L/O`, and `0.28` for multi-tag errors). We also synthesize multi-sentence paragraphs (`dalaj_paragraph`) by concatenating 2–3 sentences from the same split with interpolated scores.
2. **Graded Wikipedia corruptions (`wikimedia/wikipedia`, `20231101.sv`)**: We extract clean 8–160-word Swedish paragraphs (hashed deterministically by article ID into disjoint splits so articles never leak across splits), assign clean scores in `[0.95, 0.99]`, and inject 1–4 Swedish-specific errors across seven families: agreement/determiner mismatches (`en`/`ett`, `ny`/`nytt`/`nya`, `sin`/`sitt`/`sina`), modal/infinitive verb errors, noun definiteness suffixes, V2/adjacent word swaps, obligatory function-word deletions, duplications, preposition confusions, and character typos. Targets decay smoothly by weighted error density normalized by text length.

## 3. Experiments

All runs used fixed seed `42`, `bfloat16` autocast on Apple M5 MPS (16 GB unified memory), AdamW (`lr=3e-5`, cosine warmup `6%`), effective batch size `32` (`16 x 2` grad accumulation), max sequence length `256`, and `2` epochs. We evaluated:

- **Frozen baselines**: Frozen mean-pooled `KB/bert-base-swedish-cased` + SVR and `AI-Sweden-Models/ModernBERT-base` + SVR (`6,000` training samples).
- **What did not work (label noise in DaLAJ reconstruction)**: Our initial dataset builder attempted to create minimal pairs (`dalaj_reconstructed`) by splicing `meta.confusion_pair.correction` into erroneous DaLAJ rows. Error analysis showed that multi-error SweLL learner sentences emit one DaLAJ row per span, so patching a single span left remaining errors intact while labeling the text `0.96` (e.g., *"Jag tackar alla lärare på Sfi som hjälper oss för att vi kunna bli bättre..."*). Removing `dalaj_reconstructed` raised test Spearman from `0.6596` to `0.7524` and ROC-AUC from `0.8951` to `0.9433`. Similarly, we restricted function-word deletion after observing that dropping `den` before dates (e.g., *"31 december 1987"*) leaves grammatical Swedish.
- **Controlled 12,000-sample ablations**: Comparing `synth_only`, `dalaj_only`, `all` without pairwise loss ($\lambda=0$), and `all` with pairwise loss ($\lambda=0.35$) at identical training budgets, plus scaling `all` to `32,000` samples.

## 4. Results

Results on the held-out `7,085`-sample test split (and `120`-sample latency benchmarks matching the starter `test.jsonl` size) measured on Apple M5 (16 GB):

| Model / Variant | Train Samples | Spearman | ROC-AUC | MAE |
| --- | ---: | ---: | ---: | ---: |
| Frozen `ModernBERT-base` + SVR (baseline) | 6,000 | 0.4506 | 0.7696 | 0.1848 |
| Frozen `KB-BERT` + SVR (baseline) | 6,000 | 0.6177 | 0.8576 | 0.1554 |
| Fine-tuned `KB-BERT` (`synth_only`, $\lambda=0.35$) | 12,000 | 0.6155 | 0.8551 | 0.1377 |
| Fine-tuned `KB-BERT` (`dalaj_only`, $\lambda=0.35$) | 12,000 | 0.6659 | 0.8948 | 0.1250 |
| Fine-tuned `KB-BERT` (`all`, $\lambda=0.0$) | 12,000 | 0.7358 | 0.9314 | 0.1020 |
| Fine-tuned `KB-BERT` (`all`, $\lambda=0.35$) | 12,000 | 0.7412 | 0.9305 | 0.1031 |
| **Fine-tuned `KB-BERT` (`all`, $\lambda=0.35$)** | **32,000** | **0.7524** | **0.9433** | **0.0932** |

End-to-end `predict.py` speed (including Python startup and model loading):
- **120-sample test slice (Apple M5 CPU)**: `2.68s` (**2,688 samples/min**).
- **120-sample test slice (Apple M5 MPS)**: `2.8s` (**2,617 samples/min**; Spearman `0.773`, ROC-AUC `0.944`).
- **Full 7,085-sample test split (Apple M5 MPS)**: `23.5s` (**18,096 samples/min**).

On the two prompt reference examples, the final model outputs **`0.3242`** (expected `~0.3`) and **`0.9572`** (expected `~0.98`).

## 5. Limitations

Inspecting the largest test discrepancies reveals three concrete failure modes:

1. **Subtle semantic or collocational errors**: Sentences that are syntactically well-formed but use an unnatural verb or preposition often receive high scores—for example, *"Vi körde bil dit, men många människor använder buss och tåg"* (`använder` instead of `åker`, predicted `0.966` vs. target `0.480`) and *"Tavlan kan ses i Nationalmuseum"* (`i` instead of `på`, predicted `0.968` vs. target `0.684`).
2. **Typos inside rare proper nouns**: Subword tokenizers struggle to flag character swaps in foreign names such as *"George Maniaecs"* (for *Maniakes*, predicted `0.967`).
3. **Context-dependent pronoun references & DaLAJ label noise**: Isolated sentences like *"Men den har många nya ord..."* cannot be reliably judged without prior discourse context, while a small fraction of `dalaj-ged-superlim` rows labeled `0` still contain ungrammatical learner syntax (e.g., *"Det finns storfamiljer och en små familjer"*, which our model appropriately penalized to `0.394`).
