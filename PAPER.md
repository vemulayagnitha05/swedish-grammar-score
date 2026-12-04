# Grammaticality Scoring for Swedish Text with a Compact Fine-Tuned Encoder

**Code:** https://github.com/vemulayagnitha05/swedish-grammar-score · **Model:** https://huggingface.co/vemulayagnitha05/swedish-grammar-score · **Dataset:** https://huggingface.co/datasets/vemulayagnitha05/swedish-grammar-score-data

## 1. Objective and approach

The task is to give Swedish text a score between 0 and 1, where higher scores indicate more grammatically well-formed text. I approached this as a regression problem and fine-tuned the Swedish `KB/bert-base-swedish-cased` encoder. The model has 124.7 million parameters, comfortably below the 1.3B limit. A single linear output layer (`num_labels=1`) and sigmoid produce the final score.

Training combines soft binary cross-entropy against continuous targets with an in-batch pairwise margin loss (λ = 0.35). The pairwise loss is applied to examples whose target scores differ by at least 0.15; its margin is `min(0.5 × Δy, 0.4)` on predicted probabilities. Soft BCE keeps the output graded, while the pairwise term encourages the model to rank better-formed text above less well-formed text.

I chose a fine-tuned 125M encoder rather than frozen mean-pooled embeddings or a larger language model. Averaging frozen token embeddings can dilute one or two local errors across an entire paragraph. A larger model would also increase inference cost, while throughput is part of the evaluation. At inference, `predict.py` sorts inputs by length for dynamic padding and uses `torch.inference_mode()`. Text longer than 510 subword tokens is split into overlapping windows; window scores are combined as `0.65 × mean + 0.35 × min`.

## 2. Data

No single public Swedish dataset provides both authentic learner errors and graded, multi-sentence degradation. I therefore combined two sources, producing 67,187 training rows, 7,371 validation rows and 7,085 test rows. The proportion labelled `good` is 46%, 51% and 50%, respectively.

1. **Learner sentences — DaLAJ-GED-Superlim 2.0** (`sprakbanken-se/superlim-2`, CC BY 4.0). I kept the official train/dev/test splits. Correct sentences receive 0.96. Erroneous sentences are mapped from their error tags: 0.68 for punctuation-only (`P`), 0.40/0.44/0.48/0.50 for single S/M/L/O tags, and 0.28 for multiple tags. I also formed two- or three-sentence paragraphs from sentences within the same split (`dalaj_paragraph`). Clean paragraphs receive 0.97; mixed paragraphs receive an interpolated score between 0.15 and 0.75.

2. **Graded Wikipedia corruptions** (`wikimedia/wikipedia`, `20231101.sv`, first of five shards; CC BY-SA). I selected one clean paragraph of 8–160 words per article. A seeded MD5 hash of the article ID assigns articles to splits, preventing an article from appearing in more than one split. Clean paragraphs receive targets sampled uniformly from 0.95 to 0.99. Corrupted copies receive one to four rule-based errors from seven families: (1) confusion-set substitutions (en/ett, den/det/de, adjective agreement such as ny/nytt/nya, and prepositions such as i/på); (2) verb-form changes after modals or `att`; (3) noun-suffix changes; (4) adjacent-word swaps; (5) function-word deletion; (6) duplication; and (7) character-level typos. Targets decrease with severity-weighted error density according to `0.95 × exp(−1.18 × w / n^0.38)`, clipped to the range 0.06–0.88.

## 3. Experiments

All runs used seed 42, AdamW (learning rate 3 × 10⁻⁵, weight decay 0.01), a cosine schedule with 6% warmup, effective batch size 32 (16 × 2 gradient accumulation), maximum sequence length 256 and two epochs. The best epoch was selected using validation `0.5 × Spearman + 0.5 × ROC-AUC`. Training ran on an Apple M5 using MPS with bfloat16 autocast.

I compared:
- **Frozen baselines:** mean-pooled `KB/bert-base-swedish-cased` and `AI-Sweden-Models/ModernBERT-base` embeddings with an SVR, trained on 6,000 samples.
- **Equal-budget ablations (12,000 samples):** synthetic-only, DaLAJ-only, all data without pairwise loss (λ = 0), and all data with pairwise loss (λ = 0.35).
- **Scaling:** all data with λ = 0.35 and 32,000 training samples, which is the released model and about half of the training split.

**A dataset decision that changed the results.** An earlier version created “corrected” DaLAJ sentences (`dalaj_reconstructed`) by inserting an annotated correction into an erroneous sentence. Error analysis showed that a learner sentence with several errors could appear as one row per error span. Correcting only one span therefore left other errors in the sentence, even though the row received a high “good” target of 0.96. One example was *“Jag tackar alla lärare på Sfi som hjälper oss för att vi kunna bli bättre...”*. I removed these reconstructed rows. The earlier run had test Spearman 0.6596 and ROC-AUC 0.8951; the final run reached 0.7524 and 0.9433. This is not a controlled comparison: rebuilding the dataset also changed the test split, the earlier run was not logged, and I made the decision after inspecting test-set results.

## 4. Results

Table 1 shows results on the held-out test split. Values are taken from the saved run summaries (`training_summary.json` and `baseline_*.json`).

**Table 1.** Held-out test results for the baselines, ablations and released model.

| Model / variant | Training samples | Spearman | ROC-AUC | MAE |
| --- | ---: | ---: | ---: | ---: |
| Frozen `ModernBERT-base` + SVR | 6,000 | 0.4506 | 0.7696 | 0.1848 |
| Frozen `KB-BERT` + SVR | 6,000 | 0.6177 | 0.8576 | 0.1554 |
| Fine-tuned `KB-BERT`, synthetic only, λ = 0.35 | 12,000 | 0.6155 | 0.8551 | 0.1377 |
| Fine-tuned `KB-BERT`, DaLAJ only, λ = 0.35 | 12,000 | 0.6659 | 0.8948 | 0.1250 |
| Fine-tuned `KB-BERT`, all data, λ = 0 | 12,000 | 0.7358 | 0.9314 | 0.1020 |
| Fine-tuned `KB-BERT`, all data, λ = 0.35 | 12,000 | 0.7412 | 0.9305 | 0.1031 |
| **Released model: fine-tuned `KB-BERT`, all data, λ = 0.35** | **32,000** | **0.7524** | **0.9433** | **0.0932** |

Fine-tuning performs better than the frozen-embedding baselines. At the same training budget, combining learner and synthetic data also performs better than using either source alone, with a Spearman improvement of 0.075–0.126. Increasing the training set to 32,000 samples adds a further 0.011. The pairwise loss changes Spearman by +0.005 and ROC-AUC by −0.001. Since the experiments use one seed, this difference may be within run-to-run variation; I therefore do not claim a clear benefit from the pairwise term. The frozen baselines also use fewer training samples than the fine-tuned models.

**End-to-end inference speed.** These timings include Python start-up and model loading and were measured on an Intel Core 7 150U CPU (16 GB RAM, Windows, Python 3.11.9). On a 120-example sample from my own test split — not the organisers’ `data/test.jsonl` — prediction took 10.3 seconds (701 samples/min), with Spearman 0.773 and ROC-AUC 0.944. On the full 7,085-row test split, prediction took 182 seconds (2,333 samples/min), with Spearman 0.752 and ROC-AUC 0.943. The published Hugging Face checkpoint produced the same scores as the local checkpoint. I also measured approximately 2.7 seconds on Apple M5 CPU and 2.8 seconds on MPS for 120 rows; these measurements were not logged.

## 5. Limitations

1. **Constructed targets.** Scores are hand-designed constants (seven values for erroneous DaLAJ rows) or formula-based targets, not human ratings. Clean text receives 0.96, 0.97 or a random value between 0.95 and 0.99, depending on its source. A perfect good/poor classifier would reach only Spearman 0.88 against these targets. The reported correlation therefore partly measures agreement with the labelling scheme and may not transfer to data scored differently.

2. **Potential shortcuts.** Erroneous DaLAJ sentences are longer on average than correct ones (20.8 versus 13.3 words in the training data). Text length alone reaches ROC-AUC 0.68 on DaLAJ test rows, so the model may partly use length as a signal.

3. **Noise in synthetic labels.** Some generated corruptions remain grammatical. Swedish allows omission of `har` in subordinate clauses and often `att` or `som`; i/på and till/för can also be interchangeable. Some adjacent-word swaps are valid. The rules have known defects: the verb-form rule truncates any word ending in `-er` or `-ar`, including nouns; the Roman numeral `I` can be changed to `På`; and later operations can overwrite earlier ones. As a result, in up to 13% of corrupted rows, the target counts more errors than are visible in the text.

4. **Evaluation protocol.** Results use a single seed and a test split generated by the same pipeline as the training data. Some dataset design decisions were made after inspecting test results. I did not evaluate on an external, independently annotated benchmark.

5. **Observed failure cases.** The model can give high scores to sentences that are grammatically well formed but semantically or collocationally odd. For example, *“Vi körde bil dit, men många människor använder buss och tåg”* received 0.966 although its target was 0.480. It also misses some typos in rare proper nouns: *“George Maniaecs”* received 0.967. Finally, judging an isolated sentence can be difficult when acceptability depends on wider discourse context. Some DaLAJ rows labelled correct also contain errors; for example, *“Det finns storfamiljer och en små familjer”* was scored 0.394 by the model (arguably correctly).

6. **Long inputs.** Training truncated inputs to 256 tokens, while inference uses windows of up to 510 tokens. The dataset paragraphs contain at most 160 words, so performance on long documents has not been tested.

**Future work:** collect human-rated evaluation data, use length-matched sampling, improve the part-of-speech awareness of corruptions, use pair-aware batching for clean/corrupted pairs, and run experiments with multiple seeds.

**Data and licensing.** DaLAJ-GED-Superlim 2.0: Volodina & Mohammed (2025), Språkbanken Text, DOI: 10.23695/kxvz-tx42, CC BY 4.0. Swedish Wikipedia text is CC BY-SA. The base model `KB/bert-base-swedish-cased` is from KBLab, National Library of Sweden.
