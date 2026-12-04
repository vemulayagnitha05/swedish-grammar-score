---
language:
- sv
library_name: transformers
base_model: KB/bert-base-swedish-cased
datasets:
- vemulayagnitha05/swedish-grammar-score-data
metrics:
- spearmanr
- roc_auc
tags:
- grammaticality
- grammatical-error-detection
- regression
- swedish
---

# Swedish Grammaticality Scorer

Fine-tuned `KB/bert-base-swedish-cased` that assigns Swedish text a continuous grammaticality score in `[0, 1]` (higher means more grammatical).

- **Architecture:** `BertForSequenceClassification` with a single output (`num_labels=1`). The score is `sigmoid(logit)`.
- **Parameters:** 124,691,713.
- **Code, training and evaluation:** https://github.com/vemulayagnitha05/swedish-grammar-score
- **Training data:** https://huggingface.co/datasets/vemulayagnitha05/swedish-grammar-score-data

## Usage

```python
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

repo = "vemulayagnitha05/swedish-grammar-score"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForSequenceClassification.from_pretrained(repo).eval()

texts = ["Jag heter Anna och jag bor i Stockholm.", "Jag har inte några pengar men jag vill köpa en ny bil igår."]
with torch.inference_mode():
    enc = tok(texts, padding=True, truncation=True, max_length=256, return_tensors="pt")
    scores = torch.sigmoid(model(**enc).logits.squeeze(-1)).tolist()
print(scores)
```

For JSONL batch scoring, with windowing for inputs longer than 512 tokens, use `predict.py` from the GitHub repository:

```bash
python predict.py --input test.jsonl --output scores.jsonl
```

## Training

Two epochs with soft binary cross-entropy against continuous targets, plus an in-batch pairwise margin ranking loss (λ = 0.35). AdamW, lr 3e-5, cosine schedule, effective batch 32, maximum length 256, seed 42. The training set is a 32,000-row sample of the dataset's training split. See `training_summary.json` and the paper in the GitHub repository.

## Evaluation (held-out test split, 7,085 rows)

| Spearman | ROC-AUC | MAE |
| ---: | ---: | ---: |
| 0.7524 | 0.9433 | 0.0932 |

Targets are constructed (DaLAJ error-tag mappings and synthetic corruption scores), not human ratings. See the limitations below.

## Limitations

- Scores reflect agreement with a constructed labelling scheme, and may not transfer to differently annotated data.
- Erroneous learner sentences in the training data are longer on average than correct ones, so the model may partly rely on text length.
- Synthetic corruptions contain some label noise, including corruptions that are still grammatical.
- Semantic or collocational errors in well-formed sentences, and typos in rare proper nouns, are often missed.
- Trained on inputs of at most 256 tokens; behaviour on long documents is less validated.
- Single training seed.

## Data and licensing

Trained on DaLAJ-GED-Superlim 2.0 (Språkbanken Text, CC BY 4.0, doi:10.23695/kxvz-tx42) and Swedish Wikipedia text (CC BY-SA) with synthetic corruptions. The base model `KB/bert-base-swedish-cased` (KBLab, National Library of Sweden) does not declare a license on its model card. **No license is declared for this fine-tuned model until the base model's terms are confirmed.**
