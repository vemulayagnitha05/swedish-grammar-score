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

This model estimates how grammatically well formed a piece of Swedish text is. It returns a score between 0 and 1; higher scores indicate closer agreement with the patterns labelled as well formed in the training data. The score is an estimate, not a human judgement.

## Model details

- **Base model:** `KB/bert-base-swedish-cased`
- **Architecture:** `BertForSequenceClassification` with one output unit (`num_labels=1`)
- **Output:** sigmoid applied to the model logit
- **Parameter count:** 124,691,713
- **Training code:** https://github.com/vemulayagnitha05/swedish-grammar-score
- **Training dataset:** https://huggingface.co/datasets/vemulayagnitha05/swedish-grammar-score-data

## Use the model

```python
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

model_id = "vemulayagnitha05/swedish-grammar-score"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForSequenceClassification.from_pretrained(model_id)
model.eval()

texts = [
    "Jag heter Anna och bor i Stockholm.",
    "Jag har inte några pengar men jag vill köpa en ny bil igår.",
]

inputs = tokenizer(
    texts,
    padding=True,
    truncation=True,
    max_length=256,
    return_tensors="pt",
)
with torch.inference_mode():
    logits = model(**inputs).logits.squeeze(-1)
    scores = torch.sigmoid(logits).tolist()

for text, score in zip(texts, scores):
    print(f"{score:.3f}\t{text}")
```

For JSONL files, use the command-line interface in the GitHub repository:

```bash
python predict.py --input test.jsonl --output scores.jsonl
```

The script handles long inputs by splitting them into overlapping windows. The example above truncates each input to 256 tokens.

## Training

The released checkpoint was fine-tuned for two epochs on a 32,000-example sample from the training split. The objective combines soft binary cross-entropy against continuous targets with an in-batch pairwise margin loss (weight 0.35). The run used AdamW with a learning rate of `3e-5`, a cosine schedule, an effective batch size of 32, maximum sequence length of 256 and seed 42. The training code and full settings are in the GitHub repository.

## Evaluation

The following results are on the project's held-out test split (7,085 examples). The targets are constructed from source labels and synthetic corruption rules; they are not human ratings.

| Spearman correlation | ROC-AUC | Mean absolute error |
| ---: | ---: | ---: |
| 0.7524 | 0.9433 | 0.0932 |

## Limitations

- The scores reflect the dataset's constructed target values and may not transfer to a different annotation scheme.
- Learner sentences labelled as erroneous are longer on average than correct sentences. The model may partly use length as a signal.
- Some synthetic changes produce grammatical Swedish, so the training labels contain noise.
- The model can miss semantic or collocational problems and spelling errors in uncommon proper nouns.
- Training used a maximum sequence length of 256 tokens. Long-document performance has not been evaluated separately.
- The reported experiment used one random seed.

## Data and licensing

The training data combines DaLAJ-GED-Superlim 2.0 from Språkbanken Text (DOI: 10.23695/kxvz-tx42) and Swedish Wikipedia text with rule-based corruptions. See the dataset card for source details and attribution.

The base model, `KB/bert-base-swedish-cased`, does not state a license in its Hugging Face model card. No license is declared for this fine-tuned model until the base model's terms are confirmed.
