# Swedish Grammaticality Scorer

This project scores the grammaticality of Swedish text on a scale from 0 to 1. Higher scores indicate text that is closer to the grammatical patterns represented in the training data. The score is a model estimate, not a formal assessment or a human rating.

## Project links

| Resource | Link |
| --- | --- |
| Source code | https://github.com/vemulayagnitha05/swedish-grammar-score |
| Trained model | https://huggingface.co/vemulayagnitha05/swedish-grammar-score |
| Dataset | https://huggingface.co/datasets/vemulayagnitha05/swedish-grammar-score-data |
| Technical report | [PAPER.md](PAPER.md) |

## Model and results

The model is `KB/bert-base-swedish-cased`, fine-tuned with one output unit. A sigmoid is applied to its output to produce a score between 0 and 1. The released checkpoint contains 124,691,713 parameters, within the task limit of 1.3 billion.

On the project's held-out test split (7,085 examples), the model achieved Spearman correlation 0.7524, ROC-AUC 0.9433 and mean absolute error 0.0932 against the dataset's constructed targets. These results describe performance on this dataset; they should not be read as results on an independently human-rated benchmark.

## Repository contents

```text
.
├── predict.py
├── local_evaluate.py
├── requirements.txt
├── PAPER.md
├── hf_cards/
│   ├── model_README.md
│   └── dataset_README.md
├── data_processed/
│   ├── test_120_input.jsonl
│   └── test_120_labels.jsonl
└── src/
    ├── config.py
    ├── corruptions.py
    ├── build_dataset.py
    ├── train.py
    ├── eval_baseline.py
    └── error_analysis.py
```

The trained checkpoint and complete processed dataset are hosted on Hugging Face rather than stored in this Git repository.

## Installation

Use Python 3.11.

```bash
python -m venv .venv
```

Activate the environment, then install the pinned dependencies:

```bash
# Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

The pinned PyTorch package supports CPU inference. For training with a GPU, install a PyTorch build that matches the available accelerator before installing the remaining requirements.

## Run predictions

```bash
python predict.py --input test.jsonl --output scores.jsonl
```

The input file must contain one JSON object per line, with `id` and `text` fields:

```json
{"id": "example-1", "text": "Jag bor i Sverige."}
```

The output contains the same IDs and one score per input row:

```json
{"id": "example-1", "score": 0.91}
```

Blank lines are skipped. Invalid JSON, missing fields or a non-string `text` value produce an error that identifies the input line. Scores are written in the same order as the input records.

By default, the script downloads the published model from Hugging Face on its first run. You can select another model or local checkpoint with `--model`, or set `SWEDISH_GRAMMAR_MODEL`.

Useful options:

- `--device auto|cpu|cuda|mps` selects the inference device. `auto` uses an available accelerator, otherwise CPU.
- `--batch-size N` sets the inference batch size.

Inputs longer than the model's single-window limit are divided into overlapping windows. Their scores are combined using `0.65 × mean + 0.35 × minimum`. The model was trained with a maximum sequence length of 256 tokens, so results on long documents are less well tested.

## Run the included sample evaluation

The repository includes a 120-example sample and its labels:

```bash
python local_evaluate.py --input data_processed/test_120_input.jsonl --labels data_processed/test_120_labels.jsonl
```

This runs the prediction script and reports Spearman correlation, ROC-AUC, elapsed time and throughput. The sample metrics reported in the paper are Spearman 0.773 and ROC-AUC 0.944. Throughput depends on the machine and includes process start-up and model loading.

## Reproduce training

The commands below assume that the dataset has been downloaded or rebuilt and saved under `data_processed/hf_dataset`.

### 1. Download the published dataset

```bash
python -c "from datasets import load_dataset; load_dataset('vemulayagnitha05/swedish-grammar-score-data').save_to_disk('data_processed/hf_dataset')"
```

To rebuild it from the source datasets instead, run:

```bash
python -m src.build_dataset
```

The build script uses DaLAJ-GED-Superlim 2.0 and a Swedish Wikipedia dump. The upstream dataset revisions are not pinned, so rebuilding at a later date may produce different data if the source datasets change. Downloading the published dataset is the best way to use the exact splits reported in the paper.

### 2. Fine-tune the model

```bash
python -m src.train --model-name KB/bert-base-swedish-cased --output-dir outputs/kb-bert-swedish-grammaticality --epochs 2 --batch-size 16 --grad-accum 2 --eval-batch-size 32 --max-length 256 --max-train-samples 32000 --pairwise-weight 0.35
```

The training configuration uses seed 42, AdamW, a learning rate of `3e-5`, a cosine learning-rate schedule and an effective batch size of 32. The best checkpoint is selected using the validation score defined in the paper. Small numerical differences can occur across hardware and software environments.

### 3. Run baselines and analysis

See `PAPER.md` for the baseline and ablation settings. The scripts are:

```bash
python -m src.eval_baseline --model-name KB/bert-base-swedish-cased --output outputs/baseline_kb_bert.json --max-train 6000
python -m src.error_analysis --model outputs/kb-bert-swedish-grammaticality --split test
```

Run commands from the repository root.

## Data sources and attribution

The dataset combines DaLAJ-GED-Superlim 2.0 from Språkbanken Text (DOI: [10.23695/kxvz-tx42](https://doi.org/10.23695/kxvz-tx42)) and Swedish Wikipedia text from the `20231101.sv` dump. The Wikipedia paragraphs are also used to create deliberately corrupted training examples. The dataset card describes the transformations, labels, attribution and source terms in more detail.

The base model is `KB/bert-base-swedish-cased`. Its Hugging Face model card does not state a license. The fine-tuned model is therefore published without a declared model license pending confirmation of the base model's terms. No license has been selected for the source code in this repository.
