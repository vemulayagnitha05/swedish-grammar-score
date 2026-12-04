"""CLI inference script for Swedish grammaticality scoring."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Published fine-tuned checkpoint (https://huggingface.co/vemulayagnitha05/swedish-grammar-score).
HF_MODEL_ID = "vemulayagnitha05/swedish-grammar-score"
LOCAL_FALLBACK_DIR = Path(__file__).resolve().parent / "outputs" / "kb-bert-swedish-grammaticality"


def resolve_model_source(explicit_model: str | None) -> str:
    """Resolve model path or Hugging Face Hub ID."""
    if explicit_model:
        return explicit_model
    env_model = os.environ.get("SWEDISH_GRAMMAR_MODEL")
    if env_model:
        return env_model
    if HF_MODEL_ID:
        return HF_MODEL_ID
    if LOCAL_FALLBACK_DIR.exists():
        return str(LOCAL_FALLBACK_DIR)
    raise ValueError(
        "No model specified. Pass --model, set HF_MODEL_ID in predict.py, "
        "or train a local checkpoint first."
    )


def select_device(device_arg: str = "auto") -> torch.device:
    if device_arg != "auto":
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_chunks(
    texts: list[str],
    tokenizer: AutoTokenizer,
    max_length: int,
    stride: int = 256,
) -> tuple[list[list[int]], list[int]]:
    """Tokenize texts without padding and split overlong inputs into overlapping chunks."""
    chunk_ids: list[list[int]] = []
    owner_idx: list[int] = []
    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id
    body_limit = max_length - (2 if cls_id is not None and sep_id is not None else 0)

    encodings = tokenizer(
        texts,
        add_special_tokens=False,
        truncation=False,
        verbose=False,
    )["input_ids"]

    for doc_idx, ids in enumerate(encodings):
        if len(ids) <= body_limit:
            seq = ([cls_id] if cls_id is not None else []) + ids + ([sep_id] if sep_id is not None else [])
            chunk_ids.append(seq)
            owner_idx.append(doc_idx)
        else:
            step = max(64, body_limit - stride)
            for start in range(0, len(ids), step):
                window = ids[start : start + body_limit]
                if not window:
                    break
                seq = ([cls_id] if cls_id is not None else []) + window + ([sep_id] if sep_id is not None else [])
                chunk_ids.append(seq)
                owner_idx.append(doc_idx)
                if start + body_limit >= len(ids):
                    break

    return chunk_ids, owner_idx


@torch.inference_mode()
def score_texts(
    texts: list[str],
    model_source: str,
    batch_size: int | None = None,
    device_arg: str = "auto",
) -> list[float]:
    """Score a list of Swedish texts on [0, 1] using length-sorted dynamic batching."""
    if not texts:
        return []

    device = select_device(device_arg)
    if batch_size is None:
        batch_size = 64 if device.type in ("cuda", "mps") else 32

    tokenizer = AutoTokenizer.from_pretrained(model_source)
    model = AutoModelForSequenceClassification.from_pretrained(model_source)
    model.eval()
    model.to(device)

    max_pos = getattr(model.config, "max_position_embeddings", 512)
    max_length = min(int(max_pos), 512) if int(max_pos) <= 512 else 1024
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    chunk_ids, owner_idx = build_chunks(texts, tokenizer, max_length=max_length)
    order = sorted(range(len(chunk_ids)), key=lambda i: len(chunk_ids[i]))

    chunk_scores = [0.0] * len(chunk_ids)
    use_cuda_amp = device.type == "cuda"

    for start in range(0, len(order), batch_size):
        batch_pos = order[start : start + batch_size]
        max_b = max(len(chunk_ids[i]) for i in batch_pos)
        input_ids = torch.full((len(batch_pos), max_b), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((len(batch_pos), max_b), dtype=torch.long)

        for row_i, orig_i in enumerate(batch_pos):
            seq = chunk_ids[orig_i]
            input_ids[row_i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            attention_mask[row_i, : len(seq)] = 1

        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)

        if use_cuda_amp:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits.squeeze(-1)
        else:
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits.squeeze(-1)

        probs = torch.sigmoid(logits).float().cpu().tolist()
        if isinstance(probs, float):
            probs = [probs]
        for orig_i, prob in zip(batch_pos, probs):
            chunk_scores[orig_i] = float(min(1.0, max(0.0, prob)))

    # Aggregate chunk scores per input document (min-biased mean for long texts).
    grouped: list[list[float]] = [[] for _ in range(len(texts))]
    for c_score, doc_i in zip(chunk_scores, owner_idx):
        grouped[doc_i].append(c_score)

    final_scores: list[float] = []
    for doc_scores in grouped:
        if len(doc_scores) == 1:
            final_scores.append(doc_scores[0])
        else:
            mean_s = sum(doc_scores) / len(doc_scores)
            min_s = min(doc_scores)
            final_scores.append(0.65 * mean_s + 0.35 * min_s)

    return final_scores


def load_records(path: Path) -> list[dict]:
    """Read and validate input JSONL records of the form {"id": ..., "text": "..."}.

    Fails fast (before model loading) with the offending line number instead of a raw traceback.
    `utf-8-sig` transparently accepts files with a UTF-8 byte-order mark (common on Windows).
    """
    records: list[dict] = []
    with path.open("r", encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{line_no}: invalid JSON ({exc.msg}).") from None
            if not isinstance(rec, dict) or "id" not in rec or "text" not in rec:
                raise SystemExit(f'{path}:{line_no}: each record must be an object with "id" and "text".')
            if not isinstance(rec["text"], str):
                raise SystemExit(f'{path}:{line_no}: "text" must be a string, got {type(rec["text"]).__name__}.')
            records.append(rec)
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Score grammatical correctness of Swedish texts.")
    parser.add_argument("--input", required=True, type=Path, help="Input JSONL path.")
    parser.add_argument("--output", required=True, type=Path, help="Output JSONL path.")
    parser.add_argument("--model", type=str, default=None, help="Optional model path or HF Hub ID.")
    parser.add_argument("--batch-size", type=int, default=None, help="Optional inference batch size.")
    parser.add_argument("--device", type=str, default="auto", help="Device: auto, cpu, mps, or cuda.")
    args = parser.parse_args()

    records = load_records(args.input)

    model_source = resolve_model_source(args.model)
    scores = score_texts(
        [r["text"] for r in records],
        model_source,
        batch_size=args.batch_size,
        device_arg=args.device,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for rec, score in zip(records, scores):
            f.write(json.dumps({"id": rec["id"], "score": round(score, 6)}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
