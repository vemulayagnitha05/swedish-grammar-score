"""Train a Swedish grammaticality scoring encoder with soft BCE + pairwise ranking loss."""

from __future__ import annotations

import argparse
import json
import math
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from datasets import load_from_disk
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, roc_auc_score
from torch.utils.data import BatchSampler, DataLoader, Dataset
from tqdm import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

from src.config import DATA_DIR, DEFAULT_BASE_MODEL, OUTPUT_DIR, SEED, get_device, set_seed


class TextScoreDataset(Dataset):
    """Minimal dataset holding texts and continuous grammaticality targets."""

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.texts = [r["text"] for r in rows]
        self.scores = [float(r["score"]) for r in rows]
        self.labels = [1 if r["label"] == "good" else 0 for r in rows]
        self.lengths = [len(t) for t in self.texts]

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> tuple[str, float, int]:
        return self.texts[idx], self.scores[idx], self.labels[idx]


class LengthBucketBatchSampler(BatchSampler):
    """Group similar-length examples within noisy pools to cut padding overhead."""

    def __init__(self, lengths: list[int], batch_size: int, seed: int) -> None:
        self.lengths = lengths
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        indices = rng.permutation(len(self.lengths))
        pool_size = self.batch_size * 50
        batches: list[list[int]] = []
        for start in range(0, len(indices), pool_size):
            pool = indices[start : start + pool_size]
            pool = sorted(pool.tolist(), key=lambda i: self.lengths[i])
            for b_start in range(0, len(pool), self.batch_size):
                batches.append(pool[b_start : b_start + self.batch_size])
        rng.shuffle(batches)
        return iter(batches)

    def __len__(self) -> int:
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size


def make_collate_fn(tokenizer: Any, max_length: int):
    """Dynamic padding collator for fast batching."""

    def collate(batch: list[tuple[str, float, int]]) -> dict[str, torch.Tensor]:
        texts, scores, labels = zip(*batch)
        enc = tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        enc["scores"] = torch.tensor(scores, dtype=torch.float32)
        enc["labels_bin"] = torch.tensor(labels, dtype=torch.long)
        return enc

    return collate


def compute_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pairwise_weight: float,
) -> torch.Tensor:
    """Combine soft BCEWithLogitsLoss with vectorized in-batch pairwise margin ranking."""
    bce = nn.functional.binary_cross_entropy_with_logits(logits, targets)
    if pairwise_weight <= 0.0 or logits.numel() < 2:
        return bce

    probs = torch.sigmoid(logits)
    diff_y = targets.unsqueeze(1) - targets.unsqueeze(0)
    mask = diff_y >= 0.15
    if not mask.any():
        return bce

    desired_margin = torch.clamp(0.5 * diff_y[mask], max=0.40)
    diff_p = probs.unsqueeze(1) - probs.unsqueeze(0)
    pair_loss = torch.relu(desired_margin - diff_p[mask]).mean()
    return bce + pairwise_weight * pair_loss


def _amp_context(device: torch.device):
    if device.type in ("mps", "cuda"):
        return torch.autocast(device_type=device.type, dtype=torch.bfloat16)
    return nullcontext()


@torch.inference_mode()
def evaluate_split(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    """Compute Spearman correlation, ROC-AUC, and MAE on a DataLoader."""
    model.eval()
    preds: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    bin_labels: list[np.ndarray] = []

    for batch in loader:
        inputs = {
            k: v.to(device)
            for k, v in batch.items()
            if k not in ("scores", "labels_bin")
        }
        with _amp_context(device):
            logits = model(**inputs).logits.squeeze(-1)
        probs = torch.sigmoid(logits.float()).cpu().numpy()
        preds.append(probs)
        targets.append(batch["scores"].numpy())
        bin_labels.append(batch["labels_bin"].numpy())

    y_pred = np.concatenate(preds)
    y_true = np.concatenate(targets)
    y_bin = np.concatenate(bin_labels)

    spearman = float(spearmanr(y_true, y_pred).statistic)
    roc_auc = float(roc_auc_score(y_bin, y_pred))
    mae = float(mean_absolute_error(y_true, y_pred))
    return {
        "spearman": round(spearman, 4),
        "roc_auc": round(roc_auc, 4),
        "mae": round(mae, 4),
    }


def _filter_rows(rows: list[dict[str, Any]], source_filter: str) -> list[dict[str, Any]]:
    if source_filter == "all":
        return rows
    if source_filter == "dalaj_only":
        return [r for r in rows if r["source"].startswith("dalaj_")]
    if source_filter == "synth_only":
        return [r for r in rows if r["source"].startswith("wiki_")]
    raise ValueError(f"Unknown source_filter: {source_filter}")


def train(args: argparse.Namespace) -> dict[str, Any]:
    set_seed(args.seed)
    device = get_device()
    run_dir = Path(args.output_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    ds_dict = load_from_disk(str(Path(args.data_dir) / "hf_dataset"))
    train_rows = _filter_rows(list(ds_dict["train"]), args.source_filter)
    val_rows = list(ds_dict["validation"])
    test_rows = list(ds_dict["test"])

    if args.max_train_samples and len(train_rows) > args.max_train_samples:
        rng = np.random.default_rng(args.seed)
        idx = rng.choice(len(train_rows), size=args.max_train_samples, replace=False)
        train_rows = [train_rows[int(i)] for i in idx]

    print(
        f"Training {args.model_name} | device={device} | source_filter={args.source_filter} | "
        f"train={len(train_rows):,}, val={len(val_rows):,}, test={len(test_rows):,}"
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=1,
    )
    model.to(device)

    n_params = sum(p.numel() for p in model.parameters())
    assert n_params < 1_300_000_000, f"Model exceeds 1.3B limit: {n_params}"

    collate_fn = make_collate_fn(tokenizer, args.max_length)
    train_ds = TextScoreDataset(train_rows)
    train_sampler = LengthBucketBatchSampler(train_ds.lengths, args.batch_size, args.seed)
    train_loader = DataLoader(
        train_ds,
        batch_sampler=train_sampler,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        TextScoreDataset(val_rows),
        batch_size=args.eval_batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )
    test_loader = DataLoader(
        TextScoreDataset(test_rows),
        batch_size=args.eval_batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, int(total_steps * args.warmup_ratio))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    best_score = -1.0
    best_metrics: dict[str, float] = {}
    history: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        optimizer.zero_grad(set_to_none=True)
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        for step, batch in enumerate(pbar, start=1):
            targets = batch["scores"].to(device)
            inputs = {
                k: v.to(device)
                for k, v in batch.items()
                if k not in ("scores", "labels_bin")
            }
            with _amp_context(device):
                logits = model(**inputs).logits.squeeze(-1)
                loss = compute_loss(logits.float(), targets, args.pairwise_weight)
            (loss / args.grad_accum).backward()

            if step % args.grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if device.type == "mps" and step % 100 == 0:
                torch.mps.empty_cache()

            running_loss += float(loss.item())
            if step % 50 == 0 or step == len(train_loader):
                pbar.set_postfix(loss=f"{running_loss / step:.4f}")

        if device.type == "mps":
            torch.mps.empty_cache()

        val_metrics = evaluate_split(model, val_loader, device)
        combined = 0.5 * val_metrics["spearman"] + 0.5 * val_metrics["roc_auc"]
        epoch_record = {
            "epoch": epoch,
            "train_loss": round(running_loss / max(1, len(train_loader)), 4),
            **{f"val_{k}": v for k, v in val_metrics.items()},
        }
        history.append(epoch_record)
        print(f"Epoch {epoch} validation: {val_metrics}")

        if combined > best_score:
            best_score = combined
            best_metrics = val_metrics
            model.save_pretrained(run_dir)
            tokenizer.save_pretrained(run_dir)

    train_seconds = round(time.perf_counter() - t_start, 2)

    # Reload best checkpoint to measure held-out synthetic+DaLAJ test split.
    best_model = AutoModelForSequenceClassification.from_pretrained(run_dir).to(device)
    test_metrics = evaluate_split(best_model, test_loader, device)
    print(f"Held-out test split metrics: {test_metrics}")

    summary = {
        "model_name": args.model_name,
        "num_parameters": n_params,
        "seed": args.seed,
        "source_filter": args.source_filter,
        "pairwise_weight": args.pairwise_weight,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "max_length": args.max_length,
        "lr": args.lr,
        "train_samples": len(train_rows),
        "train_seconds": train_seconds,
        "best_val": best_metrics,
        "test": test_metrics,
        "history": history,
    }
    with (run_dir / "training_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    if args.push_to_hub:
        print(f"Pushing model and tokenizer to HF Hub: {args.push_to_hub}")
        best_model.push_to_hub(args.push_to_hub)
        tokenizer.push_to_hub(args.push_to_hub)

    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fine-tune Swedish grammaticality scorer.")
    p.add_argument("--model-name", type=str, default=DEFAULT_BASE_MODEL)
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p.add_argument("--output-dir", type=Path, default=OUTPUT_DIR / "kb-bert-swedish-grammaticality")
    p.add_argument("--source-filter", type=str, default="all", choices=["all", "dalaj_only", "synth_only"])
    p.add_argument("--pairwise-weight", type=float, default=0.35)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--eval-batch-size", type=int, default=32)
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.06)
    p.add_argument("--max-train-samples", type=int, default=None)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--push-to-hub", type=str, default=None, help="Optional HF model repo id.")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
