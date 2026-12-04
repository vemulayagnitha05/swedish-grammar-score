"""Frozen mean-pooled encoder + SVR baseline matching the starter code approach."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_from_disk
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, roc_auc_score
from sklearn.svm import SVR
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from src.config import DATA_DIR, DEFAULT_BASE_MODEL, OUTPUT_DIR, SEED, get_device, set_seed


@torch.inference_mode()
def embed_texts(
    texts: list[str],
    model_name: str,
    batch_size: int = 32,
    max_length: int = 256,
) -> np.ndarray:
    device = get_device()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()

    vecs: list[np.ndarray] = []
    for i in tqdm(range(0, len(texts), batch_size), desc=f"Embedding ({model_name})"):
        batch = texts[i : i + batch_size]
        enc = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        out = model(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1).float()
        pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        vecs.append(pooled.float().cpu().numpy())
    return np.vstack(vecs)


def run_baseline(
    model_name: str,
    data_dir: Path,
    output_path: Path,
    max_train: int = 6000,
    seed: int = SEED,
) -> None:
    set_seed(seed)
    ds = load_from_disk(str(data_dir / "hf_dataset"))
    train_rows = list(ds["train"])
    test_rows = list(ds["test"])

    rng = np.random.default_rng(seed)
    if len(train_rows) > max_train:
        idx = rng.choice(len(train_rows), size=max_train, replace=False)
        train_rows = [train_rows[int(i)] for i in idx]

    t0 = time.perf_counter()
    x_train = embed_texts([r["text"] for r in train_rows], model_name)
    y_train = np.array([float(r["score"]) for r in train_rows])

    svr = SVR(C=1.0, epsilon=0.05)
    svr.fit(x_train, y_train)

    t_inf0 = time.perf_counter()
    x_test = embed_texts([r["text"] for r in test_rows], model_name)
    y_pred = np.clip(svr.predict(x_test), 0.0, 1.0)
    inf_seconds = time.perf_counter() - t_inf0

    y_true = np.array([float(r["score"]) for r in test_rows])
    y_bin = np.array([1 if r["label"] == "good" else 0 for r in test_rows])

    metrics = {
        "model_name": f"frozen_{model_name}+SVR",
        "train_samples": len(train_rows),
        "test_spearman": round(float(spearmanr(y_true, y_pred).statistic), 4),
        "test_roc_auc": round(float(roc_auc_score(y_bin, y_pred)), 4),
        "test_mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "test_seconds": round(inf_seconds, 2),
        "total_seconds": round(time.perf_counter() - t0, 2),
    }
    print("Baseline results:", metrics)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model-name", type=str, default=DEFAULT_BASE_MODEL)
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p.add_argument("--output", type=Path, default=OUTPUT_DIR / "baseline_summary.json")
    p.add_argument("--max-train", type=int, default=6000)
    args = p.parse_args()
    run_baseline(args.model_name, args.data_dir, args.output, args.max_train)
