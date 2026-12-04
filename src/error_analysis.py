"""Inspect model predictions and worst errors across source buckets for the paper's Limitations section."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from datasets import load_from_disk
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from predict import score_texts
from src.config import DATA_DIR, OUTPUT_DIR


def run_error_analysis(model_path: str, data_dir: Path, split: str = "test", top_k: int = 8) -> None:
    ds = load_from_disk(str(data_dir / "hf_dataset"))[split]
    rows = list(ds)
    preds = score_texts([r["text"] for r in rows], model_path)

    by_source: dict[str, list[tuple[dict, float]]] = defaultdict(list)
    for row, pred in zip(rows, preds):
        by_source[row["source"]].append((row, pred))

    print("=== Breakdown by Data Source ===")
    for src, items in sorted(by_source.items()):
        y_true = [r["score"] for r, _ in items]
        y_pred = [p for _, p in items]
        y_bin = [1 if r["label"] == "good" else 0 for r, _ in items]
        sp = spearmanr(y_true, y_pred).statistic
        auc_str = f"{roc_auc_score(y_bin, y_pred):.4f}" if len(set(y_bin)) > 1 else "n/a"
        mae = sum(abs(t - p) for t, p in zip(y_true, y_pred)) / len(items)
        print(f"{src:22s} | n={len(items):4d} | spearman={sp:.4f} | roc_auc={auc_str} | mae={mae:.4f}")

    # Find largest discrepancies where label="poor" scored high or label="good" scored low.
    false_positives = sorted(
        [(r, p) for r, p in zip(rows, preds) if r["label"] == "poor"],
        key=lambda x: x[1],
        reverse=True,
    )[:top_k]
    false_negatives = sorted(
        [(r, p) for r, p in zip(rows, preds) if r["label"] == "good"],
        key=lambda x: x[1],
    )[:top_k]

    print("\n=== Top False Positives (poor text scored high) ===")
    for r, p in false_positives:
        print(f"pred={p:.3f} | target={r['score']:.3f} | src={r['source']} | err={r['error_types']}")
        print(f"  {r['text'][:220]}")

    print("\n=== Top False Negatives (good text scored low) ===")
    for r, p in false_negatives:
        print(f"pred={p:.3f} | target={r['score']:.3f} | src={r['source']}")
        print(f"  {r['text'][:220]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=str(OUTPUT_DIR / "kb-bert-swedish-grammaticality"))
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--split", type=str, default="test")
    args = parser.parse_args()
    run_error_analysis(args.model, args.data_dir, args.split)
