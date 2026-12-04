"""Local evaluation harness matching the interviewer's evaluate.py contract."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def evaluate(repo_dir: Path, input_path: Path, labels_path: Path, model: str | None) -> None:
    predict_script = repo_dir / "predict.py"
    if not predict_script.exists():
        raise FileNotFoundError(f"Missing {predict_script}")

    labels = load_jsonl(labels_path)
    label_by_id = {row["id"]: row for row in labels}

    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = Path(tmpdir) / "scores.jsonl"
        cmd = [
            sys.executable,
            str(predict_script),
            "--input",
            str(input_path),
            "--output",
            str(output_path),
        ]
        if model:
            cmd.extend(["--model", model])

        t0 = time.perf_counter()
        subprocess.run(cmd, check=True)
        elapsed = time.perf_counter() - t0

        preds = load_jsonl(output_path)

    assert len(preds) == len(labels), f"Expected {len(labels)} predictions, got {len(preds)}"

    y_true: list[float] = []
    y_bin: list[int] = []
    y_pred: list[float] = []

    for row in preds:
        assert "id" in row and "score" in row, f"Invalid output row: {row}"
        score = float(row["score"])
        assert 0.0 <= score <= 1.0, f"Score out of [0, 1] bounds: {score}"
        gt = label_by_id[row["id"]]
        y_true.append(float(gt["score"]))
        y_bin.append(1 if gt["label"] == "good" else 0)
        y_pred.append(score)

    spearman = float(spearmanr(y_true, y_pred).statistic)
    roc_auc = float(roc_auc_score(y_bin, y_pred))
    samples_per_min = (len(preds) / elapsed) * 60.0

    print("| Spearman | ROC-AUC | Time (s) | Samples/min |")
    print("| --- | --- | --- | --- |")
    print(f"| {spearman:.3f} | {roc_auc:.3f} | {elapsed:.1f} | {samples_per_min:.0f} |")


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate predict.py end-to-end.")
    p.add_argument("--repo", type=Path, default=Path("."))
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--model", type=str, default=None)
    args = p.parse_args()
    evaluate(args.repo, args.input, args.labels, args.model)


if __name__ == "__main__":
    main()
