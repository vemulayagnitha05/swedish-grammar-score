"""Build a reproducible Swedish grammaticality scoring dataset combining DaLAJ and graded synthetic corruptions."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any

from datasets import Dataset, DatasetDict, load_dataset
from tqdm import tqdm

from src.config import DATA_DIR, SEED, set_seed
from src.corruptions import corrupt_swedish_text

WS_RE = re.compile(r"\s+")
SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-ZÅÄÖ])")
BAD_WIKI_RE = re.compile(r"([|{}\[\]=<>]|http://|https://|^\*|^#|^•)")


def _clean_text(text: str) -> str:
    return WS_RE.sub(" ", text.replace("\xa0", " ").replace("\u200b", "")).strip()


def _is_clean_swedish_paragraph(text: str, min_words: int = 10, max_words: int = 180) -> bool:
    if not text or BAD_WIKI_RE.search(text):
        return False
    if text[-1] not in ".!?":
        return False
    if not text[0].isupper():
        return False
    words = text.split()
    if not (min_words <= len(words) <= max_words):
        return False
    alpha_chars = sum(c.isalpha() for c in text)
    if alpha_chars / max(1, len(text)) < 0.70:
        return False
    # Reject lines dominated by digits or citations.
    if text.count("(") > 2 or text.count(";") > 2:
        return False
    return True


def _dalaj_error_score(error_label: str) -> float:
    tags = [t.strip() for t in (error_label or "").split(",") if t.strip()]
    if not tags:
        return 0.45
    if tags == ["P"]:
        return 0.68
    if len(tags) >= 2:
        return 0.28
    tag = tags[0]
    return {"S": 0.40, "M": 0.44, "L": 0.48, "O": 0.50}.get(tag, 0.45)


def _build_dalaj_rows(
    split_name: str,
    target_split: str,
    dalaj_ds: Dataset,
    rng: random.Random,
    max_paragraphs: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    clean_pool: list[str] = []
    error_pool: list[tuple[str, float, str]] = []

    for idx, item in enumerate(dalaj_ds):
        sent = _clean_text(item["sentence"])
        if len(sent.split()) < 4:
            continue
        lbl = int(item["label"])
        meta = item.get("meta") or {}
        err_lbl = (meta.get("error_label") or "").strip()

        if lbl == 0:
            clean_pool.append(sent)
            rows.append(
                {
                    "id": f"dalaj_{target_split}_{idx}",
                    "pair_id": None,
                    "text": sent,
                    "score": 0.96,
                    "label": "good",
                    "error_types": "none",
                    "source": "dalaj_real",
                    "split": target_split,
                }
            )
        else:
            err_score = _dalaj_error_score(err_lbl)
            error_pool.append((sent, err_score, err_lbl or "unknown"))
            rows.append(
                {
                    "id": f"dalaj_{target_split}_{idx}",
                    "pair_id": None,
                    "text": sent,
                    "score": err_score,
                    "label": "poor",
                    "error_types": err_lbl or "learner_error",
                    "source": "dalaj_real",
                    "split": target_split,
                }
            )

    # Synthesize multi-sentence paragraphs from DaLAJ sentences within the same split.
    if clean_pool and error_pool and max_paragraphs > 0:
        for p_idx in range(max_paragraphs):
            n_sents = rng.choice([2, 3])
            n_err = rng.choices([1, 2], weights=[0.65, 0.35], k=1)[0]
            n_err = min(n_err, n_sents)
            n_clean = n_sents - n_err

            good_sents = [rng.choice(clean_pool) for _ in range(n_sents)]
            bad_choices = [rng.choice(error_pool) for _ in range(n_err)]
            mixed_sents = [rng.choice(clean_pool) for _ in range(n_clean)] + [b[0] for b in bad_choices]
            rng.shuffle(mixed_sents)

            err_ratio = sum(1.0 - b[1] for b in bad_choices) / n_sents
            mixed_score = round(max(0.15, min(0.75, 0.96 - 1.15 * err_ratio)), 4)
            pair_id = f"dalaj_para_{target_split}_{p_idx}"

            rows.append(
                {
                    "id": f"{pair_id}_good",
                    "pair_id": pair_id,
                    "text": " ".join(good_sents),
                    "score": 0.97,
                    "label": "good",
                    "error_types": "none",
                    "source": "dalaj_paragraph",
                    "split": target_split,
                }
            )
            rows.append(
                {
                    "id": f"{pair_id}_poor",
                    "pair_id": pair_id,
                    "text": " ".join(mixed_sents),
                    "score": mixed_score,
                    "label": "poor",
                    "error_types": "|".join(b[2] for b in bad_choices),
                    "source": "dalaj_paragraph",
                    "split": target_split,
                }
            )
    return rows


def _extract_wiki_paragraphs(max_clean_docs: int, seed: int) -> dict[str, list[str]]:
    """Load Swedish Wikipedia shard and bucket clean paragraphs into disjoint train/val/test by article."""
    wiki = load_dataset(
        "wikimedia/wikipedia",
        data_files="20231101.sv/train-00000-of-00005.parquet",
        split="train",
    )
    buckets: dict[str, list[str]] = {"train": [], "validation": [], "test": []}
    seen_texts: set[str] = set()

    pbar = tqdm(total=max_clean_docs, desc="Extracting sv.wikipedia paragraphs")
    total_collected = 0
    for doc in wiki:
        doc_id = str(doc.get("id", doc.get("title", "")))
        h = int(hashlib.md5(f"{seed}:{doc_id}".encode("utf-8")).hexdigest()[:8], 16) % 100
        split = "train" if h < 84 else ("validation" if h < 92 else "test")

        for raw_para in doc["text"].split("\n"):
            para = _clean_text(raw_para)
            if not _is_clean_swedish_paragraph(para):
                continue
            # Also extract a shorter 1-2 sentence slice occasionally to diversify lengths.
            sents = SENT_SPLIT_RE.split(para)
            candidate = para if (len(sents) <= 3 or total_collected % 2 == 0) else " ".join(sents[:2])
            if not _is_clean_swedish_paragraph(candidate, min_words=8, max_words=160):
                continue
            if candidate in seen_texts:
                continue
            seen_texts.add(candidate)
            buckets[split].append(candidate)
            total_collected += 1
            pbar.update(1)
            if total_collected >= max_clean_docs:
                pbar.close()
                return buckets
            break  # at most 1 paragraph per article for topical diversity
    pbar.close()
    return buckets


def _build_wiki_synth_rows(
    paragraphs_by_split: dict[str, list[str]],
    rng: random.Random,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for split, paras in paragraphs_by_split.items():
        for idx, para in enumerate(paras):
            pair_id = f"wiki_{split}_{idx}"
            clean_score = round(rng.uniform(0.95, 0.99), 4)
            rows.append(
                {
                    "id": f"{pair_id}_good",
                    "pair_id": pair_id,
                    "text": para,
                    "score": clean_score,
                    "label": "good",
                    "error_types": "none",
                    "source": "wiki_clean",
                    "split": split,
                }
            )
            # Generate 1 or 2 corrupted levels (1-4 errors) per paragraph in train, 1 in val/test.
            num_variants = 2 if (split == "train" and idx % 2 == 0) else 1
            used_corrupted: set[str] = set()
            for v in range(num_variants):
                n_err = rng.choices([1, 2, 3, 4], weights=[0.30, 0.35, 0.25, 0.10], k=1)[0]
                res = corrupt_swedish_text(para, rng=rng, num_errors=n_err)
                if res is None:
                    continue
                corrupted, tags, score = res
                if corrupted in used_corrupted:
                    continue
                used_corrupted.add(corrupted)
                rows.append(
                    {
                        "id": f"{pair_id}_poor_{v}",
                        "pair_id": pair_id,
                        "text": corrupted,
                        "score": score,
                        "label": "poor",
                        "error_types": ",".join(tags),
                        "source": "wiki_synth",
                        "split": split,
                    }
                )
    return rows


def build_and_save(
    wiki_paragraphs: int = 12000,
    dalaj_train_paragraphs: int = 3500,
    dalaj_eval_paragraphs: int = 400,
    seed: int = SEED,
    output_dir: Path = DATA_DIR,
    push_to_hub: str | None = None,
) -> DatasetDict:
    set_seed(seed)
    rng = random.Random(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading sprakbanken-se/superlim-2 (dalaj-ged-superlim)...")
    dalaj = load_dataset("sprakbanken-se/superlim-2", "dalaj-ged-superlim")

    all_rows: list[dict[str, Any]] = []
    all_rows.extend(_build_dalaj_rows("train", "train", dalaj["train"], rng, dalaj_train_paragraphs))
    all_rows.extend(_build_dalaj_rows("dev", "validation", dalaj["dev"], rng, dalaj_eval_paragraphs))
    all_rows.extend(_build_dalaj_rows("test", "test", dalaj["test"], rng, dalaj_eval_paragraphs))

    wiki_buckets = _extract_wiki_paragraphs(wiki_paragraphs, seed=seed)
    all_rows.extend(_build_wiki_synth_rows(wiki_buckets, rng))

    by_split: dict[str, list[dict[str, Any]]] = {"train": [], "validation": [], "test": []}
    for r in all_rows:
        by_split[r["split"]].append(r)

    for sp, sp_rows in by_split.items():
        rng.shuffle(sp_rows)
        out_path = output_dir / f"{sp}.jsonl"
        with out_path.open("w", encoding="utf-8") as f:
            for row in sp_rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"Wrote {len(sp_rows):,} rows to {out_path}")

    ds_dict = DatasetDict(
        {
            sp: Dataset.from_list(
                [{k: v for k, v in r.items() if k != "split"} for r in sp_rows]
            )
            for sp, sp_rows in by_split.items()
        }
    )
    ds_dict.save_to_disk(str(output_dir / "hf_dataset"))

    if push_to_hub:
        print(f"Pushing dataset to Hugging Face Hub: {push_to_hub}")
        ds_dict.push_to_hub(push_to_hub)

    return ds_dict


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build Swedish grammaticality dataset.")
    p.add_argument("--wiki-paragraphs", type=int, default=12000)
    p.add_argument("--dalaj-train-paragraphs", type=int, default=3500)
    p.add_argument("--dalaj-eval-paragraphs", type=int, default=400)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--output-dir", type=Path, default=DATA_DIR)
    p.add_argument("--push-to-hub", type=str, default=None, help="Optional HF dataset repo id.")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    build_and_save(
        wiki_paragraphs=args.wiki_paragraphs,
        dalaj_train_paragraphs=args.dalaj_train_paragraphs,
        dalaj_eval_paragraphs=args.dalaj_eval_paragraphs,
        seed=args.seed,
        output_dir=args.output_dir,
        push_to_hub=args.push_to_hub,
    )
