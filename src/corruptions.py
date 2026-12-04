"""Rule-based Swedish grammatical, morphological, syntactic, and orthographic corruptions."""

from __future__ import annotations

import math
import random
import re
from typing import Sequence

TOKEN_RE = re.compile(r"\w+|[^\w\s]|\s+", re.UNICODE)

# Equivalence groups where picking another form induces agreement/lexical errors.
CONFUSION_GROUPS: tuple[tuple[str, ...], ...] = (
    ("en", "ett"),
    ("den", "det", "de"),
    ("de", "dem"),
    ("min", "mitt", "mina"),
    ("din", "ditt", "dina"),
    ("sin", "sitt", "sina"),
    ("vår", "vårt", "våra"),
    ("någon", "något", "några"),
    ("ingen", "inget", "inga"),
    ("denna", "detta", "dessa"),
    ("vilken", "vilket", "vilka"),
    ("ny", "nytt", "nya"),
    ("stor", "stort", "stora"),
    ("liten", "litet", "små"),
    ("god", "gott", "goda"),
    ("hög", "högt", "höga"),
    ("låg", "lågt", "låga"),
    ("ung", "ungt", "unga"),
    ("gammal", "gammalt", "gamla"),
    ("svensk", "svenskt", "svenska"),
    ("viktig", "viktigt", "viktiga"),
    ("hel", "helt", "hela"),
    ("egen", "eget", "egna"),
    ("fri", "fritt", "fria"),
    ("lång", "långt", "långa"),
    ("snabb", "snabbt", "snabba"),
    ("klar", "klart", "klara"),
    ("i", "på"),
    ("till", "för"),
    ("från", "av"),
    ("var", "vart"),
    ("där", "dit"),
    ("mycket", "många"),
    ("sig", "den", "honom"),
)

CONFUSION_MAP: dict[str, tuple[str, ...]] = {}
for _group in CONFUSION_GROUPS:
    for _w in _group:
        CONFUSION_MAP[_w] = tuple(alt for alt in _group if alt != _w)

MODAL_TRIGGERS = frozenset(
    {"att", "kan", "ska", "skall", "måste", "vill", "bör", "får", "kunde", "skulle", "ville"}
)

FUNCTION_WORDS = frozenset(
    {
        "att",
        "och",
        "i",
        "på",
        "för",
        "med",
        "som",
        "det",
        "har",
        "hade",
        "inte",
        "till",
        "från",
        "av",
        "är",
        "var",
        "en",
        "ett",
        "den",
        "om",
    }
)

NOUN_SUFFIX_SWAPS: tuple[tuple[str, str], ...] = (
    ("ningen", "ning"),
    ("heten", "het"),
    ("arna", "ar"),
    ("erna", "er"),
    ("en", "et"),
    ("et", "en"),
    ("en", ""),
    ("et", ""),
)

# Relative severity weights per error family.
ERROR_WEIGHTS: dict[str, float] = {
    "agreement": 1.0,
    "verb_form": 1.1,
    "noun_inflection": 0.95,
    "word_order": 1.15,
    "delete_func": 1.1,
    "dup_word": 0.85,
    "preposition_lex": 0.9,
    "typo": 0.75,
}


def _preserve_case(original: str, replacement: str) -> str:
    if original.istitle():
        return replacement.capitalize()
    if original.isupper():
        return replacement.upper()
    return replacement


def _word_indices(tokens: Sequence[str]) -> list[int]:
    return [i for i, t in enumerate(tokens) if t.isalpha() and len(t) >= 1]


def _apply_confusion(tokens: list[str], rng: random.Random) -> tuple[bool, str]:
    cands = [i for i in _word_indices(tokens) if tokens[i].lower() in CONFUSION_MAP]
    if not cands:
        return False, ""
    idx = rng.choice(cands)
    orig = tokens[idx]
    low = orig.lower()
    rep = rng.choice(CONFUSION_MAP[low])
    tokens[idx] = _preserve_case(orig, rep)
    tag = "preposition_lex" if low in {"i", "på", "till", "för", "från", "av", "var", "vart", "där", "dit", "sig"} else "agreement"
    return True, tag


def _apply_verb_form(tokens: list[str], rng: random.Random) -> tuple[bool, str]:
    # Look for modal/infinitive trigger followed by an infinitive verb (ending in -a) or present verb (-er/-ar).
    cands: list[tuple[int, str]] = []
    word_pos = _word_indices(tokens)
    for pos_idx in range(len(word_pos) - 1):
        i, j = word_pos[pos_idx], word_pos[pos_idx + 1]
        if j - i > 2:  # must be adjacent across a single whitespace token
            continue
        w1, w2 = tokens[i].lower(), tokens[j]
        w2_low = w2.lower()
        if w1 in MODAL_TRIGGERS and len(w2_low) >= 4 and w2_low.endswith("a") and w2_low not in {"vara", "alla", "många", "olika", "gamla", "stora", "lilla"}:
            cands.append((j, w2 + "r"))
        elif len(w2_low) >= 5 and (w2_low.endswith("er") or w2_low.endswith("ar")) and w1 not in MODAL_TRIGGERS:
            cands.append((j, w2[:-1]))
    if not cands:
        return False, ""
    idx, rep = rng.choice(cands)
    tokens[idx] = _preserve_case(tokens[idx], rep)
    return True, "verb_form"


def _apply_noun_inflection(tokens: list[str], rng: random.Random) -> tuple[bool, str]:
    cands: list[tuple[int, str]] = []
    for i in _word_indices(tokens):
        w = tokens[i]
        low = w.lower()
        if w[0].isupper() or len(low) < 6 or low in FUNCTION_WORDS:
            continue
        for suf, rep_suf in NOUN_SUFFIX_SWAPS:
            if low.endswith(suf) and len(low) - len(suf) >= 3:
                cands.append((i, w[: len(w) - len(suf)] + rep_suf))
                break
    if not cands:
        return False, ""
    idx, rep = rng.choice(cands)
    tokens[idx] = rep
    return True, "noun_inflection"


def _apply_word_order(tokens: list[str], rng: random.Random) -> tuple[bool, str]:
    word_pos = _word_indices(tokens)
    adj_pairs = [
        (word_pos[k], word_pos[k + 1])
        for k in range(len(word_pos) - 1)
        if word_pos[k + 1] - word_pos[k] == 2 and tokens[word_pos[k] + 1].isspace()
    ]
    if not adj_pairs:
        return False, ""
    i, j = rng.choice(adj_pairs)
    w_i, w_j = tokens[i], tokens[j]
    # Keep sentence-initial capitalization natural when swapping first two words.
    if i == 0 and w_i[0].isupper() and w_j[0].islower():
        w_j, w_i = w_j.capitalize(), w_i.lower()
    tokens[i], tokens[j] = w_j, w_i
    return True, "word_order"


OBLIGATORY_DELETE_WORDS = frozenset(
    {"att", "som", "är", "var", "har", "hade", "inte", "en", "ett", "med", "från", "det", "till"}
)


def _apply_delete_func(tokens: list[str], rng: random.Random) -> tuple[bool, str]:
    cands: list[int] = []
    for i in _word_indices(tokens):
        low = tokens[i].lower()
        if i == 0 or low not in OBLIGATORY_DELETE_WORDS:
            continue
        # Avoid deleting 'att' before/after 'och' or 'det' before digits/dates where omission may stay valid.
        next_tok = tokens[i + 2] if i + 2 < len(tokens) else ""
        if low == "det" and next_tok[:1].isdigit():
            continue
        cands.append(i)
    if not cands:
        return False, ""
    idx = rng.choice(cands)
    # Remove the word and its preceding whitespace if present.
    if idx - 1 >= 0 and tokens[idx - 1].isspace():
        del tokens[idx - 1 : idx + 1]
    else:
        del tokens[idx]
    return True, "delete_func"


def _apply_dup_word(tokens: list[str], rng: random.Random) -> tuple[bool, str]:
    cands = [i for i in _word_indices(tokens) if tokens[i].lower() in FUNCTION_WORDS]
    if not cands:
        return False, ""
    idx = rng.choice(cands)
    w = tokens[idx].lower()
    tokens[idx : idx + 1] = [tokens[idx], " ", w]
    return True, "dup_word"


def _apply_typo(tokens: list[str], rng: random.Random) -> tuple[bool, str]:
    cands = [i for i in _word_indices(tokens) if len(tokens[i]) >= 4]
    if not cands:
        return False, ""
    idx = rng.choice(cands)
    w = tokens[idx]
    mode = rng.choice(["drop", "swap", "double"])
    if mode == "drop":
        pos = rng.randrange(1, len(w))
        mutated = w[:pos] + w[pos + 1 :]
    elif mode == "swap" and len(w) >= 4:
        pos = rng.randrange(1, len(w) - 1)
        mutated = w[:pos] + w[pos + 1] + w[pos] + w[pos + 2 :]
    else:
        pos = rng.randrange(1, len(w) - 1)
        mutated = w[:pos] + w[pos] + w[pos:]
    if mutated == w:
        return False, ""
    tokens[idx] = mutated
    return True, "typo"


OPERATORS = (
    (_apply_confusion, 0.25),
    (_apply_verb_form, 0.14),
    (_apply_noun_inflection, 0.13),
    (_apply_word_order, 0.16),
    (_apply_delete_func, 0.16),
    (_apply_dup_word, 0.05),
    (_apply_typo, 0.11),
)


def compute_synthetic_score(error_tags: Sequence[str], word_count: int) -> float:
    """Map injected error tags and text length to a smooth score in [0.06, 0.88]."""
    if not error_tags:
        return 0.97
    total_weight = sum(ERROR_WEIGHTS.get(tag, 1.0) for tag in error_tags)
    length_norm = max(8.0, float(word_count)) ** 0.38
    density = total_weight / length_norm
    raw = 0.95 * math.exp(-1.18 * density)
    return round(min(0.88, max(0.06, raw)), 4)


def corrupt_swedish_text(
    text: str,
    rng: random.Random,
    num_errors: int,
) -> tuple[str, list[str], float] | None:
    """Inject `num_errors` Swedish errors into `text` and return (corrupted, tags, score)."""
    tokens = TOKEN_RE.findall(text)
    orig_words = len(_word_indices(tokens))
    if orig_words < 5:
        return None

    applied_tags: list[str] = []
    funcs = [op for op, _ in OPERATORS]
    weights = [w for _, w in OPERATORS]

    attempts = 0
    while len(applied_tags) < num_errors and attempts < num_errors * 6:
        attempts += 1
        op = rng.choices(funcs, weights=weights, k=1)[0]
        ok, tag = op(tokens, rng)
        if ok:
            applied_tags.append(tag)

    corrupted = "".join(tokens).strip()
    corrupted = re.sub(r" {2,}", " ", corrupted)
    if not applied_tags or corrupted == text.strip():
        return None

    score = compute_synthetic_score(applied_tags, orig_words)
    return corrupted, applied_tags, score
