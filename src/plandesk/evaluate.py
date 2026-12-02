"""Score answers against the question set.

Metrics (all deterministic, no LLM judge):
- correct: every expected value appears in the answer and no forbidden value
  does. Forbidden values catch edition mix-ups, for example a Rev. 3 answer
  that quotes the Rev. 4 password length. Numbers are compared without "$"
  and commas, so "15" matches "15 characters" but not "150".
- supported: every expected value appears in a chunk the answer cites with a
  *verified* quote, and that chunk comes from a gold edition.
- wrong_edition: the answer cites, with a verified quote, an edition of the
  same document family that the question did not ask about.
- abstention recall and precision on questions the index cannot answer.
- Wilson 95% intervals for every rate, so small categories are not oversold.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import statistics
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .corpus import ROOT, load_chunks
from .editions import BY_KEY

QUESTIONS = ROOT / "evals" / "questions.jsonl"
RESULTS = ROOT / "evals" / "results"


def load_questions(path: Path = QUESTIONS) -> list[dict]:
    with path.open() as fh:
        return [json.loads(line) for line in fh if line.strip()]


def split_of(qid: str) -> str:
    """Stable 30/70 dev/test split. Tune on dev; report test."""
    return "dev" if int(hashlib.sha1(qid.encode()).hexdigest(), 16) % 10 < 3 else "test"


def _flat(text: str) -> str:
    return re.sub(r"(?<=\d),(?=\d{3})", "", text.replace("$", "")).lower()


def contains(text: str, expected: str) -> bool:
    if expected.startswith("re:"):
        return re.search(expected[3:], text, re.I) is not None
    target = _flat(expected)
    if re.fullmatch(r"[\d.%]+", target):
        return re.search(rf"(?<![\d.]){re.escape(target)}(?![\d])", _flat(text)) is not None
    return target in _flat(text)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(100 * max(0.0, c - h), 1), round(100 * min(1.0, c + h), 1)


def score(item: dict, result: dict, chunk_edition: dict[str, str], chunk_text: dict[str, str]) -> dict:
    should_abstain = bool(item.get("abstain"))
    abstained = bool(result["abstained"])
    row = {"id": item["id"], "category": item["category"], "split": item.get("split") or split_of(item["id"]),
           "should_abstain": should_abstain, "abstained": abstained,
           "guard": result.get("guard", ""), "repaired": bool(result.get("repaired"))}
    gold = set(item.get("gold_editions") or [])
    verified = [c for c in result.get("citations", []) if c.get("verified")]
    families = {BY_KEY[k].family for k in gold if k in BY_KEY}
    row["wrong_edition"] = any(
        chunk_edition.get(c["id"]) not in gold
        and BY_KEY.get(chunk_edition.get(c["id"], ""), None) is not None
        and BY_KEY[chunk_edition[c["id"]]].family in families
        for c in verified
    ) if not abstained else False
    if should_abstain:
        row["correct"] = abstained
        row["supported"] = None
        row["forbidden_hit"] = False
        return row
    answer = result["answer"]
    forbidden_hit = any(contains(answer, f) for f in item.get("forbidden") or [])
    row["forbidden_hit"] = forbidden_hit
    row["correct"] = (not abstained) and not forbidden_hit and all(
        contains(answer, e) for e in item["expected"]
    )
    gold_cited = [c for c in verified if chunk_edition.get(c["id"]) in gold]
    row["supported"] = (not abstained) and all(
        any(contains(chunk_text.get(c["id"], ""), e) for c in gold_cited) for e in item["expected"]
    )
    return row


def _rate(rows: list[dict], key: str) -> dict:
    vals = [bool(r[key]) for r in rows]
    k, n = sum(vals), len(vals)
    return {"pct": round(100 * k / n, 1) if n else None, "k": k, "n": n, "ci95": wilson(k, n)}


def summarize(rows: list[dict], results: list[dict]) -> dict:
    answerable = [r for r in rows if not r["should_abstain"]]
    unanswerable = [r for r in rows if r["should_abstain"]]
    abst = [r for r in rows if r["abstained"]]
    lat = [r["latency_s"] for r in results if r.get("latency_s", 0) > 0]
    toks = [r["input_tokens"] + r["output_tokens"] for r in results if r.get("input_tokens")]

    by_cat: dict[str, list[dict]] = {}
    for r in rows:
        by_cat.setdefault(r["category"], []).append(r)

    def block(rs: list[dict]) -> dict:
        ans = [r for r in rs if not r["should_abstain"]]
        una = [r for r in rs if r["should_abstain"]]
        return {
            "n": len(rs),
            "overall": _rate(rs, "correct"),
            "answer_accuracy": _rate(ans, "correct"),
            "abstention_recall": _rate(una, "abstained"),
        }

    return {
        "n": len(rows),
        "answer_accuracy": _rate(answerable, "correct"),
        "supported_by_gold_citation": _rate(answerable, "supported"),
        "false_abstention": _rate(answerable, "abstained"),
        "forbidden_value_in_answer": _rate(answerable, "forbidden_hit"),
        "wrong_edition_citation": _rate([r for r in rows if not r["abstained"]], "wrong_edition"),
        "abstention_recall": _rate(unanswerable, "abstained"),
        "abstention_precision": _rate(abst, "should_abstain"),
        "overall": _rate(rows, "correct"),
        "repaired": _rate(rows, "repaired"),
        "by_split": {s: block([r for r in rows if r["split"] == s]) for s in ("dev", "test")},
        "by_category": {k: _rate(v, "correct") for k, v in sorted(by_cat.items())},
        "latency_p50_s": round(statistics.median(lat), 2) if lat else None,
        "latency_p95_s": round(sorted(lat)[max(0, math.ceil(0.95 * len(lat)) - 1)], 2) if lat else None,
        "tokens_per_query_mean": round(statistics.mean(toks)) if toks else None,
        "tokens_total": sum(toks),
    }


def _chunk_maps() -> tuple[dict[str, str], dict[str, str]]:
    chunks = load_chunks()
    return {c.chunk_id: c.edition_key for c in chunks}, {c.chunk_id: c.text for c in chunks}


def run(model: str, mode: str, use_embeddings: bool = True, out_dir: Path = RESULTS,
        workers: int = 8, only_split: str | None = None) -> dict:
    from openai import OpenAI

    from .answer import answer
    from .retrieve import Retriever

    client = OpenAI()
    chunks = load_chunks()
    retriever = None
    if mode != "closed_book":
        retriever = Retriever(chunks, use_embeddings=use_embeddings, client=client)
    chunk_edition, chunk_text = _chunk_maps()

    questions = [q for q in load_questions() if not only_split or (q.get("split") or split_of(q["id"])) == only_split]

    def one(item: dict) -> dict:
        for attempt in range(3):
            try:
                return answer(item["question"], retriever, client, model=model, mode=mode).to_dict()
            except Exception as exc:  # transient API errors: retry, then record
                err = exc
        return {"question": item["question"], "answer": f"ERROR: {err}", "abstained": True,
                "citations": [], "guard": "error", "input_tokens": 0, "output_tokens": 0,
                "latency_s": 0.0}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(one, questions))
    rows = [score(q, r, chunk_edition, chunk_text) for q, r in zip(questions, results)]

    summary = {"model": model, "mode": mode, **summarize(rows, results)}
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"{mode}__{model}" + (f"__{only_split}" if only_split else "")
    (out_dir / f"{name}.json").write_text(
        json.dumps({"summary": summary, "rows": rows, "results": results}, indent=2)
    )
    return summary


def rescore(path: Path) -> dict:
    """Re-score saved results without calling any API (used in CI)."""
    data = json.loads(path.read_text())
    chunk_edition, chunk_text = _chunk_maps()
    items = {q["id"]: q for q in load_questions()}
    rows = [score(items[r["id"]], res, chunk_edition, chunk_text)
            for r, res in zip(data["rows"], data["results"])]
    return {"model": data["summary"]["model"], "mode": data["summary"]["mode"],
            **summarize(rows, data["results"])}
