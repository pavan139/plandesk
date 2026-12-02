"""Explore PlanDesk's committed evaluation runs without an inference key."""

import json
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
REPO_URL = "https://github.com/pavan139/plandesk"
METHODS = {"full": "PlanDesk", "closed_book": "Closed book", "naive_rag": "Naive RAG",
           "edition_only": "Edition filter, no guards"}
DEFAULT_RUN = "full__gpt-5.4-mini"
BASELINE_RUN = "naive_rag__gpt-5.4-mini"
EXAMPLE_CATEGORIES = ("edition_trap", "comparison", "abstain_out_of_edition", "false_premise")
NIST = "https://nvlpubs.nist.gov/nistpubs/"
EDITIONS = {
    "63B-r3": ("NIST SP 800-63B (2017)", NIST + "SpecialPublications/NIST.SP.800-63b.pdf"),
    "63B-r4": ("NIST SP 800-63B-4 (2025)", NIST + "SpecialPublications/NIST.SP.800-63B-4.pdf"),
    "csf-1.1": ("NIST Cybersecurity Framework 1.1 (2018)", NIST + "CSWP/NIST.CSWP.04162018.pdf"),
    "csf-2.0": ("NIST CSF 2.0 (2024)", NIST + "CSWP/NIST.CSWP.29.pdf"),
    "ai-rmf-1.0": ("NIST AI RMF 1.0 (2023)", NIST + "ai/NIST.AI.100-1.pdf"),
    "ai-600-1": ("NIST AI 600-1 (2024)", NIST + "ai/NIST.AI.600-1.pdf"),
}


@st.cache_data(show_spinner=False)
def load_evidence() -> tuple[dict, dict, dict]:
    with (ROOT / "evals" / "questions.jsonl").open(encoding="utf-8") as source:
        questions = {item["id"]: item for item in map(json.loads, source)}
    with (ROOT / "data" / "chunks.jsonl").open(encoding="utf-8") as source:
        chunks = {item["chunk_id"]: item for item in map(json.loads, source)}

    runs = {}
    for path in sorted((ROOT / "evals" / "results").glob("*.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        cases = {}
        for score, result in zip(run["rows"], run["results"], strict=True):
            case_id = score["id"]
            if questions[case_id]["question"] != result["question"] or case_id in cases:
                raise ValueError(f"Mismatched question {case_id} in {path.name}")
            cases[case_id] = (score, result)
        if cases.keys() != questions.keys():
            raise ValueError(f"Incomplete evaluation in {path.name}")
        runs[path.stem] = {"summary": run["summary"], "cases": cases}
    return questions, chunks, runs


def source_link(chunk: dict) -> str:
    label, url = EDITIONS[chunk["edition_key"]]
    page = chunk["page"]
    return f"[{label}, PDF p. {page}]({url}#page={page})"


def render_response(run_name: str, score: dict, result: dict, chunks: dict) -> None:
    st.subheader(run_name)
    if score["should_abstain"]:
        outcome = "Correctly refused" if score["abstained"] else "Answered outside the corpus"
    elif score["abstained"]:
        outcome = "Refused an answerable question"
    elif score["supported"]:
        outcome = "Correct and supported" if score["correct"] else "Incorrect answer"
    else:
        outcome = "Correct without a supporting quote" if score["correct"] else "Incorrect answer"

    if score["correct"]:
        st.success(outcome)
    else:
        st.warning(outcome)
    st.text(result["answer"])

    for citation in result["citations"]:
        st.caption("Verified quote" if citation["verified"] else "Unverified quote")
        st.text(citation["quote"])
        chunk = chunks.get(citation["id"])
        if chunk:
            st.markdown(source_link(chunk))
        else:
            st.text(citation["source"])

    with st.expander("Retrieval and guard details"):
        eds = result.get("editions_searched")
        st.caption(f"Editions searched · {', '.join(eds) if eds else 'all'}")
        if result.get("repaired"):
            st.caption("Guard · repaired once")
        st.caption(f"Latency · {result['latency_s']:.2f} s")
        if result["guard"]:
            st.text(result["guard"])
        if not result["retrieved_ids"]:
            st.caption("No passages retrieved for this response.")
        for rank, chunk_id in enumerate(result["retrieved_ids"], start=1):
            if chunk_id in chunks:
                chunk = chunks[chunk_id]
                st.markdown(f"**{rank}.** {source_link(chunk)}")
                st.text(chunk["text"])
            else:
                st.text(f"{rank}. {chunk_id}")


def main() -> None:
    st.set_page_config(page_title="PlanDesk evaluation explorer", layout="wide")
    st.title("PlanDesk evaluation explorer")
    st.write("Compare recorded answers, refusals and NIST evidence across retrieval configurations.")
    st.caption("Replays saved runs over SP 800-63B Rev. 3/Rev. 4, CSF 1.1/2.0, AI RMF 1.0 and AI 600-1. No API key needed.")

    questions, chunks, runs = load_evidence()
    ordered_runs = [DEFAULT_RUN, BASELINE_RUN] + [key for key in runs if key not in {DEFAULT_RUN, BASELINE_RUN}]
    selected = runs[DEFAULT_RUN]["cases"].values()
    answerable = [score for score, _ in selected if not score["should_abstain"]]
    refusals = [score for score, _ in selected if score["should_abstain"]]
    for column, label, value in zip(
        st.columns(3),
        ("Answerable cases correct", "Answerable cases with quote support", "Out-of-scope cases refused"),
        (
            f"{sum(score['correct'] for score in answerable)}/{len(answerable)}",
            f"{sum(score['supported'] is True for score in answerable)}/{len(answerable)}",
            f"{sum(score['abstained'] for score in refusals)}/{len(refusals)}",
        ),
        strict=True,
    ):
        column.metric(label, value)
    st.caption(f"Published PlanDesk run · {runs[DEFAULT_RUN]['summary']['model']}")

    def run_label(key: str) -> str:
        summary = runs[key]["summary"]
        method = METHODS.get(summary["mode"], summary["mode"])
        return f"{method} · {summary['model']}"

    st.header("Compare a question")
    examples = [next(k for k, q in questions.items() if q["category"] == c)
                for c in EXAMPLE_CATEGORIES if any(q["category"] == c for q in questions.values())]
    case_ids = examples + [key for key in questions if key not in examples]
    case_id = st.selectbox("Evaluation question", case_ids, format_func=lambda key: questions[key]["question"])
    question = questions[case_id]
    st.caption("Expected outcome · Refuse" if question.get("abstain") else "Expected outcome · Answer from the corpus")

    left, right = st.columns(2)
    for index, column in enumerate((left, right)):
        with column:
            run_key = st.selectbox("Recorded run", ordered_runs, index=index, key=f"run_{index}", format_func=run_label)
            render_response(run_label(run_key), *runs[run_key]["cases"][case_id], chunks)

    st.header("Benchmark by run")
    comparison = []
    for key in ordered_runs:
        summary = runs[key]["summary"]
        comparison.append({
            "Recorded run": run_label(key),
            "Correct on answerable": f"{summary['answer_accuracy']['pct']:.1f}%",
            "Quote support": "—" if summary["mode"] == "closed_book" else f"{summary['supported_by_gold_citation']['pct']:.1f}%",
            "Wrong-edition citations": "—" if summary["mode"] == "closed_book" else str(summary["wrong_edition_citation"]["k"]),
            "Out-of-scope refused": f"{summary['abstention_recall']['pct']:.1f}%",
            "Median latency": f"{summary['latency_p50_s']:.2f} s",
        })
    st.dataframe(comparison, hide_index=True, width="stretch")
    st.markdown(f"[Published evaluation report]({REPO_URL}/blob/main/evals/REPORT.md) · [Recorded run files]({REPO_URL}/tree/main/evals/results)")


main()
