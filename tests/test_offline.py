"""Offline tests: no API key, no network. They run in CI."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from plandesk.answer import answer, check, numbers_in, snap_quote, unsupported_numbers, verify_citations
from plandesk.corpus import Chunk, clean_page, load_chunks, running_lines, split_text
from plandesk.editions import BY_KEY, scope_for
from plandesk.evaluate import RESULTS, contains, load_questions, rescore, score, split_of, wilson
from plandesk.retrieve import BM25, Retriever

CATEGORIES = {
    "value", "edition_trap", "default_edition", "comparison", "normative", "rule", "list",
    "cross_document", "false_premise", "abstain_out_of_corpus", "abstain_out_of_edition",
}


@pytest.fixture(scope="module")
def chunks():
    return load_chunks()


@pytest.fixture(scope="module")
def retriever(chunks):
    return Retriever(chunks, use_embeddings=False)


# --- scoring helpers --------------------------------------------------------------


def test_contains_matches_whole_numbers_only():
    assert contains("a minimum of 15 characters", "15 characters")
    assert contains("minimum length: 15", "15")
    assert not contains("150 characters", "15")
    assert contains("Verifiers SHALL NOT impose", "re:shall not|must not")


def test_wilson_interval_is_honest_about_small_n():
    lo, hi = wilson(10, 10)
    assert lo < 75 and hi == 100.0
    assert wilson(0, 0) is None


def test_split_is_stable_and_roughly_30_percent_dev():
    ids = [f"q{i}" for i in range(1000)]
    dev = sum(split_of(i) == "dev" for i in ids)
    assert 250 < dev < 350
    assert split_of("63b-001") == split_of("63b-001")


# --- corpus -------------------------------------------------------------------------


def test_clean_page_drops_running_heads_and_fixes_ligatures():
    pages = [f"NIST SP 800-63B-4\nJuly 2025\nBody text {i} about authenticators.\n{i}" for i in range(10)]
    drop = running_lines(pages)
    out = clean_page("NIST SP 800-63B-4\nJuly 2025\nThe veriﬁer SHALL ﬂag an authenti-\ncator.\n7", drop)
    assert out == "The verifier SHALL flag an authenticator."


def test_clean_page_keeps_identifiers_split_across_lines():
    assert "800-\n63B" not in clean_page("see SP 800-\n63B for details")
    assert "800- 63B" in clean_page("see SP 800-\n63B for details")


def test_split_text_respects_size():
    text = " ".join(f"Sentence number {i} is here." for i in range(200))
    parts = split_text(text, size=300, overlap=50)
    assert len(parts) > 5 and all(len(p) <= 400 for p in parts)


def test_corpus_covers_every_edition_and_the_known_traps(chunks):
    keys = {c.edition_key for c in chunks}
    assert keys == set(BY_KEY)
    text = {k: " ".join(c.text for c in chunks if c.edition_key == k) for k in keys}
    assert "at least 8 characters in length if chosen by the subscriber" in text["63B-r3"]
    assert "minimum of 15 characters in length" in text["63B-r4"]
    assert "SHOULD NOT impose other composition rules" in text["63B-r3"]
    assert "SHALL NOT impose other composition rules" in text["63B-r4"]
    assert "GOVERN" in text["csf-2.0"] and "five Functions" in text["csf-1.1"]
    assert "This publication is available free of charge" not in " ".join(text.values())


# --- edition scope ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "question,keys_for_family,comparison,defaulted,missing",
    [
        ("Minimum password length in SP 800-63B Rev. 3?", {"63B-r3"}, False, [], []),
        ("What is the minimum length for single-factor passwords?", {"63B-r4"}, False, ["SP 800-63B"], []),
        ("What is the current minimum password length?", {"63B-r4"}, False, [], []),
        ("What did the previous revision say about SMS?", {"63B-r3"}, False, [], []),
        ("How did composition rules change between Rev 3 and Rev 4?", {"63B-r3", "63B-r4"}, True, [], []),
        ("Which Function was added in CSF 2.0?", {"csf-1.1", "csf-2.0"}, True, [], []),
        ("How many Functions does CSF 1.1 have?", {"csf-1.1"}, False, [], []),
        ("What does Section 3.1.1 of the CSF say about Tiers?", {"csf-2.0"}, False, ["CSF"], []),
        ("What does SP 800-63B Rev. 5 say about passkeys?", {"63B-r4"}, False, ["SP 800-63B"], ["SP 800-63B Rev. 5"]),
        ("What does AI RMF 2.0 say about agents?", {"ai-rmf-1.0"}, False, [], ["AI RMF 2.0"]),
    ],
)
def test_scope_for(question, keys_for_family, comparison, defaulted, missing):
    s = scope_for(question)
    fam = s.families[0]
    assert {k for k in s.keys if BY_KEY[k].family == fam} == keys_for_family
    assert s.comparison is comparison
    assert s.defaulted == defaulted
    assert s.out_of_coverage == missing


def test_version_of_one_family_is_not_read_as_another():
    s = scope_for("How does CSF 2.0 relate to the AI RMF?")
    assert s.out_of_coverage == []
    assert "csf-2.0" in s.keys and "csf-1.1" not in s.keys


def test_subcategory_numbers_are_not_versions():
    assert scope_for("Under the AI RMF's MEASURE 1.1 subcategory, which risks come first?").out_of_coverage == []
    assert scope_for("Which AI RMF function holds GV-1.2-001?").out_of_coverage == []
    assert scope_for("In CSF 2.0, what does PR.AA-05 cover?").keys[0] == "csf-2.0"


def test_identifiers_are_kept_whole_for_keyword_search(retriever):
    assert "ms-2.3-004" in __import__("plandesk.retrieve", fromlist=["tokenize"]).tokenize("action MS-2.3-004")
    r = retriever.search("In AI 600-1, which subcategory holds suggested action MS-2.3-004?")
    assert any("MS-2.3-004" in c.text for c in r.chunks)


def test_no_family_means_no_filter():
    assert scope_for("What is the capital of France?").keys is None


# --- retrieval -------------------------------------------------------------------------


def test_bm25_prefers_matching_document():
    bm = BM25(["password length rules", "csf govern function", "generative ai risks"])
    assert bm.scores("govern function csf").argmax() == 1


def test_named_edition_filters_its_family(retriever):
    r = retriever.search("What is the minimum length of a memorized secret chosen by the subscriber in Rev. 3?")
    fam = [c for c in r.chunks if c.family == "SP 800-63B"]
    assert fam and all(c.edition_key == "63B-r3" for c in fam)
    assert any("at least 8 characters" in c.text for c in r.chunks)


def test_default_edition_is_the_newest(retriever):
    r = retriever.search("What minimum length is required for single-factor passwords under SP 800-63B?")
    assert all(c.edition_key == "63B-r4" for c in r.chunks if c.family == "SP 800-63B")


def test_comparison_retrieves_both_editions(retriever):
    r = retriever.search("How did password composition rules change between Rev. 3 and Rev. 4?")
    assert {c.edition_key for c in r.chunks} >= {"63B-r3", "63B-r4"}


# --- guards ----------------------------------------------------------------------------


def test_verify_citations_rejects_paraphrase_and_reassigns_wrong_ids():
    chunk = Chunk("x", "63B-r4", 20, "Verifiers and CSPs SHALL require passwords ... to be a minimum of 15 characters in length.")
    cites = verify_citations(
        [
            {"id": "x", "quote": "to be a minimum of 15 characters in length"},
            {"id": "x", "quote": "passwords must be fifteen characters long"},
            {"id": "missing", "quote": "to be a minimum of 15 characters in length"},
            {"id": "[x]", "quote": "“to be a minimum of 15 characters in length.”"},
        ],
        {"x": chunk},
    )
    assert [c.verified for c in cites] == [True, False, True, True]
    assert cites[2].id == "x" and cites[2].reassigned_from == "missing"


SOURCE = ("Verifiers SHOULD NOT impose other composition rules (e.g., requiring mixtures of "
          "different character types or prohibiting consecutively repeated characters) for memorized secrets.")


def test_near_verbatim_quote_snaps_to_exact_source_text():
    near = "Verifiers SHOULD NOT impose other composition rules (e.g. requiring mixtures of different character types) for memorized secrets"
    snapped = snap_quote(near, SOURCE)
    assert snapped and snapped in SOURCE and snapped.startswith("Verifiers SHOULD NOT")


def test_snap_never_changes_a_normative_word_or_a_number():
    assert snap_quote(SOURCE.replace("SHOULD NOT", "SHALL NOT"), SOURCE) is None
    src = "Memorized secrets SHALL be at least 8 characters in length if chosen by the subscriber."
    assert snap_quote(src.replace("8", "15"), src) is None
    assert snap_quote("SHALL be at least", src) is None  # too short to snap


def test_snapped_citation_shows_source_text_not_model_text():
    chunk = Chunk("r3", "63B-r3", 25, SOURCE)
    near = "Verifiers SHOULD NOT impose other composition rules (e.g. requiring mixtures of different character types) for memorized secrets"
    c = verify_citations([{"id": "r3", "quote": near}], {"r3": chunk})[0]
    assert c.verified and c.snapped and c.quote in chunk.text


def test_stitched_quote_verifies_part_by_part_and_shows_the_gap():
    c = Chunk("s", "63B-r4", 41, "The verifier SHALL limit consecutive failed attempts to no more than 100. "
              "If more than one authenticator is involved with an excessive number of attempts, for example "
              "several factors being tried in turn by an attacker over a long period, each is limited separately. "
              "The limit of 100 attempts is an upper bound.")
    q = "The verifier SHALL limit consecutive failed attempts to no more than 100. The limit of 100 attempts is an upper bound."
    cit = verify_citations([{"id": "s", "quote": q}], {"s": c})[0]
    assert cit.verified and "\u2026" in cit.quote
    bad = "The verifier SHALL limit consecutive failed attempts to no more than 100. The limit is a lower bound for all."
    assert not verify_citations([{"id": "s", "quote": bad}], {"s": c})[0].verified


def test_quote_may_run_on_across_a_page_break():
    a = Chunk("a", "63B-r4", 43, "Biometric Accuracy The biometric system SHALL operate with an FMR of one in 10000 or bet")
    q = "The biometric system SHALL operate with an FMR of one in 10000 or better for all demographic groups"
    assert not verify_citations([{"id": "a", "quote": q}], {"a": a})[0].verified
    assert verify_citations([{"id": "a", "quote": q}], {"a": a}, {"a": "ter for all demographic groups. The"})[0].verified


def test_dash_variants_and_edition_keys_are_not_quantities():
    assert numbers_in("NIST SP 800\u201163B\u20114 and CSWP 29, step 5 (63B-r3; csf-2.0)") == set()


def test_spaced_thousands_match_plain_numbers():
    assert unsupported_numbers("an FMR of 1 in 10,000", ["SHALL operate with an FMR of 1 in 10 000 or better"]) == []


def test_numbers_in_ignores_identifiers_sections_pages_and_list_markers():
    text = ("Under SP 800-63B-4 Rev. 4 (Sec. 3.1.1.2, PDF p. 20), passwords need 15 characters; "
            "CSF 2.0 lists six Functions: 1. GOVERN 2. IDENTIFY. See PR.AA-01, GOVERN 1.2 and AAL2.")
    assert numbers_in(text) == {"15", "6"}


def test_unsupported_number_is_caught():
    evidence = ["Memorized secrets SHALL be at least 8 characters in length if chosen by the subscriber."]
    assert unsupported_numbers("They must be at least 8 characters.", evidence) == []
    assert unsupported_numbers("They must be at least eight characters.", evidence) == []
    assert unsupported_numbers("They must be at least 15 characters.", evidence) == ["15"]


def test_footnote_markers_do_not_break_quotes_or_numbers():
    chunk = Chunk("f", "csf-1.1", 8, "Executive Order 13636, issued in February 20133, and misled or deceived.6 Next.")
    cites = verify_citations([{"id": "f", "quote": "Executive Order 13636, issued in February 2013, and misled or deceived."}], {"f": chunk})
    assert cites[0].verified
    assert unsupported_numbers("EO 13636 (February 2013).", [chunk.text]) == []
    assert unsupported_numbers("EO 1363 (February 2013).", [chunk.text]) == ["1363"]


def test_prose_number_words_are_not_claims_but_unit_words_are():
    evidence = ["Memorized secrets SHALL be at least 8 characters in length if chosen by the subscriber."]
    prose = "These two cases differ; one excerpt covers one-time codes. The minimum is 8 characters."
    assert unsupported_numbers(prose, evidence) == []
    assert unsupported_numbers("The minimum is fifteen characters.", evidence) == ["15"]


def test_numbers_from_the_question_are_allowed():
    chunk = Chunk("t", "csf-1.1", 16, "Tier definitions: Risk Management Process; Integrated Risk Management Program; External Participation.")
    data = {"answer": "The 3 components are Risk Management Process, Integrated Risk Management Program and External Participation.",
            "abstain": False, "citations": [{"id": "t", "quote": "Risk Management Process; Integrated Risk Management Program"}]}
    assert check(data, {"t": chunk}, "Which 3 components define each Tier?")[1] == []
    assert check(data, {"t": chunk}, "Which components define each Tier?")[1] != []


def test_check_blocks_wrong_number_even_with_a_verified_quote():
    chunk = Chunk("r3", "63B-r3", 13, "Memorized secrets SHALL be at least 8 characters in length if chosen by the subscriber.")
    data = {"answer": "Rev. 3 requires 15 characters.", "abstain": False,
            "citations": [{"id": "r3", "quote": "Memorized secrets SHALL be at least 8 characters in length"}]}
    cites, hard, _ = check(data, {"r3": chunk})
    assert cites[0].verified and hard and "15" in hard[0]


class FakeClient:
    """Scripted stand-in for the OpenAI client: returns queued JSON replies."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, model, messages, response_format):
        self.calls.append(messages)
        content = json.dumps(self.replies.pop(0))
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20),
        )


R3_Q = "Under SP 800-63B Rev. 3, how long must a subscriber-chosen memorized secret be?"
R3_QUOTE = "Memorized secrets SHALL be at least 8 characters in length if chosen by the subscriber"


def _r3_chunk_id(retriever):
    r = retriever.search(R3_Q)
    return next(c.chunk_id for c in r.chunks if "at least 8 characters" in c.text)


def test_answer_passes_when_quote_and_numbers_verify(retriever):
    cid = _r3_chunk_id(retriever)
    client = FakeClient([{"answer": "At least 8 characters (Rev. 3).", "abstain": False,
                          "citations": [{"id": cid, "quote": R3_QUOTE}]}])
    res = answer(R3_Q, retriever, client)
    assert not res.abstained and res.guard == "" and len(client.calls) == 1
    assert all(c.verified for c in res.citations)


def test_answer_repairs_once_then_passes(retriever):
    cid = _r3_chunk_id(retriever)
    client = FakeClient([
        {"answer": "At least 15 characters.", "abstain": False, "citations": [{"id": cid, "quote": R3_QUOTE}]},
        {"answer": "At least 8 characters.", "abstain": False, "citations": [{"id": cid, "quote": R3_QUOTE}]},
    ])
    res = answer(R3_Q, retriever, client)
    assert not res.abstained and res.repaired and res.guard == "repaired"
    assert "15" in client.calls[1][-1]["content"]


def test_answer_abstains_when_repair_fails(retriever):
    client = FakeClient([
        {"answer": "At least 15 characters.", "abstain": False, "citations": [{"id": "nope", "quote": "made up"}]},
        {"answer": "At least 15 characters.", "abstain": False, "citations": [{"id": "nope", "quote": "made up"}]},
    ])
    res = answer(R3_Q, retriever, client)
    assert res.abstained and res.guard == "no_verified_citation"
    assert "15" not in res.answer


def test_unindexed_edition_is_refused_without_calling_the_model(retriever):
    client = FakeClient([])
    res = answer("What does SP 800-63B Rev. 5 require for passkeys?", retriever, client)
    assert res.abstained and res.guard == "edition_out_of_coverage" and client.calls == []


# --- the question set --------------------------------------------------------------------


def test_question_set_is_well_formed():
    qs = load_questions()
    assert len({q["id"] for q in qs}) == len(qs)
    for q in qs:
        assert q["category"] in CATEGORIES, q["id"]
        assert set(q["gold_editions"]) <= set(BY_KEY), q["id"]
        if q.get("abstain"):
            assert not q["expected"] and q["category"].startswith("abstain"), q["id"]
        else:
            assert q["expected"] and not q["category"].startswith("abstain"), q["id"]


def test_every_gold_value_is_stated_in_a_gold_edition(chunks):
    """The answer key itself is grounded: no expected value comes from memory."""
    by_ed: dict[str, list[str]] = {}
    for c in chunks:
        by_ed.setdefault(c.edition_key, []).append(c.text)
    for q in load_questions():
        if q.get("abstain"):
            continue
        texts = [t for k in q["gold_editions"] for t in by_ed[k]]
        for e in q["expected"]:
            assert any(contains(t, e) for t in texts), f"{q['id']}: {e!r} not found in {q['gold_editions']}"


def test_gold_quotes_are_verbatim(chunks):
    text = {c.chunk_id: c.text for c in chunks}
    for q in load_questions():
        if q.get("abstain"):
            continue
        assert q["gold_chunk_ids"], q["id"]
        assert all(cid in text for cid in q["gold_chunk_ids"]), q["id"]


def test_scoring_rejects_forbidden_values_and_wrong_edition_support():
    item = {"id": "t", "category": "edition_trap", "expected": ["8 characters"],
            "forbidden": ["15 characters"], "gold_editions": ["63B-r3"]}
    ed = {"r3": "63B-r3", "r4": "63B-r4"}
    txt = {"r3": "at least 8 characters", "r4": "a minimum of 15 characters"}
    ok = score(item, {"answer": "8 characters", "abstained": False,
                      "citations": [{"id": "r3", "verified": True}]}, ed, txt)
    mixed = score(item, {"answer": "8 characters, or 15 characters", "abstained": False,
                         "citations": [{"id": "r4", "verified": True}]}, ed, txt)
    assert ok["correct"] and ok["supported"] and not ok["wrong_edition"]
    assert not mixed["correct"] and not mixed["supported"] and mixed["wrong_edition"]


# --- release gate on recorded runs --------------------------------------------------------


@pytest.mark.parametrize("path", sorted(RESULTS.rglob("*.json")), ids=lambda p: str(p.relative_to(RESULTS)))
def test_recorded_results_rescore_to_saved_summary(path: Path):
    """The committed results must reproduce their own summary."""
    saved = json.loads(path.read_text())["summary"]
    fresh = rescore(path)
    for key in ("answer_accuracy", "supported_by_gold_citation", "abstention_recall", "wrong_edition_citation"):
        assert fresh[key] == saved[key], key


def test_full_pipeline_meets_release_floor():
    path = RESULTS / "full__gpt-5.4-mini.json"
    if not path.exists():
        pytest.skip("no recorded run")
    s = rescore(path)
    assert s["abstention_recall"]["pct"] == 100
    assert s["wrong_edition_citation"]["k"] == 0
    assert s["answer_accuracy"]["pct"] >= 95
