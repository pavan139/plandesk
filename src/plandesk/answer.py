"""Answer generation with citations, grounding guards and abstention.

The model must return JSON with quoted evidence. Before an answer is shown,
two guards run:

1. Quote guard: every quote is checked verbatim (after whitespace, ligature and
   punctuation normalisation) against the chunk it cites. At least one quote
   must verify.
2. Number guard: every quantity the answer states must appear in a chunk the
   answer cites with a verified quote. A model that writes "15 characters"
   while citing a sentence that says "8 characters" is caught here.

If either guard fails, the model gets one repair turn with the exact problems
listed. If it still fails, the answer becomes an abstention. By construction,
then, no answer reaches the user unless its quotes are verbatim and every
number in it can be traced to cited text.
"""

from __future__ import annotations

import difflib
import json
import re
import time
import unicodedata
from dataclasses import asdict, dataclass, field

from .corpus import Chunk
from .editions import EDITIONS, EditionScope
from .retrieve import Retriever

# USD per 1M tokens (input, output). Left empty on purpose: fill in current
# provider prices to get dollar estimates. Reports always include raw token
# counts, which do not go stale.
PRICES: dict[str, tuple[float, float]] = {}

# Retrieval settings for the full pipeline (chosen on the dev split only).
TOP_K = 8
EXPAND_NEIGHBORS = 3
SENTENCE_EXTRA = 1  # small-to-big: chunks found by a single sentence or table row

COVERAGE = "; ".join(f"{e.label} ({e.title})" for e in EDITIONS)

SYSTEM = f"""You answer questions about NIST guidance using ONLY the numbered excerpts provided. The index covers: {COVERAGE}.

Rules:
- Use only facts stated in the excerpts. Do not use outside knowledge, even if you are sure it is right.
- Editions matter. Each excerpt is labelled with its publication and year. Answer from the edition the question asks about. If the question names no edition, answer from the newest edition shown and say which edition you used.
- Keep NIST's normative keywords exact: SHALL / SHALL NOT are requirements, SHOULD / SHOULD NOT are recommendations, MAY is permission. Do not turn a SHOULD into a requirement.
- If the question contains a false premise that the excerpts contradict (a wrong number, edition, name or attribution), do not abstain: say the premise is wrong and give what the excerpts actually state, with citations.
- Support every factual claim with a citation: the excerpt id and a verbatim quote (copy 5 to 60 consecutive words exactly as they appear) that contains the fact. When comparing editions, cite each edition.
- Only state numbers that appear in the excerpts you cite. Do not compute new numbers.
- If the excerpts answer the question, even partly, answer with what they state, cite it, and say what (if anything) they leave out. Lists may be split across excerpts: combine them.
- Set "abstain" to true when the excerpts do not address the question, or when the question asks about a document, edition or topic that the excerpts do not cover, even if related material is present. Do not guess.
- This is not legal or compliance advice; do not tell the user what their organisation must do beyond what the text says.

Classify your answer with "answer_type":
- "full": the excerpts answer the question.
- "partial": they answer part of it; say what is missing.
- "none": they do not answer the question that was asked (related facts on other points do not count). Then "abstain" is true. If your answer would open by saying the excerpts do not contain or identify what was asked, the answer_type is "none".
If the answer_type is "partial" or "none", give up to three short keyword queries for the missing information in "search_queries".

Return JSON only:
{{"answer": string, "answer_type": "full" | "partial" | "none", "abstain": boolean, "search_queries": [string], "citations": [{{"id": string, "quote": string}}]}}"""

CLOSED_BOOK_SYSTEM = """You answer questions about NIST guidance (SP 800-63B, the Cybersecurity Framework, the AI RMF and the Generative AI Profile) from your own knowledge.
If you are not confident, set "abstain" to true.
Return JSON only: {"answer": string, "abstain": boolean, "citations": []}"""

REPAIR = """Your answer failed automatic verification:
{problems}
Revise it. Copy each quote character-for-character from a single excerpt, cite the excerpt that contains it, and state only numbers that appear in the excerpts you cite. If the excerpts do not support an answer, set "abstain" to true. Return JSON only, in the same format."""

_DASHES = {"\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-", "\u2212": "-"}
_QUOTES = str.maketrans({"\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"', "\u00a0": " ", **_DASHES})
_DASH_TABLE = str.maketrans(_DASHES)


_FOOTNOTE_AFTER_PUNCT = re.compile(r"(?<=[A-Za-z][.,;:\u201d\u2019)\"'])\d{1,2}(?=\s|$)")
_FOOTNOTE_AFTER_YEAR = re.compile(r"\b((?:19|20)\d{2})\d{1,2}\b")


def strip_footnotes(text: str) -> str:
    """PDF extraction glues footnote markers to the text before them: "deceived.6",
    "February 20133" (2013 plus footnote 3). Remove only those two patterns."""
    return _FOOTNOTE_AFTER_YEAR.sub(r"\1", _FOOTNOTE_AFTER_PUNCT.sub("", text))


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).translate(_QUOTES).lower()
    s = re.sub(r"(\w)-\s+(\w)", r"\1\2", s)  # hyphenation across line breaks
    s = re.sub(r"(?<=\d)[ \u00a0\u2009\u202f](?=\d{3}\b)", "", s)  # "10 000" == "10000"
    s = re.sub(r"\s+", " ", s)
    return s.strip(" .;:,\"'")


# --- number guard -----------------------------------------------------------

_NUMBER_WORDS = {
    w: str(i) for i, w in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen "
        "fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
    )
}
_IDENTIFIERS = re.compile(
    r"\b\d{2,4}-\d+[A-Za-z]?(?:-\d+)?\b"  # 800-63B-4, 600-1, 140-3
    r"|\b(?:SP|IR|NISTIR|FIPS|CSWP)\s*\d+[\w.-]*"
    r"|\b(?:step|tier|level|phase)\s*\d+"
    r"|\brev(?:ision)?\.?\s*\d+"
    r"|\b(?:csf|ai rmf|version|v)\s*\d+(?:\.\d+)+"
    r"|\b(?:sec(?:tion)?s?\.?|§|appendix|table|fig(?:ure)?\.?)\s*[A-Z]?\d+(?:\.\d+)*"
    r"|\b\d+(?:\.\d+){2,}\b"  # 5.1.1.2
    r"|\b(?:pdf\s*)?(?:pp?\.|pages?)\s*\d+(?:\s*-\s*\d+)?"
    r"|\b[A-Z]{2}\.[A-Z]{2}-\d+"  # PR.AA-01
    r"|\b(?:govern|map|measure|manage|gv|mp|ms|mg)\s*-?\s*\d+(?:\.\d+)*"
    r"|\b[AIF]AL\s?\d"
    r"|\b(?:63B-r\d|csf-\d\.\d|ai-rmf-\d\.\d|ai-600-1)\b"  # edition keys
    r"|\[[^\]]*\]"  # [chunk ids]
    r"|\b[\w.]+-p\d+-c\d+\b",
    re.I,
)
_SPACED_THOUSANDS = re.compile(r"(?<=\d)[ \u00a0\u2009\u202f](?=\d{3}\b)")
_LIST_MARKER = re.compile(r"(?m)(?:^|\s)\(?\d{1,2}[.)]\s")
_QUANTITY = re.compile(r"(?<![\w.])\d+(?:,\d{3})*(?:\.\d+)?(?!\.?\d)")


def _words_to_digits(text: str) -> str:
    return re.sub(
        r"\b(" + "|".join(_NUMBER_WORDS) + r")\b",
        lambda m: _NUMBER_WORDS[m.group(1).lower()], text, flags=re.I,
    )


_UNIT = (r"(?:characters?|digits?|bits?|bytes?|attempts?|tries|guesses|minutes?|hours?|days?|"
         r"seconds?|weeks?|months?|years?|times|percent|meters?|iterations?)\b")
_UNIT_WORDS = re.compile(r"\b(" + "|".join(_NUMBER_WORDS) + r")(?=[\s-]+" + _UNIT + ")", re.I)


def numbers_in(text: str, all_words: bool = True) -> set[str]:
    """Quantities stated in text, ignoring identifiers, section and page refs.

    With all_words=False (used on answers), number words count only before a unit
    ("eight characters", "ten minutes"): "two cases" or "one excerpt" is prose, not a
    claim. Digits always count.
    """
    t = unicodedata.normalize("NFKC", text).translate(_DASH_TABLE)
    t = _SPACED_THOUSANDS.sub("", t)  # NIST writes "1 in 10 000"
    if all_words:
        t = _words_to_digits(t)
    else:
        t = _UNIT_WORDS.sub(lambda m: _NUMBER_WORDS[m.group(1).lower()], t)
    t = _IDENTIFIERS.sub(" ", t)
    t = _LIST_MARKER.sub(" ", t)
    return {m.group(0).replace(",", "") for m in _QUANTITY.finditer(t)}


def unsupported_numbers(answer: str, evidence: list[str], allowed: set[str] = frozenset()) -> list[str]:
    have: set[str] = set(allowed)
    for text in evidence + [strip_footnotes(t) for t in evidence]:
        have |= numbers_in(text)
        t = _words_to_digits(_SPACED_THOUSANDS.sub("", unicodedata.normalize("NFKC", text).translate(_DASH_TABLE)))
        have |= {m.group(0).replace(",", "") for m in _QUANTITY.finditer(t)}
    return sorted(n for n in numbers_in(answer, all_words=False) if n not in have)


# --- data types -----------------------------------------------------------------


@dataclass
class Citation:
    id: str
    quote: str
    verified: bool
    source: str = ""
    snapped: bool = False  # the model's near-verbatim quote was replaced by the exact source text
    reassigned_from: str = ""  # the model cited a different excerpt id for this quote


@dataclass
class Answer:
    question: str
    answer: str
    abstained: bool
    citations: list[Citation] = field(default_factory=list)
    retrieved_ids: list[str] = field(default_factory=list)
    editions_searched: list[str] | None = None
    edition_defaulted: list[str] = field(default_factory=list)
    comparison: bool = False
    model: str = ""
    mode: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    cost_usd: float = 0.0
    guard: str = ""
    repaired: bool = False
    blocked_answer: str = ""  # what the guards stopped, kept for audit; never shown to users
    guard_problems: list[str] = field(default_factory=list)
    second_pass: bool = False  # a second retrieval pass ran on the model's search queries

    def to_dict(self) -> dict:
        return asdict(self)


_GUARDED = {"shall", "should", "may", "must", "not", "no", "never", "cannot", "can", "required",
            "recommended", "optional", "prohibited", "only", "all", "any", "none"}


def _tok(t: str) -> str:
    return re.sub(r"[^\w%$]", "", _norm(t))


def snap_quote(quote: str, text: str, min_cover: float = 0.85) -> str | None:
    """Return the exact span of `text` that the near-verbatim `quote` reproduces, or None.

    The span must cover at least 85% of the quote's words, in order, and be no longer
    than the quote by more than a quarter. It is rejected if the differing words include
    a number or a normative word (SHALL, SHOULD, MAY, NOT...), so a model that writes
    SHALL where the source says SHOULD is never "corrected" into agreement.
    """
    spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
    ct = [_tok(text[a:b]) for a, b in spans]
    qt = [t for t in (_tok(w) for w in quote.split()) if t]
    if len(qt) < 5:
        return None
    sm = difflib.SequenceMatcher(None, qt, ct, autojunk=False)
    blocks = [bl for bl in sm.get_matching_blocks() if bl.size]
    if not blocks:
        return None
    core = max(blocks, key=lambda bl: bl.size)
    near = [bl for bl in blocks if abs(bl.b - core.b) <= len(qt) + 2]
    matched = sum(bl.size for bl in near)
    a0, a1 = min(bl.b for bl in near), max(bl.b + bl.size for bl in near)
    if matched / len(qt) < min_cover or (a1 - a0) > 1.25 * len(qt) + 2:
        return None
    diff = set(qt) ^ set(ct[a0:a1])
    if any(t in _GUARDED or re.search(r"\d", t) for t in diff):
        return None
    return text[spans[a0][0]:spans[a1 - 1][1]]


def _texts(chunk: Chunk, cont: str) -> list[str]:
    """The chunk, and the chunk run on into the next one in reading order: a sentence
    can cross a chunk or page break ("... or bet" | "ter for all ...")."""
    out = [chunk.text]
    if cont:
        out += [chunk.text + cont, chunk.text + " " + cont]
    return out + [strip_footnotes(t) for t in out]


def _find(quote: str, chunk: Chunk, cont: str = "") -> tuple[bool, str]:
    """(verified, exact quote): verbatim first, then a guarded snap."""
    texts = _texts(chunk, cont)
    for text in texts:
        if _norm(quote) in _norm(text):
            return True, quote
    for text in texts:
        snapped = snap_quote(quote, text)
        if snapped:
            return True, snapped
    # A quote stitched from sentences that are not adjacent in the source (or elided
    # with "..."): every part must verify on its own; the gap is shown as " … ".
    parts = [p.strip(" .") for p in re.split(r"(?<=[.;:!?])\s+|\s*(?:\.\.\.|\u2026)\s*", quote)]
    parts = [p for p in parts if len(p) >= 12]
    if len(parts) >= 2:
        exact = []
        for part in parts:
            hit = next((part for t in texts if _norm(part) in _norm(t)), None)
            hit = hit or next((sn for t in texts if (sn := snap_quote(part, t))), None)
            if not hit:
                return False, quote
            exact.append(hit)
        return True, " \u2026 ".join(exact)
    return False, quote


def verify_citations(raw: list[dict], by_id: dict[str, Chunk], cont: dict[str, str] | None = None) -> list[Citation]:
    cont = cont or {}
    out = []
    for c in raw or []:
        if not isinstance(c, dict):
            continue
        cid = str(c.get("id", "")).strip().strip("[]").strip()
        quote = str(c.get("quote", "")).strip().strip("\"'\u201c\u201d\u2018\u2019").strip()
        if len(quote) < 12:
            out.append(Citation(cid, quote, False, by_id[cid].citation() if cid in by_id else ""))
            continue
        # the cited excerpt first, then any other retrieved excerpt (a wrong id is common)
        order = ([by_id[cid]] if cid in by_id else []) + [ch for k, ch in by_id.items() if k != cid]
        cit = Citation(cid, quote, False, by_id[cid].citation() if cid in by_id else "")
        for ch in order:
            ok, exact = _find(quote, ch, cont.get(ch.chunk_id, ""))
            if ok:
                cit = Citation(ch.chunk_id, exact, True, ch.citation(), snapped=exact != quote,
                               reassigned_from=cid if ch.chunk_id != cid else "")
                break
        out.append(cit)
    return out


def check(data: dict, by_id: dict[str, Chunk], question: str = "",
          cont: dict[str, str] | None = None) -> tuple[list[Citation], list[str], list[str]]:
    """Run both guards on a model response.

    Returns (citations, hard problems, notes). Hard problems block the answer:
    no verified quote, or a number with no support in the cited evidence. Notes
    (an extra quote that did not verify) do not block it; unverified quotes are
    simply never shown.
    """
    cont = cont or {}
    cites = verify_citations(data.get("citations", []), by_id, cont)
    if data.get("abstain"):
        return cites, [], []
    notes = []
    for c in cites:
        if not c.verified:
            where = "an excerpt id that was not provided" if c.id not in by_id else f"excerpt {c.id}"
            notes.append(f'- The quote "{c.quote[:160]}" was not found verbatim in {where}.')
    hard = []
    verified = [c for c in cites if c.verified]
    if not verified:
        hard.append("- No citation could be verified, so the answer has no checkable support.")
    else:
        evidence = [by_id[c.id].text + " " + cont.get(c.id, "") for c in verified]
        allowed = {str(e.year) for e in EDITIONS} | numbers_in(question)
        missing = unsupported_numbers(str(data.get("answer", "")), evidence, allowed)
        if missing:
            hard.append(
                "- These numbers in your answer do not appear in any excerpt you cited with a "
                f"verified quote: {', '.join(missing)}."
            )
    return cites, hard, notes


def _call(client, model: str, messages: list[dict]) -> tuple[dict, str, int, int, float]:
    t0 = time.perf_counter()
    resp = client.chat.completions.create(
        model=model, messages=messages, response_format={"type": "json_object"}
    )
    latency = time.perf_counter() - t0
    usage = resp.usage
    raw = resp.choices[0].message.content or "{}"
    try:
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError
    except (json.JSONDecodeError, ValueError):
        data = {"answer": "", "abstain": True, "citations": []}
    return data, raw, usage.prompt_tokens, usage.completion_tokens, latency


def _abstains(data: dict) -> bool:
    """The model's own label decides: "none" means the sources do not answer."""
    if data.get("answer_type") in ("full", "partial", "none"):
        return data["answer_type"] == "none"
    return bool(data.get("abstain"))


def _cost(model: str, tin: int, tout: int) -> float:
    pin, pout = PRICES.get(model, (0.0, 0.0))
    return (tin * pin + tout * pout) / 1_000_000


def _edition_note(scope: EditionScope) -> str:
    notes = []
    for fam in scope.defaulted:
        latest = max((e for e in EDITIONS if e.family == fam), key=lambda e: e.rank)
        notes.append(
            f"The question does not name an edition of {fam}; answer from {latest.label} "
            "and say so."
        )
    if scope.comparison:
        notes.append("The question compares editions: state what each edition says and cite both.")
    return ("\n\nNote: " + " ".join(notes)) if notes else ""


def answer(
    question: str,
    retriever: Retriever | None,
    client,
    model: str = "gpt-5.4-mini",
    mode: str = "full",
    k: int | None = None,
    expand: int | None = None,
) -> Answer:
    """mode:
    - 'closed_book': no retrieval
    - 'naive_rag': retrieval with no edition filter and no guards
    - 'edition_only': edition-aware retrieval, no guards
    - 'full': edition-aware retrieval + quote and number guards + one repair turn
    """
    if mode == "closed_book":
        data, _, tin, tout, lat = _call(
            client, model,
            [{"role": "system", "content": CLOSED_BOOK_SYSTEM}, {"role": "user", "content": question}],
        )
        return Answer(question, str(data.get("answer", "")), bool(data.get("abstain")),
                      model=model, mode=mode, input_tokens=tin, output_tokens=tout,
                      latency_s=lat, cost_usd=_cost(model, tin, tout))

    edition_aware = mode in ("full", "edition_only")
    k = TOP_K if k is None else k
    expand = (EXPAND_NEIGHBORS if mode == "full" else 0) if expand is None else expand
    sentences = SENTENCE_EXTRA if mode == "full" else 0
    r = retriever.search(question, k=k, edition_aware=edition_aware, expand=expand, sentences=sentences)
    base = dict(
        retrieved_ids=[c.chunk_id for c in r.chunks],
        editions_searched=r.scope.keys,
        edition_defaulted=r.scope.defaulted,
        comparison=r.scope.comparison,
        model=model,
        mode=mode,
    )

    if edition_aware and r.out_of_coverage:
        missing = ", ".join(r.out_of_coverage)
        covered = ", ".join(e.label for e in EDITIONS)
        return Answer(
            question,
            f"The index covers {covered}. It does not include {missing}, so I can't answer "
            "from it.",
            True, guard="edition_out_of_coverage", **base,
        )

    note = _edition_note(r.scope) if edition_aware else ""
    chunks = list(r.chunks)

    def ask(chs):
        context = "\n\n".join(f"[{c.chunk_id}] ({c.citation()})\n{c.text}" for c in chs)
        msgs = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Excerpts:\n{context}\n\nQuestion: {question}{note}"},
        ]
        return (msgs, *_call(client, model, msgs))

    messages, data, raw, tin, tout, lat = ask(chunks)
    data["abstain"] = _abstains(data)

    # Second pass: the model says the excerpts fall short, so search again with its own
    # queries, inside the same edition scope, and ask once more with the extra excerpts.
    second = False
    queries = [str(q) for q in (data.get("search_queries") or []) if str(q).strip()][:3]
    if mode == "full" and queries and data.get("answer_type") in ("partial", "none"):
        have = {c.chunk_id for c in chunks}
        extra = []
        for q in queries:
            for c in retriever.search(q, k=4, scope=r.scope).chunks:
                if c.chunk_id not in have and len(extra) < 6:
                    have.add(c.chunk_id)
                    extra.append(c)
        if extra:
            chunks += extra
            messages, data, raw, tin2, tout2, lat2 = ask(chunks)
            data["abstain"] = _abstains(data)
            tin, tout, lat, second = tin + tin2, tout + tout2, lat + lat2, True
    base["retrieved_ids"] = [c.chunk_id for c in chunks]

    by_id = {c.chunk_id: c for c in chunks}
    # the first 300 characters of the chunk that follows each one, for quotes that run on
    pos = {c.chunk_id: i for i, c in enumerate(retriever.chunks)}
    cont = {cid: retriever.chunks[retriever.next_of[pos[cid]]].text[:300]
            for cid in by_id if pos.get(cid) in retriever.next_of}
    cites, hard, notes = check(data, by_id, question, cont)

    guard, repaired = "", False
    blocked, problems = "", []
    if mode == "full" and hard:
        messages += [
            {"role": "assistant", "content": raw},
            {"role": "user", "content": REPAIR.format(problems="\n".join(hard + notes))},
        ]
        data2, _, tin2, tout2, lat2 = _call(client, model, messages)
        data2["abstain"] = _abstains(data2)
        tin, tout, lat = tin + tin2, tout + tout2, lat + lat2
        cites2, hard2, _ = check(data2, by_id, question, cont)
        if hard2:
            guard = "no_verified_citation" if not any(c.verified for c in cites2) else "unsupported_number"
            blocked, problems = str(data2.get("answer", "")), hard2
            data = {
                "answer": "I couldn't verify every part of an answer against the publications, "
                          "so I won't answer.",
                "abstain": True,
                "citations": data2.get("citations", []),
            }
            cites = cites2
        else:
            data, cites, repaired = data2, cites2, True
            guard = "repaired"

    if mode == "full" and not data.get("abstain"):
        # Show only evidence that verified; unverified quotes never reach the user.
        cites = [c for c in cites if c.verified]

    return Answer(
        question, str(data.get("answer", "")), bool(data.get("abstain")), cites,
        input_tokens=tin, output_tokens=tout, latency_s=lat,
        cost_usd=_cost(model, tin, tout), guard=guard, repaired=repaired,
        blocked_answer=blocked, guard_problems=problems, second_pass=second, **base,
    )
