"""The documents PlanDesk indexes, and how a question is mapped to an edition.

NIST revises its guidance in place: SP 800-63B Rev. 3 (2017) and Rev. 4 (2025)
often state the same requirement with a different number or a different
normative keyword ("SHOULD NOT" became "SHALL NOT"), and CSF 1.1 and 2.0 count
their Functions differently. A retriever that ignores the edition can quote the
right sentence from the wrong revision. This module decides which edition a
question is about before anything is retrieved.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Edition:
    key: str  # stable id used in chunk ids and eval gold labels
    family: str  # documents that are editions of each other share a family
    edition: str  # human label within the family
    year: int
    doc: str  # the publication's own identifier
    title: str
    stem: str  # PDF file stem under data/raw
    url: str
    rank: int  # higher is newer within a family

    @property
    def label(self) -> str:
        return f"NIST {self.doc} ({self.year})"


EDITIONS: tuple[Edition, ...] = (
    Edition(
        "63B-r3", "SP 800-63B", "Rev. 3", 2017, "SP 800-63B",
        "Digital Identity Guidelines: Authentication and Lifecycle Management",
        "NIST.SP.800-63b",
        "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-63b.pdf", 3,
    ),
    Edition(
        "63B-r4", "SP 800-63B", "Rev. 4", 2025, "SP 800-63B-4",
        "Digital Identity Guidelines: Authentication and Authenticator Management",
        "NIST.SP.800-63B-4",
        "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-63B-4.pdf", 4,
    ),
    Edition(
        "csf-1.1", "CSF", "1.1", 2018, "Cybersecurity Framework Version 1.1",
        "Framework for Improving Critical Infrastructure Cybersecurity",
        "NIST.CSWP.04162018",
        "https://nvlpubs.nist.gov/nistpubs/CSWP/NIST.CSWP.04162018.pdf", 11,
    ),
    Edition(
        "csf-2.0", "CSF", "2.0", 2024, "CSWP 29 (CSF 2.0)",
        "The NIST Cybersecurity Framework (CSF) 2.0",
        "NIST.CSWP.29",
        "https://nvlpubs.nist.gov/nistpubs/CSWP/NIST.CSWP.29.pdf", 20,
    ),
    Edition(
        "ai-rmf-1.0", "AI RMF", "1.0", 2023, "AI 100-1 (AI RMF 1.0)",
        "Artificial Intelligence Risk Management Framework (AI RMF 1.0)",
        "NIST.AI.100-1",
        "https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf", 10,
    ),
    Edition(
        "ai-600-1", "AI 600-1", "2024", 2024, "AI 600-1",
        "Artificial Intelligence Risk Management Framework: Generative AI Profile",
        "NIST.AI.600-1",
        "https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.600-1.pdf", 1,
    ),
)

BY_KEY = {e.key: e for e in EDITIONS}
BY_STEM = {e.stem: e for e in EDITIONS}


def family_editions(family: str) -> list[Edition]:
    return sorted((e for e in EDITIONS if e.family == family), key=lambda e: e.rank)


def latest(family: str) -> Edition:
    return family_editions(family)[-1]


# --- question -> family -------------------------------------------------------

_FAMILY_CUES: dict[str, re.Pattern[str]] = {
    "SP 800-63B": re.compile(
        r"800-63|digital identity|authenticat|password|passphrase|memori[sz]ed secret|"
        r"\baal ?[123]?\b|multi-?factor|\bmfa\b|\botp\b|one-time pass|passkey|syncable|"
        r"phishing[- ]resist|biometric|reauthenticat|verifier|subscriber|"
        r"\bcsp\b|look-?up secret|out-of-band|\bsms\b|throttl|rate limit",
        re.I,
    ),
    "CSF": re.compile(
        r"\bcsf\b|cybersecurity framework|framework core|implementation tiers?|\btiers?\b|"
        r"framework profiles?|subcategor|\bidentify\b|\bprotect\b|\bdetect\b|\brespond\b|"
        r"\brecover\b|critical infrastructure|cswp|supply chain risk",
        re.I,
    ),
    "AI RMF": re.compile(
        r"ai rmf|ai risk management framework|ai 100-1|trustworth|\bmap\b|\bmeasure\b|"
        r"\bmanage\b|ai actors?|ai lifecycle|socio-?technical|explainab|interpretab",
        re.I,
    ),
    "AI 600-1": re.compile(
        r"600-1|generative ai|\bgai\b|genai|gen ai|generative artificial|confabulat|"
        r"\bcbrn\b|information integrity|homogeni[sz]ation|value chain|"
        r"dangerous, violent|obscene|intellectual property|content provenance|"
        r"pre-deployment testing|red[- ]team",
        re.I,
    ),
}


def families_in(question: str) -> list[str]:
    """Families a question mentions, strongest explicit signals first."""
    q = question
    explicit = []
    if re.search(r"800-63", q):
        explicit.append("SP 800-63B")
    if re.search(r"\bcsf\b|cybersecurity framework|cswp", q, re.I):
        explicit.append("CSF")
    if re.search(r"ai rmf|ai risk management framework|ai 100-1", q, re.I):
        explicit.append("AI RMF")
    if re.search(r"600-1|generative ai profile|gai profile|genai profile", q, re.I):
        explicit.append("AI 600-1")
    if explicit:
        return explicit
    return [f for f, pat in _FAMILY_CUES.items() if pat.search(q)]


# --- question -> edition --------------------------------------------------------

_REV = re.compile(
    r"\b(?:rev(?:ision)?\.?\s*|r)([1-9])\b|800-63[ab]?-([1-9])\b|800-63-([1-9])\b", re.I
)
_SECTION_REF = re.compile(
    r"\b(?:sec(?:tion)?s?\.?|§|appendix|table|fig(?:ure)?\.?)\s*[A-Z]?\d+(?:\.\d+)*"
    r"|\b\d+\.\d+\.\d+(?:\.\d+)*"
    # AI RMF / AI 600-1 subcategories and actions (MEASURE 1.1, GV-1.2-001) and CSF ids (PR.AA-05)
    r"|\b(?:govern|map|measure|manage|gv|mp|ms|mg)\s*-?\s*\d+(?:\.\d+)*(?:-\d+)?"
    r"|\b[A-Z]{2}\.[A-Z]{2}-\d+",
    re.I,
)
_FAMILY_VERSION = {
    "CSF": re.compile(
        r"(?:\bcsf|cybersecurity framework(?:\s*\(csf\))?)\s*(?:version\s*|v)?(\d\.\d)(?![\d.])", re.I
    ),
    "AI RMF": re.compile(
        r"(?:ai rmf|ai risk management framework(?:\s*\(ai rmf\))?)\s*(?:version\s*|v)?(\d\.\d)(?![\d.])",
        re.I,
    ),
}
_BARE_VERSION = re.compile(r"(?:\bversion\s*|\bv)?(?<![\d.])(\d\.\d)(?![\d.])", re.I)
_YEAR_ALIASES = {"63B-r3": (2017, 2020), "63B-r4": (2025,), "csf-1.1": (2018,), "csf-2.0": (2024,)}
_OLDER = re.compile(r"\b(previous|prior|older|earlier|original|old|superseded|withdrawn)\b", re.I)
_NEWER = re.compile(r"\b(current|latest|newest|new|updated|final|most recent)\b", re.I)
_COMPARE = re.compile(
    r"\b(changed|changes? (?:between|from|since|in)|differ\w*|compare\w*|comparison|versus|vs\.?|"
    r"used to|no longer|anymore|added|removed|dropped|new in|replaced?|still)\b",
    re.I,
)

# Editions that exist (or might) but are not indexed: refuse instead of guessing.
_KNOWN_UNINDEXED = {
    "SP 800-63B": {"1", "2", "5", "6"},
    "CSF": {"1.0", "3.0", "2.1"},
    "AI RMF": {"1.1", "2.0"},
}


@dataclass
class EditionScope:
    families: list[str]
    keys: list[str] | None  # allowed edition keys; None means no filter
    comparison: bool
    defaulted: list[str]  # families where no edition was named and the latest was used
    out_of_coverage: list[str]  # human-readable edition names the corpus lacks

    def describe(self) -> str:
        if self.keys is None:
            return "all indexed editions"
        return ", ".join(BY_KEY[k].label for k in self.keys)


def _named_editions(question: str, family: str, only_family: bool) -> tuple[set[str], set[str]]:
    """Return (edition keys named, unindexed edition names) for one family."""
    named: set[str] = set()
    missing: set[str] = set()
    eds = family_editions(family)
    q = _SECTION_REF.sub(" ", question)
    if family == "SP 800-63B":
        for m in _REV.finditer(q):
            n = next(g for g in m.groups() if g)
            hit = [e for e in eds if e.edition == f"Rev. {n}"]
            if hit:
                named.add(hit[0].key)
            else:
                missing.add(f"SP 800-63B Rev. {n}")
    elif family in _FAMILY_VERSION:
        versions = [m.group(1) for m in _FAMILY_VERSION[family].finditer(q)]
        # A bare "1.1" is read as a version only for the CSF; in AI RMF questions
        # numbers like 1.1 are subcategories.
        if not versions and only_family and family == "CSF":
            versions = [m.group(1) for m in _BARE_VERSION.finditer(q)]
        for v in versions:
            hit = [e for e in eds if e.edition == v]
            if hit:
                named.add(hit[0].key)
            elif v in _KNOWN_UNINDEXED.get(family, set()):
                missing.add(f"{family} {v}")
    if len(eds) > 1:
        for e in eds:
            if any(re.search(rf"\b{y}\b", q) for y in _YEAR_ALIASES.get(e.key, (e.year,))):
                named.add(e.key)
    return named, missing


def scope_for(question: str) -> EditionScope:
    fams = families_in(question)
    # An edition token with no topic cue still tells us the family.
    if not fams and _REV.search(question):
        fams = ["SP 800-63B"]
    keys: set[str] = set()
    defaulted: list[str] = []
    missing: list[str] = []
    comparison = False
    for fam in fams:
        eds = family_editions(fam)
        named, unindexed = _named_editions(question, fam, len(fams) == 1)
        missing.extend(sorted(unindexed))
        if len(eds) == 1:
            keys.add(eds[0].key)
            continue
        wants_compare = len(named) >= 2 or (
            _COMPARE.search(question) is not None and (len(named) >= 1 or _OLDER.search(question))
        )
        if wants_compare:
            comparison = True
            keys.update(e.key for e in eds)
        elif named:
            keys.update(named)
        elif _OLDER.search(question):
            keys.add(eds[-2].key)
        else:
            keys.add(eds[-1].key)
            if not _NEWER.search(question):
                defaulted.append(fam)
    if not fams:
        return EditionScope([], None, False, [], missing)
    # Editions of families the question does not mention stay searchable.
    untouched = [e.key for e in EDITIONS if e.family not in fams]
    return EditionScope(fams, sorted(keys) + untouched, comparison, defaulted, missing)
