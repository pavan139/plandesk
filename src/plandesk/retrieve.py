"""Hybrid retrieval (BM25 + embeddings) with an edition filter.

The edition filter is the "temporal" part: NIST revises guidance in place, so
SP 800-63B Rev. 3 and Rev. 4 (or CSF 1.1 and 2.0) often contain near-identical
sentences with different numbers or normative keywords. A retriever that
ignores the edition can cite the right sentence from the wrong revision.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from .corpus import ROOT, Chunk
from .editions import EditionScope, scope_for

EMBED_MODEL = "text-embedding-3-small"
EMBED_PATH = ROOT / "data" / "embeddings.npy"
SENT_EMBED_PATH = ROOT / "data" / "sentence_embeddings.npy"

# Sentence boundaries, plus the start of each table row in the frameworks' appendices
# (CSF "ID.RA-09:", AI 600-1 "MS-2.3-004"), which often have no full stop before them.
_SENT_SPLIT = re.compile(r"(?<=[.;:!?])\s+|\s+(?=[A-Z]{2}\.[A-Z]{2}-\d{1,2}\b)|\s+(?=[A-Z]{2}-\d+\.\d+-\d{3}\b)")


def sentences_of(text: str) -> list[str]:
    return [s for s in (p.strip() for p in _SENT_SPLIT.split(text)) if len(s) >= 25]

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = set(
    "a an and are as at be by can do does for from how i if in is it my of on or the "
    "to was what when which who will with you your this that there".split()
)


_COMPOUND = re.compile(r"[a-z0-9]+(?:[.-][a-z0-9]+)+")


def tokenize(text: str) -> list[str]:
    """Words, plus identifiers kept whole (MS-2.3-004, PR.AA-05, 800-63B-4), so an
    exact identifier in a question matches the one passage that contains it."""
    low = text.lower()
    words = [t for t in _TOKEN.findall(low) if t not in _STOP]
    compounds = [m.group(0).strip(".-") for m in _COMPOUND.finditer(low) if re.search(r"\d", m.group(0))]
    return words + compounds


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.4, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tfs = [Counter(tokenize(d)) for d in docs]
        self.lens = np.array([sum(tf.values()) for tf in self.tfs], dtype=float)
        self.avg = float(self.lens.mean())
        df: Counter[str] = Counter()
        for tf in self.tfs:
            df.update(tf.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> np.ndarray:
        q = tokenize(query)
        out = np.zeros(len(self.tfs))
        for i, tf in enumerate(self.tfs):
            norm = self.k1 * (1 - self.b + self.b * self.lens[i] / self.avg)
            s = 0.0
            for t in q:
                f = tf.get(t)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + norm)
            out[i] = s
        return out


@dataclass
class Retrieval:
    chunks: list[Chunk]
    scope: EditionScope = field(default_factory=lambda: EditionScope([], None, False, [], []))

    @property
    def out_of_coverage(self) -> list[str]:
        return self.scope.out_of_coverage


def _rrf(ranked_lists: list[np.ndarray], k: int = 60) -> dict[int, float]:
    fused: dict[int, float] = {}
    for ranked in ranked_lists:
        for rank, i in enumerate(ranked):
            fused[int(i)] = fused.get(int(i), 0.0) + 1.0 / (k + rank)
    return fused


class Retriever:
    def __init__(self, chunks: list[Chunk], use_embeddings: bool = True, client=None):
        self.chunks = chunks
        # Reading order: the chunk that follows each chunk in the same document.
        self.next_of = {
            i: i + 1 for i in range(len(chunks) - 1)
            if chunks[i + 1].edition_key == chunks[i].edition_key
        }
        self.bm25 = BM25([f"{c.edition.doc} {c.edition.title} {c.text}" for c in chunks])
        # Small-to-big: every sentence (and table row) is indexed on its own and points
        # back to its chunk, so one line in a dense appendix table can still be found.
        self.sent_text: list[str] = []
        self.sent_chunk: list[int] = []
        for i, c in enumerate(chunks):
            for sent in sentences_of(c.text):
                self.sent_text.append(sent)
                self.sent_chunk.append(i)
        self.sent_chunk_arr = np.array(self.sent_chunk)
        self.sent_bm25 = BM25(self.sent_text)
        self.client = client
        self.emb = None
        self.sent_emb = None
        if use_embeddings:
            self.emb = self._load_or_build_embeddings()
            self.sent_emb = self._load_or_build(SENT_EMBED_PATH, self.sent_text, np.float16)

    def _embed(self, texts: list[str]) -> np.ndarray:
        vecs = []
        for i in range(0, len(texts), 256):
            resp = self.client.embeddings.create(model=EMBED_MODEL, input=texts[i : i + 256])
            vecs.extend(d.embedding for d in resp.data)
        arr = np.array(vecs, dtype=np.float32)
        return arr / np.linalg.norm(arr, axis=1, keepdims=True)

    def _load_or_build_embeddings(self) -> np.ndarray:
        return self._load_or_build(EMBED_PATH, [f"{c.edition.label}: {c.text}" for c in self.chunks])

    def _load_or_build(self, path, texts: list[str], dtype=np.float32) -> np.ndarray:
        if path.exists():
            arr = np.load(path)
            if len(arr) == len(texts):
                return arr.astype(np.float32)
        arr = self._embed(texts)
        np.save(path, arr.astype(dtype))
        return arr

    def _sentence_hits(self, question: str, idx: np.ndarray, qv: np.ndarray | None, n: int) -> list[int]:
        """Best chunks by their single best-matching sentence or table row (small-to-big)."""
        allowed = np.zeros(len(self.chunks), dtype=bool)
        allowed[idx] = True
        sid = np.nonzero(allowed[self.sent_chunk_arr])[0]
        if not len(sid):
            return []
        lists = [sid[np.argsort(-self.sent_bm25.scores(question)[sid])][:100]]
        if qv is not None and self.sent_emb is not None:
            lists.append(sid[np.argsort(-(self.sent_emb[sid] @ qv))][:100])
        fused = _rrf(lists)
        out: list[int] = []
        for j in sorted(fused, key=fused.get, reverse=True):
            ci = int(self.sent_chunk_arr[j])
            if ci not in out:
                out.append(ci)
            if len(out) >= n:
                break
        return out

    def _pinned(self, question: str, idx: np.ndarray) -> list[int]:
        """Chunks that contain an exact identifier from the question (MS-2.3-004,
        PR.AA-05, GV-1.2-001). Identifiers that appear in many chunks are ignored."""
        ids = [t for t in tokenize(question) if re.search(r"[a-z]", t) and re.search(r"\d", t)
               and re.search(r"[.-]", t) and not t.startswith("800-")]
        out: list[int] = []
        for ident in ids:
            hits = [int(i) for i in idx if ident in self.chunks[i].text.lower()]
            if 0 < len(hits) <= 3:
                out += [h for h in hits if h not in out]
        return out[:2]

    def _rank(self, question: str, idx: np.ndarray, qv: np.ndarray | None) -> list[int]:
        bm = self.bm25.scores(question)[idx]
        lists = [idx[np.argsort(-bm)][:50]]
        if qv is not None:
            lists.append(idx[np.argsort(-(self.emb[idx] @ qv))][:50])
        fused = _rrf(lists)
        pinned = self._pinned(question, idx)
        return pinned + [i for i in sorted(fused, key=fused.get, reverse=True) if i not in pinned]

    def _expand(self, picked: list[int], n: int) -> list[int]:
        """Append the next chunk in reading order for the top `n` hits, so a
        list or rule that runs past a chunk boundary arrives whole."""
        out = list(picked)
        for i in picked[:n]:
            j = self.next_of.get(i)
            if j is not None and j not in out:
                out.append(j)
        return out

    def search(self, question: str, k: int = 6, edition_aware: bool = True, expand: int = 0,
               scope: EditionScope | None = None, sentences: int = 0) -> Retrieval:
        """`scope` reuses an edition scope decided earlier (for follow-up queries that do
        not repeat the edition the original question named). `sentences` adds up to that
        many chunks found by their best single sentence or table row (small-to-big),
        up to k + expand + sentences chunks in all."""
        qv = self._embed([question])[0] if self.emb is not None else None
        r = self._search(question, k, edition_aware, scope, qv)
        pos = {c.chunk_id: i for i, c in enumerate(self.chunks)}
        idx = [pos[c.chunk_id] for c in r.chunks]
        if expand:
            idx = self._expand(idx, expand)
        if sentences:
            cap = k + expand + sentences
            allowed = np.array([i for i, c in enumerate(self.chunks)
                                if r.scope.keys is None or c.edition_key in r.scope.keys])
            for ci in self._sentence_hits(question, allowed, qv, cap):
                if len(idx) >= cap:
                    break
                if ci not in idx:
                    idx.append(ci)
        r.chunks = [self.chunks[i] for i in idx]
        return r

    def _search(self, question: str, k: int, edition_aware: bool, scope: EditionScope | None = None,
                qv: np.ndarray | None = None) -> Retrieval:
        if scope is None:
            scope = scope_for(question) if edition_aware else EditionScope([], None, False, [], [])
        all_idx = np.arange(len(self.chunks))
        if scope.keys is None:
            top = self._rank(question, all_idx, qv)[:k]
            return Retrieval([self.chunks[i] for i in top], scope)

        allowed = set(scope.keys)
        idx = np.array([i for i, c in enumerate(self.chunks) if c.edition_key in allowed])
        if not scope.comparison:
            top = self._rank(question, idx, qv)[:k]
            return Retrieval([self.chunks[i] for i in top], scope)

        # Comparison: give every compared edition an equal share of the slots,
        # so the newer edition cannot crowd the older one out (or vice versa).
        compared = sorted(
            {self.chunks[i].edition_key for i in idx
             if self.chunks[i].family in scope.families}
        )
        per = max(1, k // max(1, len(compared)))
        picked: list[int] = []
        for key in compared:
            sub = np.array([i for i in idx if self.chunks[i].edition_key == key])
            picked += self._rank(question, sub, qv)[:per]
        for i in self._rank(question, idx, qv):
            if len(picked) >= k:
                break
            if i not in picked:
                picked.append(i)
        return Retrieval([self.chunks[i] for i in picked[:k]], scope)


def default_retriever(use_embeddings: bool = True) -> Retriever:
    from .corpus import load_chunks

    client = None
    if use_embeddings:
        from openai import OpenAI

        client = OpenAI()
    return Retriever(load_chunks(), use_embeddings=use_embeddings, client=client)


__all__ = ["BM25", "Retriever", "Retrieval", "default_retriever", "tokenize"]
