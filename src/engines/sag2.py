"""Engine 3: SAG2 — Embedding-Free, Vectorless Multi-Hop RAG.

Implements the core SAG2 architecture:
1. Zero-model-call offline indexing into a lightweight SQLite lexical BM25 index
   representing an implicit passage-term hypergraph.
2. Query-time iterative multi-hop traversal:
   - Hop 0: lexical retrieval from SQLite
   - Decision Model (JEV-style cross-encoder probability scorer) filters & ranks
     candidates conditioned on the growing evidence chain
   - Salient high-IDF terms from newly accepted passages are activated to query
     unvisited passages in the SQLite hypergraph for Hop 1..H.
"""

from __future__ import annotations

import math
import re
import sqlite3
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import jieba

from src.config import SAG2Config
from src.data.rjua_loader import CorpusDoc
from src.engines.base import (
    BaseEngine,
    EngineResponse,
    IndexStats,
    RetrievedEvidence,
    build_clinical_messages,
    parse_clinical_response,
)
from src.models.llm import BaseLLM
from src.models.retrievers_models import BaseDecisionScorer


_ZH_STOPWORDS: Set[str] = {
    "的", "了", "在", "是", "我", "有", "和", "就", "不", "人", "都", "一", "一个",
    "上", "也", "很", "到", "说", "要", "去", "你", "会", "着", "没有", "看", "好",
    "自己", "这", "那", "他", "她", "它", "们", "与", "或", "但", "而", "因为",
    "所以", "患者", "建议", "临床", "可能", "需要", "进行", "检查", "治疗", "出现",
    "引起", "导致", "可以", "一般", "主要", "常见", "情况", "方法", "症状",
}


def _tokenize_terms(text: str) -> List[str]:
    cleaned = re.sub(r"[^\w\u4e00-\u9fff]+", " ", text or "")
    tokens = []
    for tok in jieba.lcut(cleaned):
        t = tok.strip().lower()
        if len(t) >= 2 and t not in _ZH_STOPWORDS and not t.isdigit():
            tokens.append(t)
    return tokens


class SAG2Engine(BaseEngine):
    """Embedding-Free, Vectorless Multi-Hop RAG (SQLite hypergraph + Decision Model)."""

    name = "sag2"

    def __init__(
        self,
        llm: BaseLLM,
        decision_scorer: BaseDecisionScorer,
        db_path: Path,
        config: Optional[SAG2Config] = None,
    ):
        self.llm = llm
        self.decision_scorer = decision_scorer
        self.db_path = Path(db_path)
        self.config = config or SAG2Config()

        self._conn: Optional[sqlite3.Connection] = None
        self._num_docs: int = 0
        self._avg_doc_len: float = 1.0

    def _connect(self) -> sqlite3.Connection:
        if self._conn is None:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(self.db_path))
            self._conn.row_factory = sqlite3.Row
        return self._conn

    def _load_meta(self) -> bool:
        conn = self._connect()
        cur = conn.cursor()
        cur.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='meta'"
        )
        if not cur.fetchone():
            return False
        rows = dict(cur.execute("SELECT key, value FROM meta").fetchall())
        if "num_docs" not in rows:
            return False
        self._num_docs = int(rows["num_docs"])
        self._avg_doc_len = float(rows["avg_doc_len"])
        return self._num_docs > 0

    def index(self, corpus: List[CorpusDoc], force_rebuild: bool = False) -> IndexStats:
        """Build SQLite lexical passage-term hypergraph with ZERO model calls."""
        t0 = time.perf_counter()
        if not force_rebuild and self.db_path.exists() and self._load_meta():
            if self._num_docs == len(corpus):
                return IndexStats(
                    engine_name=self.name,
                    num_docs=self._num_docs,
                    index_time_s=time.perf_counter() - t0,
                    llm_calls=0,
                    extra={"loaded_from_cache": True, "vectorless": True},
                )

        if self._conn is not None:
            self._conn.close()
            self._conn = None
        if self.db_path.exists():
            self.db_path.unlink()

        conn = self._connect()
        cur = conn.cursor()
        cur.executescript(
            """
            CREATE TABLE docs (
                doc_id TEXT PRIMARY KEY,
                title TEXT,
                content TEXT,
                doc_len INTEGER
            );
            CREATE TABLE postings (
                term TEXT,
                doc_id TEXT,
                tf INTEGER,
                PRIMARY KEY (term, doc_id)
            );
            CREATE TABLE term_stats (
                term TEXT PRIMARY KEY,
                df INTEGER,
                idf REAL
            );
            CREATE TABLE meta (
                key TEXT PRIMARY KEY,
                value TEXT
            );
            CREATE INDEX idx_postings_term ON postings(term);
            CREATE INDEX idx_postings_doc ON postings(doc_id);
            """
        )

        df_counter: Counter = Counter()
        total_len = 0
        doc_rows = []
        posting_rows = []

        for doc in corpus:
            terms = _tokenize_terms(f"{doc.title} {doc.content}")
            doc_len = max(1, len(terms))
            total_len += doc_len
            doc_rows.append((doc.doc_id, doc.title, doc.content, doc_len))

            tf_counts = Counter(terms)
            for term, tf in tf_counts.items():
                posting_rows.append((term, doc.doc_id, int(tf)))
                df_counter[term] += 1

        n_docs = max(1, len(corpus))
        avg_len = total_len / n_docs
        term_stat_rows = [
            (
                term,
                int(df),
                math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5)),
            )
            for term, df in df_counter.items()
        ]

        cur.executemany("INSERT INTO docs VALUES (?, ?, ?, ?)", doc_rows)
        cur.executemany("INSERT INTO postings VALUES (?, ?, ?)", posting_rows)
        cur.executemany("INSERT INTO term_stats VALUES (?, ?, ?)", term_stat_rows)
        cur.executemany(
            "INSERT INTO meta VALUES (?, ?)",
            [("num_docs", str(len(corpus))), ("avg_doc_len", str(avg_len))],
        )
        conn.commit()

        self._num_docs = len(corpus)
        self._avg_doc_len = avg_len

        return IndexStats(
            engine_name=self.name,
            num_docs=len(corpus),
            index_time_s=time.perf_counter() - t0,
            llm_calls=0,
            extra={
                "loaded_from_cache": False,
                "vectorless": True,
                "unique_terms": len(term_stat_rows),
            },
        )

    def _sqlite_bm25_query(
        self,
        terms: List[str],
        exclude_ids: Set[str],
        top_k: int,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> List[Tuple[CorpusDoc, float]]:
        """Execute pure-SQLite BM25 retrieval over the implicit passage-term hypergraph."""
        if not terms:
            return []
        unique_terms = list(dict.fromkeys(terms))
        conn = self._connect()
        placeholders = ",".join("?" for _ in unique_terms)

        rows = conn.execute(
            f"""
            SELECT p.doc_id, p.tf, t.idf, d.doc_len, d.title, d.content
            FROM postings p
            JOIN term_stats t ON p.term = t.term
            JOIN docs d ON p.doc_id = d.doc_id
            WHERE p.term IN ({placeholders})
            """,
            unique_terms,
        ).fetchall()

        scores: Dict[str, float] = {}
        doc_map: Dict[str, CorpusDoc] = {}
        for r in rows:
            doc_id = r["doc_id"]
            if doc_id in exclude_ids:
                continue
            tf = float(r["tf"])
            idf = float(r["idf"])
            dl = float(r["doc_len"])
            denom = tf + k1 * (1.0 - b + b * (dl / max(1.0, self._avg_doc_len)))
            scores[doc_id] = scores.get(doc_id, 0.0) + idf * (tf * (k1 + 1.0)) / denom
            if doc_id not in doc_map:
                doc_map[doc_id] = CorpusDoc(
                    doc_id=doc_id,
                    title=r["title"],
                    content=r["content"],
                )

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return [(doc_map[did], sc) for did, sc in ranked]

    def _activate_salient_terms(
        self,
        passages: List[RetrievedEvidence],
        used_terms: Set[str],
        max_terms: int,
    ) -> List[str]:
        """Extract highest-IDF unvisited terms from top passages to trigger next hop."""
        if not passages:
            return []
        conn = self._connect()
        doc_ids = [p.doc_id for p in passages]
        placeholders = ",".join("?" for _ in doc_ids)

        rows = conn.execute(
            f"""
            SELECT p.term, SUM(p.tf) AS total_tf, t.idf
            FROM postings p
            JOIN term_stats t ON p.term = t.term
            WHERE p.doc_id IN ({placeholders})
            GROUP BY p.term
            """,
            doc_ids,
        ).fetchall()

        scored_terms = []
        for r in rows:
            term = r["term"]
            if term in used_terms:
                continue
            weight = float(r["idf"]) * math.log1p(float(r["total_tf"]))
            scored_terms.append((term, weight))

        scored_terms.sort(key=lambda x: x[1], reverse=True)
        return [term for term, _ in scored_terms[:max_terms]]

    def query(self, question: str) -> EngineResponse:
        if self._num_docs == 0 and not self._load_meta():
            raise RuntimeError("SAG2Engine must be indexed before querying.")

        t0 = time.perf_counter()
        visited_ids: Set[str] = set()
        used_terms: Set[str] = set()
        accepted_chain: List[RetrievedEvidence] = []
        hop_trace: List[Dict] = []

        # Hop 0: initial lexical retrieval
        query_terms = _tokenize_terms(question)
        used_terms.update(query_terms)
        candidates = self._sqlite_bm25_query(
            query_terms, visited_ids, self.config.initial_top_k
        )

        # Fallback if all tokens filtered out
        if not candidates:
            fallback_terms = [ch for ch in question if ch.strip()]
            candidates = self._sqlite_bm25_query(
                fallback_terms, visited_ids, self.config.initial_top_k
            )

        for hop in range(self.config.max_hops + 1):
            if not candidates:
                break

            for doc, _ in candidates:
                visited_ids.add(doc.doc_id)

            # Build shared-context decision prompt (JEV-style)
            if accepted_chain:
                chain_ctx = "；".join(
                    f"{ev.title}:{ev.content[:120]}" for ev in accepted_chain[:2]
                )
                decision_query = f"{question}\n已发现线索：{chain_ctx}"
            else:
                decision_query = question

            pairs = [
                (decision_query, f"{doc.title}\n{doc.content}") for doc, _ in candidates
            ]
            decision_probs = self.decision_scorer.score(pairs)

            newly_accepted: List[RetrievedEvidence] = []
            scored_candidates = sorted(
                zip(candidates, decision_probs), key=lambda x: x[1], reverse=True
            )

            for (doc, _), prob in scored_candidates:
                if prob >= self.config.decision_threshold or (
                    hop == 0 and not newly_accepted
                ):
                    ev = RetrievedEvidence(
                        doc_id=doc.doc_id,
                        title=doc.title,
                        content=doc.content,
                        score=float(prob),
                        source_doc_ids=[doc.doc_id],
                        hop=hop,
                    )
                    newly_accepted.append(ev)
                    accepted_chain.append(ev)
                    if len(newly_accepted) >= 3:
                        break

            hop_trace.append(
                {
                    "hop": hop,
                    "candidates_scored": len(candidates),
                    "accepted": len(newly_accepted),
                    "top_prob": float(scored_candidates[0][1]) if scored_candidates else 0.0,
                }
            )

            if hop >= self.config.max_hops or not newly_accepted:
                break

            # Activate salient terms from newly accepted passages for next hop
            activated_terms = self._activate_salient_terms(
                newly_accepted, used_terms, self.config.max_activated_terms
            )
            used_terms.update(activated_terms)
            hop_trace[-1]["activated_terms"] = activated_terms
            candidates = self._sqlite_bm25_query(
                activated_terms, visited_ids, self.config.hop_top_k
            )

        # Rank final multi-hop evidence chain by decision probability
        accepted_chain.sort(key=lambda x: x.score, reverse=True)
        final_evidences = accepted_chain[: self.config.final_top_k]

        messages = build_clinical_messages(question, final_evidences)
        llm_resp = self.llm.chat(messages)
        disease, advice = parse_clinical_response(llm_resp.text)

        return EngineResponse(
            engine_name=self.name,
            question=question,
            raw_answer=llm_resp.text,
            predicted_disease=disease,
            predicted_advice=advice,
            evidences=final_evidences,
            latency_s=time.perf_counter() - t0,
            prompt_tokens=llm_resp.prompt_tokens,
            completion_tokens=llm_resp.completion_tokens,
            trace={"hops": hop_trace, "total_visited": len(visited_ids)},
        )

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None
