"""Engine 1: Classic Hybrid RAG (Dense FAISS + BM25 + RRF + Cross-Encoder Rerank)."""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import jieba
import numpy as np
from rank_bm25 import BM25Okapi

from src.config import HybridRAGConfig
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
from src.models.retrievers_models import BaseDecisionScorer, BaseEmbedder


def _tokenize_zh(text: str) -> List[str]:
    return [tok.strip().lower() for tok in jieba.lcut(text) if len(tok.strip()) > 1]


class HybridRAGEngine(BaseEngine):
    """Modernized Classic Hybrid RAG baseline using Dense + BM25 + RRF + Reranker."""

    name = "hybrid_rag"

    def __init__(
        self,
        llm: BaseLLM,
        embedder: BaseEmbedder,
        reranker: BaseDecisionScorer,
        index_dir: Path,
        config: Optional[HybridRAGConfig] = None,
    ):
        self.llm = llm
        self.embedder = embedder
        self.reranker = reranker
        self.index_dir = Path(index_dir)
        self.config = config or HybridRAGConfig()

        self.docs: List[CorpusDoc] = []
        self.embeddings: Optional[np.ndarray] = None
        self.faiss_index = None
        self.bm25: Optional[BM25Okapi] = None

    def _build_vector_backend(self, embeddings: np.ndarray) -> None:
        self.embeddings = embeddings
        try:
            import faiss

            dim = embeddings.shape[1]
            idx = faiss.IndexFlatIP(dim)
            idx.add(embeddings)
            self.faiss_index = idx
        except ImportError:
            self.faiss_index = None

    def _build_bm25(self, docs: List[CorpusDoc]) -> None:
        tokenized = [_tokenize_zh(f"{d.title} {d.content}") for d in docs]
        self.bm25 = BM25Okapi(tokenized)

    def index(self, corpus: List[CorpusDoc], force_rebuild: bool = False) -> IndexStats:
        t0 = time.perf_counter()
        self.index_dir.mkdir(parents=True, exist_ok=True)
        meta_path = self.index_dir / "docs.jsonl"
        emb_path = self.index_dir / "embeddings.npy"

        if not force_rebuild and meta_path.exists() and emb_path.exists():
            loaded_docs: List[CorpusDoc] = []
            with meta_path.open("r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        loaded_docs.append(CorpusDoc(**json.loads(line)))
            if len(loaded_docs) == len(corpus):
                embs = np.load(emb_path)
                self.docs = loaded_docs
                self._build_vector_backend(embs)
                self._build_bm25(self.docs)
                return IndexStats(
                    engine_name=self.name,
                    num_docs=len(self.docs),
                    index_time_s=time.perf_counter() - t0,
                    extra={"loaded_from_cache": True},
                )

        self.docs = list(corpus)
        texts = [f"{d.title}\n{d.content}" for d in self.docs]
        embs = self.embedder.encode(texts)
        self._build_vector_backend(embs)
        self._build_bm25(self.docs)

        # Persist to disk (Colab Drive friendly)
        np.save(emb_path, embs)
        with meta_path.open("w", encoding="utf-8") as f:
            for d in self.docs:
                f.write(json.dumps(asdict(d), ensure_ascii=False) + "\n")

        return IndexStats(
            engine_name=self.name,
            num_docs=len(self.docs),
            index_time_s=time.perf_counter() - t0,
            extra={"loaded_from_cache": False, "embedding_dim": int(embs.shape[1])},
        )

    def _dense_search(self, query: str, top_k: int) -> List[Tuple[int, float]]:
        q_emb = self.embedder.encode([query])
        k = min(top_k, len(self.docs))
        if self.faiss_index is not None:
            scores, indices = self.faiss_index.search(q_emb, k)
            return [
                (int(idx), float(sc))
                for idx, sc in zip(indices[0], scores[0])
                if idx >= 0
            ]
        # Numpy fallback when faiss is unavailable
        sims = (self.embeddings @ q_emb[0]).astype(np.float32)
        top_idx = np.argsort(-sims)[:k]
        return [(int(i), float(sims[i])) for i in top_idx]

    def _bm25_search(self, query: str, top_k: int) -> List[Tuple[int, float]]:
        tokens = _tokenize_zh(query)
        if not tokens or self.bm25 is None:
            return []
        scores = self.bm25.get_scores(tokens)
        k = min(top_k, len(self.docs))
        top_idx = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in top_idx if scores[i] > 0]

    def _rrf_fuse(
        self,
        dense_hits: List[Tuple[int, float]],
        bm25_hits: List[Tuple[int, float]],
    ) -> List[Tuple[int, float]]:
        rrf_scores: Dict[int, float] = {}
        k = self.config.rrf_k
        for rank, (doc_idx, _) in enumerate(dense_hits, 1):
            rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0.0) + 1.0 / (k + rank)
        for rank, (doc_idx, _) in enumerate(bm25_hits, 1):
            rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0.0) + 1.0 / (k + rank)
        return sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)

    def query(self, question: str) -> EngineResponse:
        if not self.docs:
            raise RuntimeError("HybridRAGEngine must be indexed before querying.")

        t0 = time.perf_counter()
        dense_hits = self._dense_search(question, self.config.dense_top_k)
        bm25_hits = self._bm25_search(question, self.config.bm25_top_k)
        fused = self._rrf_fuse(dense_hits, bm25_hits)[: self.config.rerank_top_k]

        candidate_docs = [self.docs[idx] for idx, _ in fused]
        pairs = [(question, f"{d.title}\n{d.content}") for d in candidate_docs]
        rerank_scores = self.reranker.score(pairs)

        ranked = sorted(
            zip(candidate_docs, rerank_scores), key=lambda x: x[1], reverse=True
        )[: self.config.final_top_k]

        evidences = [
            RetrievedEvidence(
                doc_id=doc.doc_id,
                title=doc.title,
                content=doc.content,
                score=float(sc),
                source_doc_ids=[doc.doc_id],
            )
            for doc, sc in ranked
        ]

        messages = build_clinical_messages(question, evidences)
        llm_resp = self.llm.chat(messages)
        disease, advice = parse_clinical_response(llm_resp.text)

        return EngineResponse(
            engine_name=self.name,
            question=question,
            raw_answer=llm_resp.text,
            predicted_disease=disease,
            predicted_advice=advice,
            evidences=evidences,
            latency_s=time.perf_counter() - t0,
            prompt_tokens=llm_resp.prompt_tokens,
            completion_tokens=llm_resp.completion_tokens,
            trace={
                "dense_hits": len(dense_hits),
                "bm25_hits": len(bm25_hits),
                "reranked_candidates": len(candidate_docs),
            },
        )
