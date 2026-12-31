"""Shared local Embedding and Reranker / SAG2 Decision Scorer models."""

from __future__ import annotations

import gc
import math
from abc import ABC, abstractmethod
from typing import List, Optional, Tuple

import numpy as np


class BaseEmbedder(ABC):
    """Abstract text embedding interface."""

    @abstractmethod
    def encode(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """Return L2-normalized float32 embeddings of shape (N, D)."""

    def unload(self) -> None:
        pass


class LocalEmbedder(BaseEmbedder):
    """SentenceTransformer wrapper (default: BAAI/bge-m3)."""

    def __init__(self, model_name: str = "BAAI/bge-m3", device: Optional[str] = None):
        import torch
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = SentenceTransformer(
            model_name,
            device=self.device,
            trust_remote_code=True,
        )

    def encode(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        embs = self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=len(texts) > 64,
        )
        return np.asarray(embs, dtype=np.float32)

    def unload(self) -> None:
        import torch

        self.model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class BaseDecisionScorer(ABC):
    """Abstract pair scorer used both as Hybrid RAG Reranker and SAG2 Decision Model."""

    @abstractmethod
    def score(self, pairs: List[Tuple[str, str]], batch_size: int = 16) -> List[float]:
        """Return relevance/support probabilities in [0, 1] for each (query, passage) pair."""

    def unload(self) -> None:
        pass


class LocalReranker(BaseDecisionScorer):
    """Cross-encoder scorer (default: BAAI/bge-reranker-v2-m3) with sigmoid probabilities."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        device: Optional[str] = None,
        max_length: int = 512,
    ):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_length = max_length

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
        ).to(self.device)
        self.model.eval()

    def score(self, pairs: List[Tuple[str, str]], batch_size: int = 16) -> List[float]:
        import torch

        if not pairs:
            return []

        probs: List[float] = []
        for i in range(0, len(pairs), batch_size):
            batch = pairs[i : i + batch_size]
            enc = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(self.device) for k, v in enc.items()}
            with torch.no_grad():
                logits = self.model(**enc).logits.view(-1).float()
                batch_probs = torch.sigmoid(logits).cpu().tolist()
            probs.extend(float(p) for p in batch_probs)
        return probs

    def unload(self) -> None:
        import torch

        self.model = None
        self.tokenizer = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class MockEmbedder(BaseEmbedder):
    """Deterministic char-ngram hashing embedder for CPU unit tests."""

    def __init__(self, dim: int = 64):
        self.dim = dim

    def encode(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        mat = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for ch in text:
                if ch.strip():
                    mat[row, ord(ch) % self.dim] += 1.0
            norm = np.linalg.norm(mat[row])
            if norm > 0:
                mat[row] /= norm
        return mat


class MockDecisionScorer(BaseDecisionScorer):
    """Character-overlap scorer in [0, 1] for CPU unit tests."""

    def score(self, pairs: List[Tuple[str, str]], batch_size: int = 16) -> List[float]:
        scores: List[float] = []
        for q, doc in pairs:
            q_chars = {c for c in q if c.strip()}
            d_chars = {c for c in doc if c.strip()}
            if not q_chars or not d_chars:
                scores.append(0.0)
                continue
            overlap = len(q_chars & d_chars) / math.sqrt(len(q_chars) * len(d_chars))
            scores.append(min(1.0, max(0.0, float(overlap))))
        return scores
