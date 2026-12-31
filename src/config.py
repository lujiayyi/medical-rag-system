"""Central configuration for Medical RAG v2 (Colab GPU first)."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class ModelConfig:
    """Local HuggingFace model settings tuned for Google Colab T4 (16GB VRAM)."""

    llm_model_name: str = "Qwen/Qwen3-8B"
    load_in_4bit: bool = True
    enable_thinking: bool = False  # Qwen3/3.5 hybrid-thinking switch (False = fast & structured)
    embedding_model_name: str = "BAAI/bge-m3"
    reranker_model_name: str = "BAAI/bge-reranker-v2-m3"
    device: Optional[str] = None  # None -> auto-detect cuda / mps / cpu
    max_new_tokens: int = 512
    temperature: float = 0.2
    top_p: float = 0.9


@dataclass
class PathConfig:
    """Filesystem paths (can be pointed to Google Drive in Colab)."""

    work_dir: Path = field(default_factory=lambda: Path("./artifacts"))
    rjua_dir: Path = field(default_factory=lambda: Path("./data/rjua_qa"))
    corpus_file: Path = field(default_factory=lambda: Path("./data/corpus/rjua_corpus.jsonl"))
    hybrid_index_dir: Path = field(default_factory=lambda: Path("./artifacts/hybrid_index"))
    wiki_dir: Path = field(default_factory=lambda: Path("./artifacts/wiki"))
    sag2_db_path: Path = field(default_factory=lambda: Path("./artifacts/sag2_index.db"))
    results_dir: Path = field(default_factory=lambda: Path("./results"))

    def ensure_dirs(self) -> None:
        for p in [
            self.work_dir,
            self.rjua_dir,
            self.corpus_file.parent,
            self.hybrid_index_dir,
            self.wiki_dir,
            self.sag2_db_path.parent,
            self.results_dir,
        ]:
            p.mkdir(parents=True, exist_ok=True)


@dataclass
class HybridRAGConfig:
    """Engine 1: Classic Hybrid RAG (Dense + BM25 + RRF + Reranker)."""

    dense_top_k: int = 20
    bm25_top_k: int = 20
    rrf_k: int = 60
    rerank_top_k: int = 15
    final_top_k: int = 5


@dataclass
class LLMWikiConfig:
    """Engine 2: Karpathy-style LLM Wiki (compiled Markdown knowledge base)."""

    docs_per_compile_batch: int = 6
    max_wiki_pages_per_query: int = 3
    follow_wikilinks: bool = True
    max_linked_pages: int = 2
    max_compile_batches: Optional[int] = None  # Set small number for quick Colab smoke tests


@dataclass
class SAG2Config:
    """Engine 3: SAG2 (embedding-free SQLite lexical hypergraph + decision multi-hop)."""

    initial_top_k: int = 15
    hop_top_k: int = 10
    max_hops: int = 2
    decision_threshold: float = 0.25
    max_activated_terms: int = 8
    final_top_k: int = 5


@dataclass
class BenchmarkConfig:
    """Top-level configuration container."""

    models: ModelConfig = field(default_factory=ModelConfig)
    paths: PathConfig = field(default_factory=PathConfig)
    hybrid: HybridRAGConfig = field(default_factory=HybridRAGConfig)
    wiki: LLMWikiConfig = field(default_factory=LLMWikiConfig)
    sag2: SAG2Config = field(default_factory=SAG2Config)

    @classmethod
    def with_base_dir(cls, base_dir: str | Path) -> "BenchmarkConfig":
        """Create a config storing all data/artifacts/results under base_dir (e.g. Google Drive)."""
        root = Path(base_dir)
        cfg = cls()
        cfg.paths = PathConfig(
            work_dir=root / "artifacts",
            rjua_dir=root / "data" / "rjua_qa",
            corpus_file=root / "data" / "corpus" / "rjua_corpus.jsonl",
            hybrid_index_dir=root / "artifacts" / "hybrid_index",
            wiki_dir=root / "artifacts" / "wiki",
            sag2_db_path=root / "artifacts" / "sag2_index.db",
            results_dir=root / "results",
        )
        return cfg
