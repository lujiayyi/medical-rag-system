"""Unified 3-engine benchmark runner with checkpoint/resume for Google Colab."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import pandas as pd
from tqdm import tqdm

from src.config import BenchmarkConfig
from src.data.rjua_loader import (
    CorpusDoc,
    RJUASample,
    build_unified_corpus,
    download_rjua_qa,
    load_rjua_splits,
)
from src.engines import (
    BaseEngine,
    EngineResponse,
    HybridRAGEngine,
    IndexStats,
    LLMWikiEngine,
    RetrievedEvidence,
    SAG2Engine,
)
from src.evaluation.metrics import aggregate_engine_results, evaluate_sample
from src.models.llm import BaseLLM, LocalQwenLLM, MockLLM
from src.models.retrievers_models import (
    BaseDecisionScorer,
    BaseEmbedder,
    LocalEmbedder,
    LocalReranker,
    MockDecisionScorer,
    MockEmbedder,
)


def _load_checkpoint(pred_file: Path) -> Dict[str, Dict]:
    done: Dict[str, Dict] = {}
    if not pred_file.exists():
        return done
    with pred_file.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                done[str(rec["id"])] = rec
    return done


def run_engine_evaluation(
    engine: BaseEngine,
    corpus: List[CorpusDoc],
    test_samples: List[RJUASample],
    results_dir: Path,
    force_rebuild_index: bool = False,
    resume: bool = True,
) -> Dict[str, float | int | str]:
    """Index a single engine and evaluate it on test_samples with per-sample resume."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[{engine.name}] Building / loading index on {len(corpus)} clinical docs...")
    index_stats: IndexStats = engine.index(corpus, force_rebuild=force_rebuild_index)
    print(
        f"[{engine.name}] Index ready in {index_stats.index_time_s:.2f}s "
        f"(llm_calls={index_stats.llm_calls}, extra={index_stats.extra})"
    )

    pred_file = results_dir / f"{engine.name}_predictions.jsonl"
    existing = _load_checkpoint(pred_file) if resume else {}
    if not resume and pred_file.exists():
        pred_file.unlink()

    all_metrics: List[Dict[str, float]] = []
    with pred_file.open("a", encoding="utf-8") as out_f:
        for sample in tqdm(test_samples, desc=f"Eval {engine.name}"):
            if sample.id in existing:
                all_metrics.append(existing[sample.id]["metrics"])
                continue

            resp: EngineResponse = engine.query(sample.question)
            metrics = evaluate_sample(sample, resp)
            all_metrics.append(metrics)

            record = {
                "id": sample.id,
                "question": sample.question,
                "gold_disease": sample.disease,
                "pred_disease": resp.predicted_disease,
                "gold_advice": sample.advice,
                "pred_advice": resp.predicted_advice,
                "raw_answer": resp.raw_answer,
                "gold_doc_ids": sample.gold_doc_ids,
                "retrieved_evidences": [asdict(e) for e in resp.evidences],
                "trace": resp.trace,
                "metrics": metrics,
            }
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            out_f.flush()

    return aggregate_engine_results(engine.name, all_metrics, index_stats)


def save_comparison_artifacts(
    summary_rows: List[Dict], results_dir: Path
) -> pd.DataFrame:
    """Save CSV, Markdown summary table, and comparison bar chart."""
    results_dir = Path(results_dir)
    df = pd.DataFrame(summary_rows)
    df.to_csv(results_dir / "summary.csv", index=False)

    md_lines = [
        "# RJUA-QA 三范式对比评测结果\n",
        df.to_markdown(index=False) if hasattr(df, "to_markdown") else df.to_string(index=False),
        "",
    ]
    (results_dir / "summary.md").write_text("\n".join(md_lines), encoding="utf-8")

    try:
        import matplotlib.pyplot as plt

        metrics_to_plot = [
            "disease_f1",
            "advice_token_f1",
            "context_recall",
            "context_mrr",
        ]
        plot_df = df.set_index("engine")[metrics_to_plot]
        ax = plot_df.plot(kind="bar", figsize=(9, 4.5), ylim=(0, 1.05), rot=0)
        ax.set_title("RJUA-QA: Hybrid RAG vs LLM Wiki vs SAG2")
        ax.set_ylabel("Score")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        plt.tight_layout()
        plt.savefig(results_dir / "comparison.png", dpi=160)
        plt.close()
    except Exception:
        pass

    return df


def run_benchmark(
    config: BenchmarkConfig,
    engine_names: Sequence[str] = ("hybrid_rag", "llm_wiki", "sag2"),
    limit: Optional[int] = None,
    use_mock: bool = False,
    force_rebuild_index: bool = False,
    resume: bool = True,
) -> pd.DataFrame:
    """End-to-end 3-way benchmark runner."""
    config.paths.ensure_dirs()

    if not use_mock:
        download_rjua_qa(config.paths.rjua_dir)

    splits = load_rjua_splits(config.paths.rjua_dir)
    corpus, splits = build_unified_corpus(splits, output_file=config.paths.corpus_file)

    test_samples = splits.get("test") or splits.get("valid") or splits.get("train") or []
    if limit is not None:
        test_samples = test_samples[:limit]

    if not corpus or not test_samples:
        raise RuntimeError(
            f"No RJUA-QA data found in {config.paths.rjua_dir}. "
            "Check download or provide local train/test jsonl files."
        )

    # Shared models across all engines (control variable = identical backbone LLM)
    llm: BaseLLM = MockLLM() if use_mock else LocalQwenLLM(config.models)
    embedder: Optional[BaseEmbedder] = None
    scorer: Optional[BaseDecisionScorer] = None

    if "hybrid_rag" in engine_names:
        embedder = (
            MockEmbedder()
            if use_mock
            else LocalEmbedder(config.models.embedding_model_name, config.models.device)
        )
    if "hybrid_rag" in engine_names or "sag2" in engine_names:
        scorer = (
            MockDecisionScorer()
            if use_mock
            else LocalReranker(config.models.reranker_model_name, config.models.device)
        )

    summary_rows: List[Dict] = []
    for name in engine_names:
        if name == "hybrid_rag":
            engine: BaseEngine = HybridRAGEngine(
                llm=llm,
                embedder=embedder,
                reranker=scorer,
                index_dir=config.paths.hybrid_index_dir,
                config=config.hybrid,
            )
        elif name == "llm_wiki":
            engine = LLMWikiEngine(
                llm=llm,
                wiki_dir=config.paths.wiki_dir,
                config=config.wiki,
            )
        elif name == "sag2":
            engine = SAG2Engine(
                llm=llm,
                decision_scorer=scorer,
                db_path=config.paths.sag2_db_path,
                config=config.sag2,
            )
        else:
            raise ValueError(f"Unknown engine: {name}")

        row = run_engine_evaluation(
            engine=engine,
            corpus=corpus,
            test_samples=test_samples,
            results_dir=config.paths.results_dir,
            force_rebuild_index=force_rebuild_index,
            resume=resume,
        )
        summary_rows.append(row)
        if hasattr(engine, "close"):
            engine.close()

    return save_comparison_artifacts(summary_rows, config.paths.results_dir)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="RJUA-QA 3-Way Benchmark: Hybrid RAG vs LLM Wiki vs SAG2"
    )
    parser.add_argument(
        "--engines",
        nargs="+",
        default=["hybrid_rag", "llm_wiki", "sag2"],
        choices=["hybrid_rag", "llm_wiki", "sag2"],
    )
    parser.add_argument("--base-dir", type=str, default=".", help="Workspace or Google Drive dir")
    parser.add_argument("--limit", type=int, default=50, help="Number of test samples to evaluate")
    parser.add_argument("--wiki-max-batches", type=int, default=None, help="Cap Wiki compile batches")
    parser.add_argument("--llm-model", type=str, default="Qwen/Qwen3-8B")
    parser.add_argument("--enable-thinking", action="store_true", help="Enable Qwen3/3.5 thinking mode")
    parser.add_argument("--force-rebuild", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--mock", action="store_true", help="Run with mock models on CPU")
    args = parser.parse_args()

    cfg = BenchmarkConfig.with_base_dir(args.base_dir)
    cfg.models.llm_model_name = args.llm_model
    cfg.models.enable_thinking = args.enable_thinking
    cfg.wiki.max_compile_batches = args.wiki_max_batches

    df = run_benchmark(
        config=cfg,
        engine_names=args.engines,
        limit=args.limit,
        use_mock=args.mock,
        force_rebuild_index=args.force_rebuild,
        resume=not args.no_resume,
    )
    print("\n=== Benchmark Summary ===")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
