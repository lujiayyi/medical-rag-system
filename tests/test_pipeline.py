"""End-to-end tests for RJUA-QA loader, Hybrid RAG, LLM Wiki, SAG2, and Evaluator."""

from __future__ import annotations

import json
from pathlib import Path

from src.config import BenchmarkConfig
from src.data.rjua_loader import build_unified_corpus, load_rjua_splits
from src.engines import HybridRAGEngine, LLMWikiEngine, SAG2Engine
from src.evaluation.benchmark import run_benchmark
from src.models.llm import MockLLM
from src.models.retrievers_models import MockDecisionScorer, MockEmbedder


SYNTHETIC_RJUA = [
    {
        "id": "u001",
        "Question": "男性35岁，突发右侧腰腹部绞痛向会阴部放射，伴肉眼血尿2小时，可能是什么病？怎么办？",
        "Context": "肾结石及输尿管结石典型表现为突发单侧腰腹部剧烈绞痛，可向腹股沟及会阴部放射，常伴镜下或肉眼血尿。首选泌尿系超声或非增强CT明确结石大小与位置，小于6mm可多饮水保守排石，伴高热梗阻需急诊解除梗阻。",
        "Answer": "考虑肾结石或输尿管结石，建议行泌尿系B超及尿常规检查，必要时行CT平扫。",
        "Disease": "肾结石、输尿管结石",
        "Advice": "行泌尿系B超、非增强CT及尿常规检查；小于6mm可多饮水保守排石。",
    },
    {
        "id": "u002",
        "Question": "老年男性68岁，夜尿增多4次/晚，排尿等待、尿线变细2年，需要做什么检查？",
        "Context": "良性前列腺增生（BPH）好发于老年男性，主要表现为尿频、夜尿增多、排尿等待、尿线变细及排尿不尽感。建议检查前列腺超声、残余尿量测定、尿流率及血清PSA以排除前列腺癌。药物治疗常用α受体阻滞剂坦索罗辛及5α还原酶抑制剂非那雄胺。",
        "Answer": "高度考虑前列腺增生，建议完善前列腺超声、残余尿及PSA检查。",
        "Disease": "前列腺增生",
        "Advice": "完善前列腺超声、残余尿测定、尿流率及血清PSA检查，可予坦索罗辛等药物治疗。",
    },
    {
        "id": "u003",
        "Question": "女性28岁，尿频、尿急、尿痛伴下腹坠胀1天，无发热，如何处理？",
        "Context": "急性单纯性尿路感染（急性膀胱炎）多见于育龄女性，表现为尿频、尿急、尿痛等膀胱刺激征，通常无明显发热和腰痛。建议行尿常规及尿培养检查，多饮水勤排尿，规范使用磷霉素氨丁三醇或呋喃妥因等敏感抗生素短程治疗。",
        "Answer": "考虑急性尿路感染，建议查尿常规并多饮水，规范抗感染治疗。",
        "Disease": "尿路感染",
        "Advice": "行尿常规及尿培养检查，多饮水，规范使用敏感抗生素。",
    },
    {
        "id": "u004",
        "Question": "62岁男性无痛性全程肉眼血尿1周，吸烟史30年，需要警惕什么？",
        "Context": "无痛性间歇性肉眼血尿是膀胱癌最常见且最具警示性的首发症状，长期吸烟是重要高危因素。必须尽快行泌尿系超声、尿脱落细胞学及膀胱镜检查并取活检明确病理诊断。",
        "Answer": "高度警惕膀胱癌，需尽快行泌尿系超声及膀胱镜检查明确诊断。",
        "Disease": "膀胱癌",
        "Advice": "尽快行泌尿系超声、尿脱落细胞学及膀胱镜活检明确诊断。",
    },
]


def _write_synthetic_rjua(rjua_dir: Path) -> None:
    rjua_dir.mkdir(parents=True, exist_ok=True)
    for split in ("RJUA_train.json", "RJUA_test.json"):
        with (rjua_dir / split).open("w", encoding="utf-8") as f:
            for item in SYNTHETIC_RJUA:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")


def test_loader_and_unified_corpus(tmp_path: Path) -> None:
    rjua_dir = tmp_path / "rjua"
    _write_synthetic_rjua(rjua_dir)

    splits = load_rjua_splits(rjua_dir)
    assert len(splits["train"]) == 4
    assert len(splits["test"]) == 4

    corpus_file = tmp_path / "corpus.jsonl"
    corpus, splits = build_unified_corpus(splits, output_file=corpus_file)
    # Identical contexts across train & test must be deduplicated
    assert len(corpus) == 4
    assert corpus_file.exists()
    for sample in splits["test"]:
        assert len(sample.gold_doc_ids) == 1


def test_three_engines_and_benchmark_pipeline(tmp_path: Path) -> None:
    cfg = BenchmarkConfig.with_base_dir(tmp_path)
    _write_synthetic_rjua(cfg.paths.rjua_dir)

    # First run: builds all 3 indexes & evaluates 4 samples
    df = run_benchmark(
        config=cfg,
        engine_names=["hybrid_rag", "llm_wiki", "sag2"],
        limit=4,
        use_mock=True,
        force_rebuild_index=True,
        resume=False,
    )

    assert set(df["engine"]) == {"hybrid_rag", "llm_wiki", "sag2"}
    assert (cfg.paths.results_dir / "summary.csv").exists()
    assert (cfg.paths.results_dir / "summary.md").exists()

    # Verify SAG2 had zero LLM calls during indexing
    sag2_row = df[df["engine"] == "sag2"].iloc[0]
    assert sag2_row["index_llm_calls"] == 0
    assert cfg.paths.sag2_db_path.exists()

    # Verify LLM Wiki generated index.md, diseases/, sources/, log.md
    assert (cfg.paths.wiki_dir / "index.md").exists()
    assert (cfg.paths.wiki_dir / "log.md").exists()
    assert len(list((cfg.paths.wiki_dir / "diseases").glob("*.md"))) >= 1
    assert len(list((cfg.paths.wiki_dir / "sources").glob("*.md"))) == 4

    # Second run with resume=True should reuse cached indexes & checkpoints cleanly
    df_resumed = run_benchmark(
        config=cfg,
        engine_names=["hybrid_rag", "llm_wiki", "sag2"],
        limit=4,
        use_mock=True,
        force_rebuild_index=False,
        resume=True,
    )
    assert len(df_resumed) == 3
    assert df_resumed[df_resumed["engine"] == "llm_wiki"].iloc[0]["index_llm_calls"] == 0


def test_sag2_multihop_trace(tmp_path: Path) -> None:
    rjua_dir = tmp_path / "rjua"
    _write_synthetic_rjua(rjua_dir)
    splits = load_rjua_splits(rjua_dir)
    corpus, _ = build_unified_corpus(splits)

    sag2 = SAG2Engine(
        llm=MockLLM(),
        decision_scorer=MockDecisionScorer(),
        db_path=tmp_path / "sag2.db",
    )
    stats = sag2.index(corpus)
    assert stats.llm_calls == 0
    assert stats.extra["vectorless"] is True

    resp = sag2.query("腰腹部绞痛伴肉眼血尿是什么病？")
    assert resp.predicted_disease
    assert len(resp.evidences) >= 1
    assert len(resp.trace["hops"]) >= 1
    sag2.close()
