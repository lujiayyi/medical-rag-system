"""Unified clinical & retrieval evaluation metrics for RJUA-QA."""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Sequence

import jieba

from src.data.rjua_loader import RJUASample, parse_diseases
from src.engines.base import EngineResponse, IndexStats


def _tokenize_zh_eval(text: str) -> List[str]:
    return [t.strip().lower() for t in jieba.lcut(text or "") if t.strip()]


def _lcs_length(seq_a: Sequence[str], seq_b: Sequence[str]) -> int:
    """Space-optimized LCS length for ROUGE-L."""
    if not seq_a or not seq_b:
        return 0
    if len(seq_a) < len(seq_b):
        seq_a, seq_b = seq_b, seq_a
    prev = [0] * (len(seq_b) + 1)
    for a in seq_a:
        curr = [0] * (len(seq_b) + 1)
        for j, b in enumerate(seq_b, 1):
            if a == b:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = prev[j] if prev[j] >= curr[j - 1] else curr[j - 1]
        prev = curr
    return prev[-1]


def rouge_l_f1(pred: str, ref: str) -> float:
    """Character-level ROUGE-L F1 (standard for Chinese clinical QA)."""
    a = [c for c in (pred or "") if not c.isspace()]
    b = [c for c in (ref or "") if not c.isspace()]
    if not a or not b:
        return 0.0
    # Bound sequence length for fast evaluation on long answers
    a = a[:800]
    b = b[:800]
    lcs = _lcs_length(a, b)
    if lcs == 0:
        return 0.0
    prec = lcs / len(a)
    rec = lcs / len(b)
    return 2.0 * prec * rec / (prec + rec)


def token_f1(pred: str, ref: str) -> float:
    """Jieba-tokenized bag-of-words F1."""
    p_toks = _tokenize_zh_eval(pred)
    r_toks = _tokenize_zh_eval(ref)
    if not p_toks or not r_toks:
        return 0.0
    common = Counter(p_toks) & Counter(r_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    prec = num_same / len(p_toks)
    rec = num_same / len(r_toks)
    return 2.0 * prec * rec / (prec + rec)


def disease_metrics(pred_disease: str, gold_disease: str) -> Dict[str, float]:
    """Compute disease-level soft Hit and F1 against RJUA-QA `Disease` labels."""
    gold_list = parse_diseases(gold_disease)
    pred_list = parse_diseases(pred_disease)
    if not gold_list:
        return {"disease_hit": 0.0, "disease_f1": 0.0}
    if not pred_list:
        return {"disease_hit": 0.0, "disease_f1": 0.0}

    def _matches(a: str, b: str) -> bool:
        return a == b or (len(a) >= 2 and a in b) or (len(b) >= 2 and b in a)

    matched_gold = sum(
        1 for g in gold_list if any(_matches(p, g) for p in pred_list)
    )
    matched_pred = sum(
        1 for p in pred_list if any(_matches(p, g) for g in gold_list)
    )

    hit = 1.0 if matched_gold > 0 else 0.0
    prec = matched_pred / len(pred_list)
    rec = matched_gold / len(gold_list)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {"disease_hit": hit, "disease_f1": f1}


def retrieval_metrics(
    response: EngineResponse, gold_doc_ids: List[str]
) -> Dict[str, float]:
    """Compute Context Recall@K and MRR using unified provenance source_doc_ids."""
    if not gold_doc_ids:
        return {"context_recall": 0.0, "context_mrr": 0.0}

    gold_set = set(gold_doc_ids)
    retrieved_union = set()
    first_hit_rank = 0

    for rank, ev in enumerate(response.evidences, 1):
        ev_sources = set(ev.all_source_ids())
        retrieved_union.update(ev_sources)
        if first_hit_rank == 0 and (ev_sources & gold_set):
            first_hit_rank = rank

    recall = len(retrieved_union & gold_set) / len(gold_set)
    mrr = (1.0 / first_hit_rank) if first_hit_rank > 0 else 0.0
    return {"context_recall": recall, "context_mrr": mrr}


def evaluate_sample(sample: RJUASample, response: EngineResponse) -> Dict[str, float]:
    """Evaluate a single RJUA-QA sample prediction."""
    d_scores = disease_metrics(response.predicted_disease, sample.disease)
    r_scores = retrieval_metrics(response, sample.gold_doc_ids)
    adv_f1 = token_f1(response.predicted_advice, sample.advice)
    adv_rl = rouge_l_f1(response.predicted_advice, sample.advice)
    ans_rl = rouge_l_f1(response.raw_answer, sample.answer)

    return {
        "disease_hit": d_scores["disease_hit"],
        "disease_f1": d_scores["disease_f1"],
        "advice_token_f1": adv_f1,
        "advice_rouge_l": adv_rl,
        "answer_rouge_l": ans_rl,
        "context_recall": r_scores["context_recall"],
        "context_mrr": r_scores["context_mrr"],
        "latency_s": response.latency_s,
        "prompt_tokens": float(response.prompt_tokens),
        "completion_tokens": float(response.completion_tokens),
    }


def aggregate_engine_results(
    engine_name: str,
    sample_metrics: List[Dict[str, float]],
    index_stats: IndexStats,
) -> Dict[str, float | int | str]:
    """Aggregate per-sample metrics + offline indexing cost into one summary row."""
    n = max(1, len(sample_metrics))

    def _avg(key: str) -> float:
        return sum(m.get(key, 0.0) for m in sample_metrics) / n

    return {
        "engine": engine_name,
        "samples": len(sample_metrics),
        "disease_hit": round(_avg("disease_hit"), 4),
        "disease_f1": round(_avg("disease_f1"), 4),
        "advice_token_f1": round(_avg("advice_token_f1"), 4),
        "advice_rouge_l": round(_avg("advice_rouge_l"), 4),
        "answer_rouge_l": round(_avg("answer_rouge_l"), 4),
        "context_recall": round(_avg("context_recall"), 4),
        "context_mrr": round(_avg("context_mrr"), 4),
        "avg_latency_s": round(_avg("latency_s"), 3),
        "avg_prompt_tokens": round(_avg("prompt_tokens"), 1),
        "avg_completion_tokens": round(_avg("completion_tokens"), 1),
        "index_time_s": round(index_stats.index_time_s, 2),
        "index_llm_calls": index_stats.llm_calls,
    }
