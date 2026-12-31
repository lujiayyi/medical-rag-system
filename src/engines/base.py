"""Base interfaces and shared clinical generation helpers for all 3 engines."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

from src.data.rjua_loader import CorpusDoc


CLINICAL_SYSTEM_PROMPT = (
    "你是一名三甲医院泌尿外科临床辅助决策助手。"
    "请严格依据提供的参考临床证据回答患者问题，禁止编造证据中未提及的结论。\n"
    "若存在急危重症风险（如急性尿潴留、高热寒战伴肾绞痛、疑似睾丸扭转、大量肉眼血尿休克等），"
    "必须在临床建议中明确提示立即急诊就医。\n"
    "请严格按以下三段格式输出：\n"
    "【初步诊断】<最可能的疾病诊断，多个用顿号隔开>\n"
    "【临床建议】<具体的检查项目、治疗原则及就医注意事项>\n"
    "【依据与分析】<结合参考证据编号如[1][2]进行简明临床推理>"
)


@dataclass
class RetrievedEvidence:
    """Unified evidence item returned by any engine."""

    doc_id: str
    title: str
    content: str
    score: float
    source_doc_ids: List[str] = field(default_factory=list)
    hop: int = 0

    def all_source_ids(self) -> List[str]:
        if self.source_doc_ids:
            return self.source_doc_ids
        return [self.doc_id]


@dataclass
class IndexStats:
    """Cost and latency statistics for offline indexing / compilation."""

    engine_name: str
    num_docs: int
    index_time_s: float
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EngineResponse:
    """Unified query response for fair 3-way benchmarking."""

    engine_name: str
    question: str
    raw_answer: str
    predicted_disease: str
    predicted_advice: str
    evidences: List[RetrievedEvidence]
    latency_s: float
    prompt_tokens: int
    completion_tokens: int
    trace: Dict[str, Any] = field(default_factory=dict)


def build_clinical_messages(
    question: str,
    evidences: List[RetrievedEvidence],
    max_evidence_chars: int = 4500,
) -> List[Dict[str, str]]:
    """Format retrieved passages or wiki pages into a unified grounded prompt."""
    blocks: List[str] = []
    total_chars = 0
    for idx, ev in enumerate(evidences, 1):
        snippet = ev.content.strip()
        if len(snippet) > 1500:
            snippet = snippet[:1500] + "..."
        block = f"[{idx}] ({ev.title})\n{snippet}"
        if total_chars + len(block) > max_evidence_chars and blocks:
            break
        blocks.append(block)
        total_chars += len(block)

    evidence_text = "\n\n".join(blocks) if blocks else "（未检索到直接相关临床参考证据）"
    user_content = (
        f"患者主诉与问题：\n{question}\n\n"
        f"参考临床证据：\n{evidence_text}\n\n"
        "请严格按照【初步诊断】、【临床建议】、【依据与分析】三段格式作答。"
    )
    return [
        {"role": "system", "content": CLINICAL_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def parse_clinical_response(text: str) -> Tuple[str, str]:
    """Extract (predicted_disease, predicted_advice) from structured clinical output."""
    if not text:
        return "", ""

    disease_match = re.search(
        r"【初步诊断】\s*(.*?)(?=\n\s*【|$)", text, flags=re.DOTALL
    )
    advice_match = re.search(
        r"【临床建议】\s*(.*?)(?=\n\s*【|$)", text, flags=re.DOTALL
    )

    disease = disease_match.group(1).strip() if disease_match else ""
    advice = advice_match.group(1).strip() if advice_match else text.strip()
    return disease, advice


class BaseEngine(ABC):
    """Common interface implemented by HybridRAGEngine, LLMWikiEngine, and SAG2Engine."""

    name: str = "base"

    @abstractmethod
    def index(self, corpus: List[CorpusDoc], force_rebuild: bool = False) -> IndexStats:
        """Build or load the engine's knowledge index from the shared corpus."""

    @abstractmethod
    def query(self, question: str) -> EngineResponse:
        """Run retrieval/navigation and generate a grounded clinical answer."""
