"""Engine 2: Karpathy-style LLM Wiki (compiled persistent Markdown knowledge base)."""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import jieba

from src.config import LLMWikiConfig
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


WIKI_COMPILER_SYSTEM_PROMPT = (
    "你是一名泌尿外科医学知识库 Wiki 架构师。请将输入的原始临床文献编译、整合为结构化的 Markdown 词条页。\n"
    "要求：\n"
    "1. 使用清晰的二级标题：## 临床表现、## 诊断与鉴别、## 检查与治疗建议、## 关联词条。\n"
    "2. 完整保留关键检验数值、手术指征、用药与急诊预警，不要遗漏临床要点。\n"
    "3. 在 ## 关联词条 中使用 [[疾病或症状名称]] 形式的双向链接，方便跨词条导航。\n"
    "4. 如果提供了已有 Wiki 页面内容，请做增量融合更新，保留原有有效知识并补充新信息。"
)


def _slugify(topic: str) -> str:
    cleaned = re.sub(r"[^\w\u4e00-\u9fff]+", "_", topic.strip()).strip("_")
    if not cleaned:
        cleaned = "urology_topic"
    digest = hashlib.md5(topic.encode("utf-8")).hexdigest()[:6]
    return f"{cleaned[:32]}_{digest}"


def _extract_wikilinks(markdown_text: str) -> List[str]:
    return [m.strip() for m in re.findall(r"\[\[([^\[\]]+)\]\]", markdown_text) if m.strip()]


def _format_wiki_page(
    title: str,
    source_doc_ids: List[str],
    body_markdown: str,
    summary: str,
) -> str:
    frontmatter = {
        "title": title,
        "summary": summary,
        "source_doc_ids": source_doc_ids,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    header = "---\n" + json.dumps(frontmatter, ensure_ascii=False, indent=2) + "\n---\n\n"
    return header + f"# {title}\n\n" + body_markdown.strip() + "\n"


def _parse_wiki_page(page_path: Path) -> Tuple[Dict, str]:
    raw = page_path.read_text(encoding="utf-8")
    m = re.match(r"^---\n(.*?)\n---\n(.*)$", raw, flags=re.DOTALL)
    if not m:
        return {"title": page_path.stem, "summary": "", "source_doc_ids": []}, raw
    meta = json.loads(m.group(1))
    body = m.group(2).strip()
    return meta, body


class LLMWikiEngine(BaseEngine):
    """Karpathy-style LLM Wiki: compile raw sources once into interlinked Markdown pages."""

    name = "llm_wiki"

    def __init__(
        self,
        llm: BaseLLM,
        wiki_dir: Path,
        config: Optional[LLMWikiConfig] = None,
    ):
        self.llm = llm
        self.wiki_dir = Path(wiki_dir)
        self.config = config or LLMWikiConfig()

        self.pages_meta: Dict[str, Dict] = {}  # rel_path -> metadata
        self.title_to_rel: Dict[str, str] = {}

    def _ensure_layout(self) -> None:
        (self.wiki_dir / "diseases").mkdir(parents=True, exist_ok=True)
        (self.wiki_dir / "sources").mkdir(parents=True, exist_ok=True)

    def _load_existing_pages(self) -> None:
        self.pages_meta = {}
        self.title_to_rel = {}
        diseases_dir = self.wiki_dir / "diseases"
        if not diseases_dir.exists():
            return
        for md_file in sorted(diseases_dir.glob("*.md")):
            rel = f"diseases/{md_file.name}"
            meta, _ = _parse_wiki_page(md_file)
            self.pages_meta[rel] = meta
            if meta.get("title"):
                self.title_to_rel[meta["title"]] = rel

    def _write_index_md(self) -> None:
        lines = [
            "# 泌尿外科临床 LLM Wiki 目录\n",
            "本目录由 LLM 从 RJUA-QA 原始临床证据编译维护，查询时优先读取本目录进行路由导航。\n",
        ]
        for rel, meta in sorted(self.pages_meta.items(), key=lambda x: x[1].get("title", "")):
            title = meta.get("title", rel)
            summary = meta.get("summary", "").replace("\n", " ")[:120]
            n_src = len(meta.get("source_doc_ids", []))
            lines.append(f"- [{title}]({rel}) ({n_src}篇证据): {summary}")
        (self.wiki_dir / "index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _append_log(self, message: str) -> None:
        log_path = self.wiki_dir / "log.md"
        ts = datetime.now().isoformat(timespec="seconds")
        with log_path.open("a", encoding="utf-8") as f:
            f.write(f"- [{ts}] {message}\n")

    def index(self, corpus: List[CorpusDoc], force_rebuild: bool = False) -> IndexStats:
        t0 = time.perf_counter()
        self._ensure_layout()

        if force_rebuild:
            for p in (self.wiki_dir / "diseases").glob("*.md"):
                p.unlink()
            for p in (self.wiki_dir / "sources").glob("*.md"):
                p.unlink()

        self._load_existing_pages()

        # 1. Capture raw sources for provenance
        for doc in corpus:
            src_path = self.wiki_dir / "sources" / f"{doc.doc_id}.md"
            if not src_path.exists():
                src_path.write_text(
                    f"# {doc.title}\n\n- doc_id: `{doc.doc_id}`\n- diseases: {', '.join(doc.diseases)}\n\n{doc.content}\n",
                    encoding="utf-8",
                )

        # 2. Group corpus docs by primary disease topic
        topic_groups: Dict[str, List[CorpusDoc]] = defaultdict(list)
        for doc in corpus:
            topic = doc.diseases[0] if doc.diseases else "泌尿外科综合"
            topic_groups[topic].append(doc)

        llm_calls = 0
        prompt_tokens = 0
        completion_tokens = 0
        batches_processed = 0

        for topic, docs in sorted(topic_groups.items()):
            slug = _slugify(topic)
            rel_path = f"diseases/{slug}.md"
            page_path = self.wiki_dir / rel_path

            existing_meta, existing_body = (
                _parse_wiki_page(page_path) if page_path.exists() else ({}, "")
            )
            covered_ids = set(existing_meta.get("source_doc_ids", []))
            pending_docs = [d for d in docs if d.doc_id not in covered_ids]

            if not pending_docs:
                continue

            batch_size = self.config.docs_per_compile_batch
            for start in range(0, len(pending_docs), batch_size):
                if (
                    self.config.max_compile_batches is not None
                    and batches_processed >= self.config.max_compile_batches
                ):
                    break

                batch = pending_docs[start : start + batch_size]
                raw_block = "\n\n".join(
                    f"[来源 {d.doc_id}] {d.content[:900]}" for d in batch
                )
                user_prompt = f"词条主题：{topic}\n\n"
                if existing_body:
                    user_prompt += f"已有 Wiki 页面内容：\n{existing_body[:2000]}\n\n"
                user_prompt += (
                    f"新增原始临床证据：\n{raw_block}\n\n"
                    "请输出更新后的完整 Markdown 词条正文（不要重复输出一级标题）。"
                )

                resp = self.llm.chat(
                    [
                        {"role": "system", "content": WIKI_COMPILER_SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    max_new_tokens=600,
                    temperature=0.1,
                )
                llm_calls += 1
                prompt_tokens += resp.prompt_tokens
                completion_tokens += resp.completion_tokens
                batches_processed += 1

                for d in batch:
                    covered_ids.add(d.doc_id)

                existing_body = resp.text
                first_line = next(
                    (
                        ln.strip("#- *")
                        for ln in existing_body.splitlines()
                        if ln.strip() and not ln.strip().startswith("#")
                    ),
                    f"{topic}临床诊断与诊疗指南要点",
                )
                page_md = _format_wiki_page(
                    title=topic,
                    source_doc_ids=sorted(covered_ids),
                    body_markdown=existing_body,
                    summary=first_line[:100],
                )
                page_path.write_text(page_md, encoding="utf-8")
                self.pages_meta[rel_path] = {
                    "title": topic,
                    "summary": first_line[:100],
                    "source_doc_ids": sorted(covered_ids),
                }
                self.title_to_rel[topic] = rel_path
                self._append_log(
                    f"Compiled `{rel_path}` (+{len(batch)} docs, total {len(covered_ids)})"
                )

            if (
                self.config.max_compile_batches is not None
                and batches_processed >= self.config.max_compile_batches
            ):
                break

        self._write_index_md()
        return IndexStats(
            engine_name=self.name,
            num_docs=len(corpus),
            index_time_s=time.perf_counter() - t0,
            llm_calls=llm_calls,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            extra={"num_wiki_pages": len(self.pages_meta)},
        )

    def _lexical_fallback_pages(self, question: str, k: int) -> List[str]:
        q_tokens = {t for t in jieba.lcut(question) if len(t.strip()) > 1}
        scored: List[Tuple[str, float]] = []
        for rel, meta in self.pages_meta.items():
            hay = f"{meta.get('title', '')} {meta.get('summary', '')}"
            p_tokens = {t for t in jieba.lcut(hay) if len(t.strip()) > 1}
            overlap = len(q_tokens & p_tokens)
            # Also boost direct substring hit on disease title
            title = meta.get("title", "")
            if title and title in question:
                overlap += 5
            scored.append((rel, float(overlap)))
        scored.sort(key=lambda x: x[1], reverse=True)
        return [rel for rel, _ in scored[:k]]

    def _navigate_index(self, question: str) -> Tuple[List[str], int, int]:
        """Ask the LLM to navigate index.md and pick relevant wiki page paths."""
        index_path = self.wiki_dir / "index.md"
        index_text = index_path.read_text(encoding="utf-8") if index_path.exists() else ""

        # If catalog is very long, pre-filter top 25 candidate entries lexically so prompt fits cleanly
        catalog_lines = [
            ln for ln in index_text.splitlines() if ln.strip().startswith("- [")
        ]
        if len(catalog_lines) > 25:
            top_rels = set(self._lexical_fallback_pages(question, 25))
            catalog_lines = [
                ln for ln in catalog_lines if any(f"({rel})" in ln for rel in top_rels)
            ]

        nav_prompt = (
            f"患者问题：{question}\n\n"
            "以下是泌尿外科 Wiki目录，请从中选择最相关的 "
            f"{self.config.max_wiki_pages_per_query} 个词条路径（每行只输出一个路径，如 diseases/xxx.md）：\n"
            + "\n".join(catalog_lines)
        )
        resp = self.llm.chat(
            [
                {"role": "system", "content": "你是医学 Wiki 导航助手，只输出最相关的词条路径。"},
                {"role": "user", "content": nav_prompt},
            ],
            max_new_tokens=128,
            temperature=0.0,
        )

        selected: List[str] = []
        for candidate_rel in self.pages_meta:
            if candidate_rel in resp.text and candidate_rel not in selected:
                selected.append(candidate_rel)

        # Fallback / top-up with lexical matching if LLM missed paths
        if len(selected) < self.config.max_wiki_pages_per_query:
            for rel in self._lexical_fallback_pages(
                question, self.config.max_wiki_pages_per_query
            ):
                if rel not in selected:
                    selected.append(rel)

        return (
            selected[: self.config.max_wiki_pages_per_query],
            resp.prompt_tokens,
            resp.completion_tokens,
        )

    def query(self, question: str) -> EngineResponse:
        if not self.pages_meta:
            self._load_existing_pages()
        if not self.pages_meta:
            raise RuntimeError("LLMWikiEngine must be indexed/compiled before querying.")

        t0 = time.perf_counter()
        selected_rels, nav_ptok, nav_ctok = self._navigate_index(question)

        visited: List[str] = []
        evidences: List[RetrievedEvidence] = []
        linked_candidates: List[str] = []

        for rank, rel in enumerate(selected_rels):
            page_path = self.wiki_dir / rel
            if not page_path.exists():
                continue
            meta, body = _parse_wiki_page(page_path)
            visited.append(rel)
            evidences.append(
                RetrievedEvidence(
                    doc_id=rel,
                    title=f"Wiki: {meta.get('title', rel)}",
                    content=body,
                    score=1.0 / (rank + 1),
                    source_doc_ids=meta.get("source_doc_ids", []),
                    hop=0,
                )
            )
            if self.config.follow_wikilinks:
                for link_title in _extract_wikilinks(body):
                    target_rel = self.title_to_rel.get(link_title)
                    if (
                        target_rel
                        and target_rel not in visited
                        and target_rel not in selected_rels
                        and target_rel not in linked_candidates
                    ):
                        linked_candidates.append(target_rel)

        # Follow 1-hop [[wikilinks]] for cross-disease differential diagnosis
        for rel in linked_candidates[: self.config.max_linked_pages]:
            page_path = self.wiki_dir / rel
            if not page_path.exists():
                continue
            meta, body = _parse_wiki_page(page_path)
            visited.append(rel)
            evidences.append(
                RetrievedEvidence(
                    doc_id=rel,
                    title=f"Wiki (关联词条): {meta.get('title', rel)}",
                    content=body,
                    score=0.5,
                    source_doc_ids=meta.get("source_doc_ids", []),
                    hop=1,
                )
            )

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
            prompt_tokens=nav_ptok + llm_resp.prompt_tokens,
            completion_tokens=nav_ctok + llm_resp.completion_tokens,
            trace={
                "selected_pages": selected_rels,
                "followed_wikilinks": linked_candidates[: self.config.max_linked_pages],
                "total_visited_pages": len(visited),
            },
        )
