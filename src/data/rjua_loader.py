"""Loader and unified corpus builder for RJUA-QA (alipay/RJU_Ant_QA)."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import tempfile
import urllib.request
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


RJUA_REPO_URL = "https://github.com/alipay/RJU_Ant_QA.git"
RJUA_ARCHIVE_URL = "https://github.com/alipay/RJU_Ant_QA/archive/refs/heads/main.zip"


@dataclass
class RJUASample:
    """Single RJUA-QA clinical reasoning example."""

    id: str
    question: str
    context: str
    answer: str
    disease: str
    advice: str
    split: str = "test"
    gold_doc_ids: List[str] = field(default_factory=list)


@dataclass
class CorpusDoc:
    """Unified clinical knowledge document shared across all 3 engines."""

    doc_id: str
    title: str
    content: str
    diseases: List[str] = field(default_factory=list)
    source: str = "RJUA-QA"


def normalize_text(text: str) -> str:
    """Normalize whitespace for deduplication."""
    return re.sub(r"\s+", " ", (text or "").strip())


def parse_diseases(disease_field: str) -> List[str]:
    """Split multi-disease strings like '肾结石、输尿管结石' into clean names."""
    if not disease_field:
        return []
    parts = re.split(r"[、,，;；/\n]+", str(disease_field))
    return [p.strip() for p in parts if p.strip()]


def _read_json_or_jsonl(file_path: Path) -> List[Dict]:
    """Read either JSON array or JSONL file defensively."""
    raw = file_path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    if raw.startswith("["):
        return json.loads(raw)
    records = []
    for line in raw.splitlines():
        line = line.strip()
        if line:
            records.append(json.loads(line))
    return records


def download_rjua_qa(
    target_dir: Path,
    repo_url: str = RJUA_REPO_URL,
    archive_url: str = RJUA_ARCHIVE_URL,
) -> Path:
    """Download alipay/RJU_Ant_QA safely into target_dir (Google Drive FUSE friendly).

    Avoids running `git clone` directly onto Google Drive FUSE mounts, which often
    fail with exit code 128 on `.git` locks or existing directories.
    """
    target_dir = Path(target_dir)
    if target_dir.exists() and any(target_dir.rglob("*train*.json*")):
        return target_dir

    target_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        extracted_root: Optional[Path] = None

        # Strategy 1: download GitHub main.zip (no git/.git FUSE issues)
        try:
            zip_path = tmp_path / "rjua_main.zip"
            urllib.request.urlretrieve(archive_url, zip_path)
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(tmp_path / "extracted")
            subdirs = [p for p in (tmp_path / "extracted").iterdir() if p.is_dir()]
            extracted_root = subdirs[0] if subdirs else (tmp_path / "extracted")
        except Exception:
            # Strategy 2: fallback to shallow git clone in local /tmp, then copy files
            clone_dir = tmp_path / "cloned"
            subprocess.run(
                ["git", "clone", "--depth", "1", repo_url, str(clone_dir)],
                check=True,
            )
            extracted_root = clone_dir

        # Also unpack any nested .zip files inside the repo if present
        for nested_zip in list(extracted_root.rglob("*.zip")):
            try:
                with zipfile.ZipFile(nested_zip, "r") as zf:
                    zf.extractall(nested_zip.parent)
            except Exception:
                pass

        # Copy all non-.git files cleanly into target_dir
        for item in extracted_root.rglob("*"):
            if ".git" in item.parts:
                continue
            rel = item.relative_to(extracted_root)
            dest = target_dir / rel
            if item.is_dir():
                dest.mkdir(parents=True, exist_ok=True)
            else:
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(item, dest)

    return target_dir


def _find_split_file(rjua_dir: Path, split_name: str) -> Optional[Path]:
    """Locate train/valid/test json or jsonl file inside the cloned RJUA-QA repo."""
    aliases = {
        "train": ["train"],
        "valid": ["valid", "val", "dev"],
        "test": ["test"],
    }
    patterns = aliases.get(split_name, [split_name])
    candidates = sorted(
        list(rjua_dir.rglob("*.json")) + list(rjua_dir.rglob("*.jsonl"))
    )
    for path in candidates:
        lower = path.name.lower()
        if any(p in lower for p in patterns):
            return path
    return None


def load_rjua_splits(
    rjua_dir: Path,
) -> Dict[str, List[RJUASample]]:
    """Load train/valid/test splits from a local RJUA-QA directory."""
    rjua_dir = Path(rjua_dir)
    splits: Dict[str, List[RJUASample]] = {}

    for split_name in ("train", "valid", "test"):
        split_file = _find_split_file(rjua_dir, split_name)
        if split_file is None:
            splits[split_name] = []
            continue

        raw_records = _read_json_or_jsonl(split_file)
        samples: List[RJUASample] = []
        for idx, rec in enumerate(raw_records):
            sample_id = str(rec.get("id", f"{split_name}_{idx}"))
            samples.append(
                RJUASample(
                    id=sample_id,
                    question=str(rec.get("Question") or rec.get("question") or "").strip(),
                    context=str(rec.get("Context") or rec.get("context") or "").strip(),
                    answer=str(rec.get("Answer") or rec.get("answer") or "").strip(),
                    disease=str(rec.get("Disease") or rec.get("disease") or "").strip(),
                    advice=str(rec.get("Advice") or rec.get("advice") or "").strip(),
                    split=split_name,
                )
            )
        splits[split_name] = samples

    return splits


def build_unified_corpus(
    splits: Dict[str, List[RJUASample]],
    output_file: Optional[Path] = None,
) -> Tuple[List[CorpusDoc], Dict[str, List[RJUASample]]]:
    """Deduplicate all Context passages across splits into a shared knowledge corpus.

    Each RJUASample gets its exact `gold_doc_ids` populated so retrieval Recall@K / MRR
    can be evaluated identically across Hybrid RAG, LLM Wiki, and SAG2.
    """
    hash_to_doc: Dict[str, CorpusDoc] = {}
    doc_order: List[str] = []

    for split_name in ("train", "valid", "test"):
        for sample in splits.get(split_name, []):
            norm_ctx = normalize_text(sample.context)
            if not norm_ctx:
                continue

            # Split multi-paragraph contexts if separated by double newlines and long enough
            paragraphs = [
                p.strip() for p in re.split(r"\n{2,}", sample.context) if len(p.strip()) >= 30
            ]
            if not paragraphs:
                paragraphs = [sample.context.strip()]

            sample_doc_ids: List[str] = []
            sample_diseases = parse_diseases(sample.disease)

            for para in paragraphs:
                norm_para = normalize_text(para)
                digest = hashlib.md5(norm_para.encode("utf-8")).hexdigest()[:12]
                doc_id = f"rjua_{digest}"
                if digest not in hash_to_doc:
                    title = (
                        f"{' / '.join(sample_diseases[:2])} 临床知识"
                        if sample_diseases
                        else f"泌尿外科临床参考 {len(doc_order) + 1}"
                    )
                    hash_to_doc[digest] = CorpusDoc(
                        doc_id=doc_id,
                        title=title,
                        content=para,
                        diseases=list(dict.fromkeys(sample_diseases)),
                        source="RJUA-QA",
                    )
                    doc_order.append(digest)
                else:
                    existing = hash_to_doc[digest]
                    for d in sample_diseases:
                        if d not in existing.diseases:
                            existing.diseases.append(d)
                if doc_id not in sample_doc_ids:
                    sample_doc_ids.append(doc_id)

            sample.gold_doc_ids = sample_doc_ids

    corpus = [hash_to_doc[d] for d in doc_order]

    if output_file is not None:
        output_file = Path(output_file)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        with output_file.open("w", encoding="utf-8") as f:
            for doc in corpus:
                f.write(json.dumps(asdict(doc), ensure_ascii=False) + "\n")

    return corpus, splits


def load_corpus(corpus_file: Path) -> List[CorpusDoc]:
    """Load unified corpus from jsonl."""
    docs = []
    with Path(corpus_file).open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                docs.append(CorpusDoc(**json.loads(line)))
    return docs
