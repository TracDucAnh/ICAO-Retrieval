"""
build_kg.py
===========
Xây dựng Knowledge Graph (Neo4j) từ dữ liệu JSON đã được extract bởi
icao_parser_extractor.py (thư mục dạng icao-annexes-json/ hoặc file
_all_records.json đã merge).

Schema Knowledge Graph (theo đúng proposal):

    (Document)-[:HAS_CHAPTER]->(Chapter)-[:CONTAINS]->(Requirement)
                                          -[:CONTAINS]->(Objective)
                                          -[:CONTAINS]->(Definition)
                                          -[:CONTAINS]->(Artifact)
                                          -[:CONTAINS]->(Verification)
    (Document)-[:REFERENCES]->(Document)

Extraction pipeline:
    1. REFERENCES giữa các Document: rule-based (regex nhận diện mã tài
       liệu như "DO-178C", "Annex 6", "ARP4754A"...) — không cần LLM.
    2. Requirement/Objective/Definition/Artifact/Verification trong mỗi
       chunk nội dung: dùng LLM cục bộ (mặc định Qwen2.5-1.5B-Instruct,
       chạy theo batch trên GPU) để đọc hiểu ngữ nghĩa và trích xuất có
       cấu trúc (JSON). Nếu LLM trả JSON lỗi cho 1 chunk, tự động fallback
       sang rule-based (regex theo pattern "shall", "means", "objective",
       "verify"...) cho riêng chunk đó để không mất dữ liệu.

Visualize:
    Sau khi build xong (kể cả --dry-run), script LUÔN TỰ ĐỘNG vẽ 2 biểu đồ
    (mạng lưới REFERENCES giữa các Document + bar chart số lượng entity
    theo loại) bằng matplotlib/networkx, lưu ra file PNG
    (_kg_visualization.png). Không cần truyền thêm cờ (arg) nào.

Cài đặt thư viện cần thiết:
    pip install neo4j transformers torch accelerate tqdm matplotlib networkx --break-system-packages

CLI:
    # Chạy full pipeline dùng LLM cục bộ, ghi thẳng vào Neo4j
    python build_kg.py icao-annexes-json --neo4j-password yourpass

    # Test nhanh, không cần GPU / LLM (chỉ rule-based)
    python build_kg.py icao-annexes-json --skip-llm --neo4j-password yourpass

    # Dry-run: chỉ xem thử kết quả extraction ra JSON, KHÔNG ghi Neo4j
    python build_kg.py icao-annexes-json --dry-run --limit 20

    # Model nhỏ hơn / batch lớn hơn (tận dụng GPU 20GB)
    python build_kg.py icao-annexes-json \\
        --model Qwen/Qwen2.5-1.5B-Instruct --batch-size 32 \\
        --neo4j-password yourpass

    # Build lại từ đầu (xoá toàn bộ graph cũ trước khi build)
    python build_kg.py icao-annexes-json --clear-db --neo4j-password yourpass
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

from tqdm import tqdm

# ── Ép stdout/stderr dùng UTF-8 ─────────────────────────────────────────────
# Khi output bị redirect ra file (vd: Start-Process -RedirectStandardOutput),
# Windows mặc định dùng encoding cp1252 cho stdout/stderr, gây lỗi
# UnicodeEncodeError với các ký tự emoji/tiếng Việt có dấu trong log.
# reconfigure() có từ Python 3.7+, an toàn để gọi vô điều kiện.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

# ── Optional heavy deps: import "mềm" để --skip-llm / --dry-run vẫn chạy
#    được ngay cả khi chưa cài torch/transformers/neo4j ────────────────────
try:
    import torch
    _HAS_TORCH = True
    _DEFAULT_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
except ImportError:
    torch = None  # type: ignore
    _HAS_TORCH = False
    _DEFAULT_DEVICE = "cpu"

try:
    from neo4j import GraphDatabase
    _HAS_NEO4J = True
except ImportError:
    GraphDatabase = None  # type: ignore
    _HAS_NEO4J = False

# ── Optional: networkx + matplotlib để vẽ trực quan hoá KG ─────────────────
try:
    import matplotlib
    matplotlib.use("Agg")  # headless: không cần màn hình, chỉ lưu file
    import matplotlib.pyplot as plt
    import networkx as nx
    _HAS_VIZ = True
except ImportError:
    plt = None  # type: ignore
    nx = None  # type: ignore
    _HAS_VIZ = False


# =============================================================================
# ── PHẦN 1: HẰNG SỐ & DATA STRUCTURES ──────────────────────────────────────
# =============================================================================

ENTITY_TYPES = ("Requirement", "Objective", "Definition", "Artifact", "Verification")
_TYPE_MAP = {t.lower(): t for t in ENTITY_TYPES}

DTYPE_MAP = {}
if _HAS_TORCH:
    DTYPE_MAP = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }


@dataclass
class ExtractedEntity:
    """Một tri thức được trích xuất từ 1 chunk nội dung."""
    type: str
    text: str
    term: Optional[str] = None  # chỉ dùng cho type == "Definition"


# =============================================================================
# ── PHẦN 2: LOAD DỮ LIỆU ĐÃ EXTRACT ─────────────────────────────────────────
# =============================================================================

def load_records(input_path: str) -> List[dict]:
    """
    Đọc dữ liệu record từ:
      - 1 thư mục chứa nhiều file *.json (mỗi file = 1 document), hoặc
      - 1 file JSON duy nhất đã merge (vd: _all_records.json)
    """
    records: List[dict] = []

    if os.path.isdir(input_path):
        files = sorted(
            f for f in os.listdir(input_path)
            if f.lower().endswith(".json") and not f.startswith("_")
        )
        if not files:
            raise SystemExit(f"❌ Không tìm thấy file .json nào trong: {input_path}")
        for filename in files:
            filepath = os.path.join(input_path, filename)
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except (json.JSONDecodeError, OSError) as e:
                print(f"  ⚠️  Bỏ qua {filename}: {e}")
                continue
            if not isinstance(data, list):
                print(f"  ⚠️  Bỏ qua {filename}: không phải list JSON")
                continue
            for rec in data:
                rec.setdefault("source_file", filename)
                records.append(rec)

    elif os.path.isfile(input_path):
        with open(input_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            raise SystemExit(f"❌ File JSON không phải dạng list: {input_path}")
        records = data

    else:
        raise SystemExit(f"❌ Không tìm thấy đường dẫn: {input_path}")

    return records


def make_entity_id(document: str, chapter: str, section: Optional[str], etype: str, text: str) -> str:
    """Tạo id ổn định (deterministic) cho entity, để chạy lại (re-run) idempotent."""
    raw = f"{document}|{chapter}|{section or ''}|{etype}|{text[:120]}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:20]


# =============================================================================
# ── PHẦN 3: PHÁT HIỆN REFERENCES GIỮA CÁC DOCUMENT (rule-based) ────────────
# =============================================================================

_DOC_ID_RE = re.compile(
    r"\b("
    r"Annex\s+\d{1,2}"
    r"|DO-\d{3}[A-Z]?"
    r"|ED-\d{2,3}[A-Z]?"
    r"|ARP\s?\d{3,4}[A-Z]?"
    r"|CS-\d{2,3}[A-Z]?"
    r"|FAR\s?Part\s?\d{2,3}"
    r"|Part\s?\d{2,3}"
    r"|AC\s?\d{2,3}-\d+[A-Z]?"
    r")\b",
    re.IGNORECASE,
)


def extract_references(document_name: str, content: str, known_documents: Set[str]) -> Set[str]:
    """
    Quét nội dung tìm mã tài liệu (vd: "DO-178C", "Annex 6") và đối chiếu
    (khớp gần đúng, không phân biệt hoa/thường) với danh sách document đã
    biết trong corpus. Chỉ phát hiện tham chiếu tới document CÓ TRONG corpus.
    """
    found: Set[str] = set()
    for m in _DOC_ID_RE.finditer(content):
        token = re.sub(r"\s+", " ", m.group(0).strip()).lower()
        for doc in known_documents:
            if doc == document_name:
                continue
            if token in doc.lower():
                found.add(doc)
    return found


# =============================================================================
# ── PHẦN 4: RULE-BASED EXTRACTOR (backstop / --skip-llm) ────────────────────
# =============================================================================

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")

_DEFINITION_RE = re.compile(
    r"^(?P<term>[A-Z][A-Za-z0-9()\-\s/]{1,60}?)\s+(?:means|is defined as)\b",
)
_REQUIREMENT_RE = re.compile(r"\bshall\b", re.IGNORECASE)
_OBJECTIVE_RE = re.compile(r"\b(the objective(s)? of|objective is to|objectives are to)\b", re.IGNORECASE)
_VERIFICATION_RE = re.compile(
    r"\b(verify|verification|shall be verified|inspection|shall be tested|review(ed)?)\b",
    re.IGNORECASE,
)
_ARTIFACT_RE = re.compile(
    r"\b(shall be recorded|documented in|shall produce|deliverable|data item|shall be reported)\b",
    re.IGNORECASE,
)


def rule_based_extract(text: str) -> List[ExtractedEntity]:
    """Nhận diện entity bằng pattern regex đơn giản. Dùng làm fallback / --skip-llm."""
    entities: List[ExtractedEntity] = []
    if not text or not text.strip():
        return entities

    sentences = _SENTENCE_SPLIT_RE.split(text.strip())

    for sent in sentences:
        s = sent.strip()
        if len(s) < 15:
            continue

        m_def = _DEFINITION_RE.match(s)
        if m_def:
            entities.append(ExtractedEntity(type="Definition", text=s[:500], term=m_def.group("term").strip()[:150]))
            continue

        if _REQUIREMENT_RE.search(s):
            entities.append(ExtractedEntity(type="Requirement", text=s[:500]))
            continue

        if _OBJECTIVE_RE.search(s):
            entities.append(ExtractedEntity(type="Objective", text=s[:500]))
            continue

        if _VERIFICATION_RE.search(s):
            entities.append(ExtractedEntity(type="Verification", text=s[:500]))
            continue

        if _ARTIFACT_RE.search(s):
            entities.append(ExtractedEntity(type="Artifact", text=s[:500]))
            continue

    return entities


# =============================================================================
# ── PHẦN 5: LLM EXTRACTOR (Qwen cục bộ, chạy theo batch trên GPU) ───────────
# =============================================================================

_SYSTEM_PROMPT = """You are a knowledge extraction system for aviation standard documents (ICAO/FAA/DO-178C/ARP4754A, etc.).
Read the provided text and extract items belonging to the following 5 categories (extract only when they TRULY exist):
- "Requirement": A technical requirement that must be complied with (usually contains "shall").
- "Objective": A specific goal that needs to be achieved.
- "Definition": The definition of a technical term.
- "Artifact": A document or output product that needs to be created (report, record, data item, etc.).
- "Verification": Activities for verification, inspection, or validation (test, inspection, review, etc.).

Rules:
- If the text does not contain any suitable category, return an empty array [].
- "text" must be the exact sentence or phrase taken from the original text (do not paraphrase), with a maximum of ~300 characters.
- Only the "Definition" category includes an additional "term" field (the term being defined).
- ONLY output a valid JSON array. DO NOT include explanations, DO NOT add markdown code fences.

Example:
Text: "The applicant shall submit a certification plan. Certification plan means the document describing the overall approach to certification."
Result: [{"type": "Requirement", "text": "The applicant shall submit a certification plan."}, {"type": "Definition", "term": "Certification plan", "text": "Certification plan means the document describing the overall approach to certification."}]

Text: "This chapter provides an overview of the document structure."
Result: []
"""

_USER_TEMPLATE = "Tiêu đề mục: {section_title}\n\nĐoạn văn:\n{chunk_text}\n\nJSON:"


def _extract_json_array(raw: str) -> Optional[list]:
    """Tìm và parse mảng JSON đầu tiên trong output LLM (chịu được rác xung quanh)."""
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?", "", raw).strip()
    raw = re.sub(r"```$", "", raw).strip()

    start = raw.find("[")
    if start == -1:
        return None

    depth = 0
    for i in range(start, len(raw)):
        if raw[i] == "[":
            depth += 1
        elif raw[i] == "]":
            depth -= 1
            if depth == 0:
                candidate = raw[start:i + 1]
                try:
                    return json.loads(candidate)
                except json.JSONDecodeError:
                    repaired = re.sub(r",\s*([\]}])", r"\1", candidate)
                    try:
                        return json.loads(repaired)
                    except json.JSONDecodeError:
                        return None
    return None


def _parse_llm_items(items: list) -> List[ExtractedEntity]:
    result: List[ExtractedEntity] = []
    if not isinstance(items, list):
        return result
    for it in items:
        if not isinstance(it, dict):
            continue
        etype = _TYPE_MAP.get(str(it.get("type", "")).strip().lower())
        if not etype:
            continue
        text = str(it.get("text", "")).strip()
        if not text:
            continue
        term_raw = it.get("term")
        term = str(term_raw).strip()[:150] if term_raw else None
        result.append(ExtractedEntity(type=etype, text=text[:500], term=term))
    return result


class LocalLLMExtractor:
    """Wrapper quanh 1 LLM cục bộ (mặc định Qwen2.5-Instruct), chạy inference theo batch."""

    def __init__(self, model_name: str, device: str, dtype: str, max_new_tokens: int):
        if not _HAS_TORCH:
            raise SystemExit(
                "❌ Chưa cài torch. Chạy: pip install torch transformers accelerate --break-system-packages"
            )
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = device
        self.max_new_tokens = max_new_tokens

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        torch_dtype = DTYPE_MAP.get(dtype, torch.bfloat16)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch_dtype)
        self.model.to(device)
        self.model.eval()

    def _build_messages(self, section_title: Optional[str], chunk_text: str) -> List[dict]:
        user_content = _USER_TEMPLATE.format(section_title=section_title or "(không rõ)", chunk_text=chunk_text)
        return [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]

    def extract_batch(self, items: List[Tuple[Optional[str], str]]) -> List[Tuple[List[ExtractedEntity], bool]]:
        """
        items: list (section_title, chunk_text)
        Trả về: list (entities, used_fallback) — used_fallback=True nếu LLM ra JSON
        lỗi và hệ thống phải dùng rule-based cho chunk đó.
        """
        if not items:
            return []

        messages_list = [self._build_messages(title, text) for title, text in items]
        prompts = [
            self.tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
            for m in messages_list
        ]

        inputs = self.tokenizer(
            prompts, return_tensors="pt", padding=True, truncation=True, max_length=4096
        ).to(self.device)

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )

        gen_only = output_ids[:, inputs["input_ids"].shape[1]:]
        decoded = self.tokenizer.batch_decode(gen_only, skip_special_tokens=True)

        results: List[Tuple[List[ExtractedEntity], bool]] = []
        for (title, text), raw in zip(items, decoded):
            parsed = _extract_json_array(raw)
            if parsed is None:
                results.append((rule_based_extract(text), True))
                continue
            entities = _parse_llm_items(parsed)
            results.append((entities, False))
        return results


# =============================================================================
# ── PHẦN 6: GHI VÀO NEO4J ────────────────────────────────────────────────────
# =============================================================================

class KGWriter:
    def __init__(self, uri: str, user: str, password: str):
        if not _HAS_NEO4J:
            raise SystemExit("❌ Chưa cài thư viện neo4j. Chạy: pip install neo4j --break-system-packages")
        self.driver = GraphDatabase.driver(uri, auth=(user, password))

    def close(self) -> None:
        self.driver.close()

    def ensure_constraints(self) -> None:
        stmts = [
            "CREATE CONSTRAINT doc_name IF NOT EXISTS FOR (d:Document) REQUIRE d.name IS UNIQUE",
            "CREATE CONSTRAINT chapter_key IF NOT EXISTS FOR (c:Chapter) REQUIRE c.key IS UNIQUE",
        ]
        for etype in ENTITY_TYPES:
            stmts.append(
                f"CREATE CONSTRAINT {etype.lower()}_id IF NOT EXISTS FOR (n:{etype}) REQUIRE n.id IS UNIQUE"
            )
            stmts.append(
                f"CREATE INDEX {etype.lower()}_document_idx IF NOT EXISTS FOR (n:{etype}) ON (n.document)"
            )
        with self.driver.session() as session:
            for stmt in stmts:
                session.run(stmt)

    def clear_database(self) -> None:
        with self.driver.session() as session:
            session.run("MATCH (n) DETACH DELETE n")

    def upsert_documents_chapters(self, pairs: List[Tuple[str, Optional[str], Optional[str]]]) -> None:
        rows = []
        for doc, chapter, part in pairs:
            chapter_name = chapter or "Unclassified"
            rows.append({
                "doc": doc,
                "chapter": chapter_name,
                "part": part,
                "key": f"{doc}::{chapter_name}",
            })
        query = """
        UNWIND $rows AS row
        MERGE (d:Document {name: row.doc})
        MERGE (c:Chapter {key: row.key})
          ON CREATE SET c.name = row.chapter, c.document = row.doc, c.part = row.part
        MERGE (d)-[:HAS_CHAPTER]->(c)
        """
        with self.driver.session() as session:
            session.run(query, rows=rows)

    def write_entities(self, rows: List[dict]) -> None:
        """rows: mỗi dict có id, type, text, term, document, chapter, chapter_key,
        section, page_start, page_end, source_file. Gộp theo type vì label
        Cypher không parameterize được (type đã được validate trong ENTITY_TYPES
        nên an toàn để nội suy trực tiếp vào câu lệnh)."""
        by_type: Dict[str, List[dict]] = {}
        for r in rows:
            by_type.setdefault(r["type"], []).append(r)

        with self.driver.session() as session:
            for etype, items in by_type.items():
                query = f"""
                UNWIND $rows AS row
                MERGE (c:Chapter {{key: row.chapter_key}})
                MERGE (n:{etype} {{id: row.id}})
                  ON CREATE SET n.text = row.text,
                                n.term = row.term,
                                n.document = row.document,
                                n.chapter = row.chapter,
                                n.section = row.section,
                                n.page_start = row.page_start,
                                n.page_end = row.page_end,
                                n.source_file = row.source_file
                MERGE (c)-[:CONTAINS]->(n)
                """
                session.run(query, rows=items)

    def write_references(self, pairs: Set[Tuple[str, str]]) -> None:
        rows = [{"src": a, "dst": b} for a, b in pairs if a != b]
        if not rows:
            return
        query = """
        UNWIND $rows AS row
        MERGE (a:Document {name: row.src})
        MERGE (b:Document {name: row.dst})
        MERGE (a)-[:REFERENCES]->(b)
        """
        with self.driver.session() as session:
            session.run(query, rows=rows)


# =============================================================================
# ── PHẦN 7: BÁO CÁO TỔNG KẾT & TRỰC QUAN HOÁ ────────────────────────────────
# =============================================================================

def visualize_knowledge_graph(
    doc_chapter_pairs: List[Tuple[str, Optional[str], Optional[str]]],
    ref_pairs: Set[Tuple[str, str]],
    stats: Dict[str, int],
    output_path: str = "_kg_visualization.png",
) -> None:
    """Vẽ 2 biểu đồ: (1) mạng lưới REFERENCES giữa các Document,
    (2) bar chart số lượng entity theo loại. Lưu ra file PNG, không cần
    màn hình (headless-safe, dùng backend "Agg"). Luôn được gọi tự động
    ở cuối main(), không cần truyền thêm cờ (arg) nào. Bỏ qua im lặng
    (chỉ in cảnh báo) nếu thiếu matplotlib/networkx."""
    if not _HAS_VIZ:
        print("⚠️  Bỏ qua vẽ biểu đồ: chưa cài matplotlib/networkx "
              "(pip install matplotlib networkx --break-system-packages)")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 9))

    # ── Biểu đồ 1: mạng lưới REFERENCES giữa các Document ──────────────────
    all_docs = sorted({d for d, _, _ in doc_chapter_pairs})
    G = nx.DiGraph()
    G.add_nodes_from(all_docs)
    G.add_edges_from((a, b) for a, b in ref_pairs if a != b)

    if G.number_of_nodes() > 0:
        pos = nx.spring_layout(G, k=1.2, seed=42)
        chapter_counts: Dict[str, int] = {}
        for d, _, _ in doc_chapter_pairs:
            chapter_counts[d] = chapter_counts.get(d, 0) + 1
        node_sizes = [300 + chapter_counts.get(n, 0) * 40 for n in G.nodes()]

        nx.draw_networkx_nodes(G, pos, ax=ax1, node_size=node_sizes,
                                node_color="#4C72B0", alpha=0.85)
        nx.draw_networkx_edges(G, pos, ax=ax1, alpha=0.3, arrows=True,
                                arrowsize=8, connectionstyle="arc3,rad=0.05")
        nx.draw_networkx_labels(G, pos, ax=ax1, font_size=7)
        ax1.set_title(f"Document REFERENCES Graph\n"
                       f"({G.number_of_nodes()} documents, {G.number_of_edges()} liên kết)")
    else:
        ax1.text(0.5, 0.5, "Không có dữ liệu Document", ha="center", va="center")
    ax1.axis("off")

    # ── Biểu đồ 2: số lượng entity theo loại ────────────────────────────────
    types = list(ENTITY_TYPES)
    counts = [stats.get(t, 0) for t in types]
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B2"]
    bars = ax2.bar(types, counts, color=colors)
    ax2.set_title("Số lượng Entity theo loại")
    ax2.set_ylabel("Số lượng")
    for bar, c in zip(bars, counts):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                  str(c), ha="center", va="bottom", fontsize=9)
    ax2.tick_params(axis="x", rotation=20)

    plt.tight_layout()
    try:
        fig.savefig(output_path, dpi=150)
        print(f"🖼️  Đã lưu biểu đồ trực quan hoá → {output_path}")
    except Exception as e:
        print(f"⚠️  Không thể lưu biểu đồ ({output_path}): {e}")
    finally:
        plt.close(fig)


def write_summary_report(
    path: str,
    num_records: int,
    doc_chapter_pairs: List[Tuple[str, Optional[str], Optional[str]]],
    ref_pairs: Set[Tuple[str, str]],
    stats: Dict[str, int],
    llm_fallback_count: int,
    used_llm: bool,
    model_name: str,
    dry_run: bool,
    elapsed_sec: float,
) -> None:
    lines = [
        "TỔNG KẾT BUILD KNOWLEDGE GRAPH",
        "================================",
        f"Số record đã xử lý  : {num_records}",
        f"Số Document         : {len({d for d, _, _ in doc_chapter_pairs})}",
        f"Số Chapter          : {len(doc_chapter_pairs)}",
        f"Số REFERENCES edge  : {len(ref_pairs)}",
        f"Chế độ extraction   : {'LLM (' + model_name + ')' if used_llm else 'Rule-based'}",
    ]
    if used_llm:
        lines.append(f"Chunk fallback rule-based (LLM parse lỗi): {llm_fallback_count}")
    lines.append(f"Thời gian chạy      : {elapsed_sec:.1f}s")
    lines.append("")
    lines.append("Số lượng entity theo loại:")
    for k in ENTITY_TYPES:
        lines.append(f"  - {k:<12}: {stats.get(k, 0)}")
    lines.append(f"\nTổng entity: {sum(stats.values())}")
    if dry_run:
        lines.append("\n⚠️  Chạy ở chế độ --dry-run: KHÔNG ghi vào Neo4j.")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("\n" + "\n".join(lines))


# =============================================================================
# ── PHẦN 8: MAIN ──────────────────────────────────────────────────────────────
# =============================================================================

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build Knowledge Graph (Neo4j) từ dữ liệu ICAO JSON đã extract.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("input", help="Thư mục chứa các file .json đã extract, hoặc 1 file JSON đã merge")
    parser.add_argument("--neo4j-uri", default=os.environ.get("NEO4J_URI", "bolt://localhost:7687"))
    parser.add_argument("--neo4j-user", default=os.environ.get("NEO4J_USER", "neo4j"))
    parser.add_argument("--neo4j-password", default=os.environ.get("NEO4J_PASSWORD"))
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct",
                         help="Model HuggingFace dùng để extract (mặc định: Qwen2.5-1.5B-Instruct)")
    parser.add_argument("--device", default=_DEFAULT_DEVICE)
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--max-content-chars", type=int, default=3000,
                         help="Cắt bớt nội dung mỗi chunk trước khi đưa vào LLM (ký tự)")
    parser.add_argument("--limit", type=int, default=None, help="Chỉ xử lý N record đầu (để test)")
    parser.add_argument("--clear-db", action="store_true", help="Xoá toàn bộ graph cũ trước khi build")
    parser.add_argument("--skip-llm", action="store_true", help="Chỉ dùng rule-based, không load LLM")
    parser.add_argument("--dry-run", action="store_true", help="Không ghi Neo4j, chỉ lưu extraction ra JSON")
    parser.add_argument("--output-report", default="_kg_build_summary.txt")
    parser.add_argument("--dry-run-output", default="_kg_dry_run_extraction.json")
    parser.add_argument("--viz-output", default="_kg_visualization.png",
                         help="Đường dẫn file PNG lưu biểu đồ trực quan hoá (luôn tự động vẽ)")
    args = parser.parse_args()

    if not args.dry_run and not args.neo4j_password:
        parser.error("Thiếu --neo4j-password (hoặc set biến môi trường NEO4J_PASSWORD)")

    t_start = time.time()

    print(f"📥 Đang load dữ liệu từ: {args.input}")
    records = load_records(args.input)
    if args.limit:
        records = records[: args.limit]
    records = [r for r in records if r.get("content", "").strip() and r.get("document")]
    print(f"✅ Đã load {len(records)} record có nội dung.")

    if not records:
        print("❌ Không có record nào để xử lý.")
        return 1

    # ── 1. Document / Chapter skeleton ──────────────────────────────────────
    doc_chapter_pairs = sorted(
        {(r["document"], r.get("chapter"), r.get("part")) for r in records},
        key=lambda x: (x[0], x[1] or ""),
    )

    # ── 2. REFERENCES (rule-based, luôn chạy) ───────────────────────────────
    all_doc_names = {r["document"] for r in records}
    ref_pairs: Set[Tuple[str, str]] = set()
    for r in records:
        for ref in extract_references(r["document"], r["content"], all_doc_names):
            ref_pairs.add((r["document"], ref))
    print(f"🔗 Phát hiện {len(ref_pairs)} liên kết REFERENCES giữa các document.")

    # ── 3. Chuẩn bị extractor ────────────────────────────────────────────────
    extractor: Optional[LocalLLMExtractor] = None
    if not args.skip_llm:
        print(f"🧠 Đang tải model {args.model} lên {args.device} ({args.dtype})...")
        extractor = LocalLLMExtractor(
            model_name=args.model, device=args.device, dtype=args.dtype,
            max_new_tokens=args.max_new_tokens,
        )
        print("✅ Model đã sẵn sàng.")

    # ── 4. Chuẩn bị Neo4j writer ─────────────────────────────────────────────
    writer: Optional[KGWriter] = None
    if not args.dry_run:
        writer = KGWriter(args.neo4j_uri, args.neo4j_user, args.neo4j_password)
        if args.clear_db:
            print("🗑️  Đang xoá dữ liệu graph cũ...")
            writer.clear_database()
        writer.ensure_constraints()
        print("🏗️  Đang tạo khung Document/Chapter...")
        writer.upsert_documents_chapters(doc_chapter_pairs)
        writer.write_references(ref_pairs)

    # ── 5. Extraction theo batch ─────────────────────────────────────────────
    stats: Dict[str, int] = {t: 0 for t in ENTITY_TYPES}
    llm_fallback_count = 0
    dry_run_output: List[dict] = []

    batches = [records[i:i + args.batch_size] for i in range(0, len(records), args.batch_size)]
    for batch in tqdm(batches, desc="🔍 Trích xuất tri thức", unit="batch"):
        contents = [r["content"][: args.max_content_chars] for r in batch]
        section_titles = [r.get("section") or r.get("chapter") or r.get("document") for r in batch]

        if extractor is not None:
            batch_results = extractor.extract_batch(list(zip(section_titles, contents)))
            batch_entities = [res[0] for res in batch_results]
            llm_fallback_count += sum(1 for res in batch_results if res[1])
        else:
            batch_entities = [rule_based_extract(c) for c in contents]

        rows_this_batch: List[dict] = []
        for record, entities in zip(batch, batch_entities):
            chapter_name = record.get("chapter") or "Unclassified"
            chapter_key = f"{record['document']}::{chapter_name}"
            for ent in entities:
                stats[ent.type] += 1
                eid = make_entity_id(record["document"], chapter_name, record.get("section"), ent.type, ent.text)
                row = {
                    "id": eid,
                    "type": ent.type,
                    "text": ent.text,
                    "term": ent.term,
                    "document": record["document"],
                    "chapter": chapter_name,
                    "chapter_key": chapter_key,
                    "section": record.get("section"),
                    "page_start": record.get("page_start"),
                    "page_end": record.get("page_end"),
                    "source_file": record.get("source_file"),
                }
                rows_this_batch.append(row)
                if args.dry_run:
                    dry_run_output.append(row)

        if writer is not None and rows_this_batch:
            writer.write_entities(rows_this_batch)

    if writer is not None:
        writer.close()

    if args.dry_run:
        with open(args.dry_run_output, "w", encoding="utf-8") as f:
            json.dump(dry_run_output, f, ensure_ascii=False, indent=2)
        print(f"📝 (dry-run) Đã lưu {len(dry_run_output)} entity → {args.dry_run_output}")

    elapsed = time.time() - t_start
    write_summary_report(
        path=args.output_report,
        num_records=len(records),
        doc_chapter_pairs=doc_chapter_pairs,
        ref_pairs=ref_pairs,
        stats=stats,
        llm_fallback_count=llm_fallback_count,
        used_llm=extractor is not None,
        model_name=args.model,
        dry_run=args.dry_run,
        elapsed_sec=elapsed,
    )

    # ── Luôn tự động vẽ biểu đồ trực quan hoá, không cần cờ (arg) nào ───────
    visualize_knowledge_graph(doc_chapter_pairs, ref_pairs, stats, output_path=args.viz_output)

    return 0


if __name__ == "__main__":
    sys.exit(main())