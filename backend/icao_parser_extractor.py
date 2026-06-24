"""
icao_parser_extractor.py
========================
File tổng hợp từ icao-parser.py và icao_extractor.py.

Cung cấp đầy đủ các chức năng:
    ── Parser (từ icao-parser.py) ──────────────────────────────────────────
    1. parse_document_title(filepath)      -> str
    2. parse_table_of_contents(filepath)   -> (title, ContentNode root)
    3. visualize_tree(root, title=None)    -> in cây ra console
    4. tree_to_text(root, title=None)      -> str
    5. test_all_annex_files(folder)        -> chạy parse + ghi .txt cho từng file

    ── Extractor (từ icao_extractor.py) ────────────────────────────────────
    6. detect_footer_positions(filepath)   -> List[(line_idx, page_token)]
    7. build_page_to_line_map(footer_pos)  -> Dict[normalized_page, line_idx]
    8. flatten_toc_to_segments(root, title)-> List[Segment]
    9. extract_sections_to_json(filepath)  -> List[dict]  (+ ghi JSON)
    10. process_all_annex_files(folder)    -> dict  (batch processor)

    ── Run-Full / Merge / Validate (bổ sung) ───────────────────────────────
    11. run_full_extraction(folder, output_folder, merge, validate) -> dict
    12. merge_json_outputs(json_folder, out_file)                   -> int
    13. validate_extraction_results(json_folder)                    -> dict

Cấu trúc JSON mỗi record (từ extract_sections_to_json):
    {
        "document":   "Annex 1, Personnel Licensing",
        "part":       "PART II. PROCEDURES FOR CERTIFICATION..." | null,
        "chapter":    "CHAPTER 4. Licences and Ratings...",
        "section":    "4.5 Air traffic controller ratings",
        "page_start": "4-5",
        "page_end":   "4-9",
        "content":    "..."
    }

CLI (python icao_parser_extractor.py --help):
    --parse        <folder>              Parse TOC + ghi .txt (không extract content)
    --extract      <file.md> [out.json]  Extract single file → JSON
    --batch        <folder> [out_folder] Extract toàn bộ folder → JSON riêng từng file
    --full         <folder> [out_folder] Extract toàn bộ folder + merge + validate
    --merge        <json_folder> [out]   Gộp tất cả JSON trong folder thành 1 file
    --validate     <json_folder>         Kiểm tra chất lượng JSON đã extract
    --help / -h                          Hiện hướng dẫn này

Logic cắt trang (footer detection)
------------------------------------
Footer = dòng trong file markdown chứa ĐỒNG THỜI:
  - date pattern  : \\d{1,2}/\\d{1,2}/\\d{2,4}
  - page token    : chuỗi xác định số trang (4-7, APP 1-3, (vii), II-1-1 ...)

Vì footer nằm ở CUỐI trang, nội dung của page P bắt đầu NGAY SAU footer
của page P-1 (tức là sau trang liền trước) và kết thúc TẠI footer của
page P (inclusive).
"""

from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from tqdm import tqdm


# =============================================================================
# ── PHẦN 1: HẰNG SỐ & DATA STRUCTURES ──────────────────────────────────────
# =============================================================================

MAX_HEADER_LINES = 100

_ORDER_NUMBER_RE        = re.compile(r"^\s*Order\s*Number\s*:?\s*(.+)$",   re.IGNORECASE)
_ANNEX_START_RE         = re.compile(r"^\s*Annex\b",                        re.IGNORECASE)
_EDITION_LINE_RE        = re.compile(r"\b(?:edition|amendment|corrigendum)\b", re.IGNORECASE)
_TOC_START_RE           = re.compile(r"^\s*(?:TABLE OF CONTENTS|CONTENTS)\s*$", re.IGNORECASE)
_TOC_END_RE             = re.compile(r"^_{5,}\s*$")
_FILENAME_ICAO_PREFIX_RE = re.compile(r"^ICAO\s+", re.IGNORECASE)

# ── Page token (dùng chung cho TOC parser & footer detector) ─────────────────
_PAGE_TOKEN = r"\(?[A-Za-z]{0,6}\s?(?:[\dIVXLCivxlc]+|[A-Za-z])(?:-\(?\w+\)?)*\)?"

_TOC_LINE_RE = re.compile(
    r"(?P<title>\S.*?)\s*\.{2,}\s*(?P<page>" + _PAGE_TOKEN + r")(?=\s|$)"
)

_TOP_LEVEL_RE = re.compile(
    r"^(CHAPTER\s+\d+\.|APPENDIX\s*\d*\.|ATTACHMENT\s+[A-Z]\.|FOREWORD\b)",
    re.IGNORECASE,
)
_PART_RE = re.compile(r"^PART\s+[IVXLC]+\.", re.IGNORECASE)
_BARE_STRUCTURAL_RE = re.compile(
    r"^(PART\s+[IVXLC]+\.|CHAPTER\s+\d+\.|APPENDIX\s*\d*\.|ATTACHMENT\s+[A-Z]\.|FOREWORD\b)",
    re.IGNORECASE,
)
_SUB_NUMBER_RE        = re.compile(r"^(\d+)\.(\d+)\b")
_SUB_SIMPLE_NUMBER_RE = re.compile(r"^(\d+)\.\s+\S")

_NOISE_LINE_PATTERNS = [
    re.compile(r"^ANNEX\s+\S+\b.*[\d/]{4,}\s*$",                      re.IGNORECASE),
    re.compile(
        r"^(?:Annex\s+\S+\s*[–—-].*(?:Table of )?Contents?|(?:Table of )?Contents\s+Annex\s+\S+\s*[–—-].*)\s*$",
        re.IGNORECASE,
    ),
    re.compile(r"^Page\s*$",          re.IGNORECASE),
    re.compile(r"^No\.\s*\d+\s*$",   re.IGNORECASE),
    re.compile(r"^[\d/\s()ivxlc]*\d[\d/\s()ivxlc]*$", re.IGNORECASE),
    re.compile(r"^(APPENDICES|ATTACHMENTS)\s*$", re.IGNORECASE),
]


def _is_noise_line(line: str) -> bool:
    return any(p.match(line) for p in _NOISE_LINE_PATTERNS)


@dataclass
class ContentNode:
    """Một node trong cây mục lục phân cấp."""
    title:    str
    page:     Optional[str]           = None
    level:    int                     = 0
    children: List["ContentNode"]     = field(default_factory=list)

    def add_child(self, node: "ContentNode") -> None:
        self.children.append(node)

    def to_dict(self) -> dict:
        return {
            "title":    self.title,
            "page":     self.page,
            "level":    self.level,
            "children": [c.to_dict() for c in self.children],
        }


class IcaoParseError(Exception):
    """Lỗi parse riêng cho module này."""
    pass


# =============================================================================
# ── PHẦN 2: TITLE PARSER ────────────────────────────────────────────────────
# =============================================================================

def _derive_title_from_filename(filepath: str) -> str:
    stem = os.path.splitext(os.path.basename(filepath))[0]
    s    = _FILENAME_ICAO_PREFIX_RE.sub("", stem).strip()

    dash_idx = s.find(" - ")
    if dash_idx != -1:
        s = s[:dash_idx].strip()

    parts = s.split(",")
    if len(parts) > 2:
        s = ",".join(parts[:2]).strip()

    return re.sub(r"\s+", " ", s).strip()


def _extract_title_from_header_lines(header_lines: List[str], filepath: str) -> str:
    order_idx: Optional[int] = None
    for i, line in enumerate(header_lines):
        if _ORDER_NUMBER_RE.match(line.strip()):
            order_idx = i
            break

    if order_idx is None:
        return _derive_title_from_filename(filepath)

    last_edition_idx: Optional[int] = None
    for i in range(order_idx):
        if _EDITION_LINE_RE.search(header_lines[i]):
            last_edition_idx = i

    if last_edition_idx is not None:
        start_idx = last_edition_idx + 1
    else:
        annex_idx: Optional[int] = None
        for i in range(order_idx):
            if _ANNEX_START_RE.match(header_lines[i].strip()):
                annex_idx = i
                break
        start_idx = annex_idx if annex_idx is not None else 0

    title_lines = [
        line.strip() for line in header_lines[start_idx:order_idx] if line.strip()
    ]

    if not title_lines:
        return _derive_title_from_filename(filepath)

    return re.sub(r"\s+", " ", " ".join(title_lines)).strip()


def parse_document_title(filepath: str) -> str:
    """
    Lấy tên tài liệu (title) từ 1 file markdown ICAO Annex.
    """
    if not os.path.isfile(filepath):
        raise IcaoParseError(f"File không tồn tại: {filepath}")

    header_lines: List[str] = []
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        for i, raw_line in enumerate(f):
            if i >= MAX_HEADER_LINES:
                break
            header_lines.append(raw_line.rstrip("\n").rstrip("\r"))

    return _extract_title_from_header_lines(header_lines, filepath)


# =============================================================================
# ── PHẦN 3: TOC PARSER ──────────────────────────────────────────────────────
# =============================================================================

def _extract_toc_block(filepath: str) -> List[str]:
    lines: List[str] = []
    in_toc       = False
    found_start  = False
    found_end    = False

    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            line     = raw_line.rstrip("\n").rstrip("\r")
            stripped = line.strip()

            if not in_toc:
                if _TOC_START_RE.match(stripped):
                    in_toc = True
                    found_start = True
                continue

            if _TOC_END_RE.match(stripped):
                found_end = True
                break

            lines.append(line)

    if not found_start:
        raise IcaoParseError(f"Không tìm thấy dòng 'CONTENTS' trong file: {filepath}")
    if not found_end:
        raise IcaoParseError(
            f"Tìm thấy 'CONTENTS' nhưng không tìm thấy dòng kết thúc "
            f"('______...') trong file: {filepath}"
        )
    return lines


def _merge_wrapped_lines(lines: List[str]) -> List[str]:
    entries: List[str] = []
    buffer:  List[str] = []

    ends_with_page_re = re.compile(r"\.{2,}\s*" + _PAGE_TOKEN + r"\s*$")

    for raw in lines:
        stripped = raw.strip()
        if not stripped:
            continue
        if _is_noise_line(stripped):
            continue
        if stripped.lower() == "page":
            continue

        if _BARE_STRUCTURAL_RE.match(stripped) and not ends_with_page_re.search(stripped):
            if buffer:
                entries.append(" ".join(buffer))
                buffer = []
            entries.append(stripped)
            continue

        buffer.append(stripped)

        if ends_with_page_re.search(stripped):
            entries.append(" ".join(buffer))
            buffer = []

    if buffer:
        entries.append(" ".join(buffer))

    return entries


def _parse_toc_lines(lines: List[str]) -> ContentNode:
    root         = ContentNode(title="CONTENTS", page=None, level=-1)
    current_part: Optional[ContentNode] = None
    current_top:  Optional[ContentNode] = None

    def _commit(title: str, page: Optional[str]) -> None:
        nonlocal current_part, current_top
        title = re.sub(r"\.{2,}", " ", title.strip())
        title = re.sub(r"\s+", " ", title).strip()
        if not title:
            return

        if _PART_RE.match(title):
            node = ContentNode(title=title, page=page, level=0)
            root.add_child(node)
            current_part = node
            current_top  = None
            return

        if _TOP_LEVEL_RE.match(title):
            parent = current_part if current_part is not None else root
            level  = 1 if current_part is not None else 0
            node   = ContentNode(title=title, page=page, level=level)
            parent.add_child(node)
            current_top = node
            return

        if (_SUB_NUMBER_RE.match(title) or _SUB_SIMPLE_NUMBER_RE.match(title)) and current_top is not None:
            node = ContentNode(title=title, page=page, level=current_top.level + 1)
            current_top.add_child(node)
            return

        parent = current_part if current_part is not None else root
        level  = 1 if current_part is not None else 0
        node   = ContentNode(title=title, page=page, level=level)
        parent.add_child(node)
        current_top = node

    for entry in _merge_wrapped_lines(lines):
        matches = list(_TOC_LINE_RE.finditer(entry))
        if not matches:
            if _BARE_STRUCTURAL_RE.match(entry):
                _commit(entry, None)
            continue
        for m in matches:
            _commit(m.group("title"), m.group("page").strip())

    return root


def _scan_title_and_toc(filepath: str) -> Tuple[str, List[str]]:
    if not os.path.isfile(filepath):
        raise IcaoParseError(f"File không tồn tại: {filepath}")

    header_lines: List[str] = []
    toc_lines:    List[str] = []
    in_toc          = False
    toc_start_found = False
    toc_end_found   = False

    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        for i, raw_line in enumerate(f):
            line     = raw_line.rstrip("\n").rstrip("\r")
            stripped = line.strip()

            if i < MAX_HEADER_LINES:
                header_lines.append(line)

            if not toc_end_found:
                if not in_toc:
                    if _TOC_START_RE.match(stripped):
                        in_toc = True
                        toc_start_found = True
                else:
                    if _TOC_END_RE.match(stripped):
                        toc_end_found = True
                    else:
                        toc_lines.append(line)

            if i >= MAX_HEADER_LINES - 1 and toc_end_found:
                break

    title = _extract_title_from_header_lines(header_lines, filepath)

    if not toc_start_found:
        raise IcaoParseError(f"Không tìm thấy 'CONTENTS' trong file: {filepath}")
    if not toc_end_found:
        raise IcaoParseError(f"Không tìm thấy dòng kết thúc ToC trong file: {filepath}")

    return title, toc_lines


def parse_table_of_contents(filepath: str) -> Tuple[str, ContentNode]:
    """
    Parse mục lục của 1 file ICAO Annex markdown thành cây phân cấp.
    """
    title, toc_lines = _scan_title_and_toc(filepath)
    root = _parse_toc_lines(toc_lines)
    return title, root


# =============================================================================
# ── PHẦN 4: VISUALIZE / TREE OUTPUT ─────────────────────────────────────────
# =============================================================================

def _print_node(node: ContentNode, prefix: str, is_last: bool) -> None:
    connector = "└── " if is_last else "├── "
    page_str  = f"  (p. {node.page})" if node.page else ""
    print(f"{prefix}{connector}{node.title}{page_str}")

    child_prefix = prefix + ("    " if is_last else "│   ")
    for idx, child in enumerate(node.children):
        _print_node(child, child_prefix, idx == len(node.children) - 1)


def visualize_tree(root: ContentNode, title: Optional[str] = None) -> None:
    """In cây phân cấp ra console dạng text-tree."""
    if title:
        print(f"📘 {title}")
        print("=" * (len(title) + 3))

    for idx, child in enumerate(root.children):
        _print_node(child, prefix="", is_last=(idx == len(root.children) - 1))


def tree_to_text(root: ContentNode, title: Optional[str] = None) -> str:
    """Giống visualize_tree() nhưng trả về string."""
    lines: List[str] = []
    if title:
        lines.append(f"📘 {title}")
        lines.append("=" * (len(title) + 3))

    def _collect(node: ContentNode, prefix: str, is_last: bool) -> None:
        connector = "└── " if is_last else "├── "
        page_str  = f"  (p. {node.page})" if node.page else ""
        lines.append(f"{prefix}{connector}{node.title}{page_str}")
        child_prefix = prefix + ("    " if is_last else "│   ")
        for idx, child in enumerate(node.children):
            _collect(child, child_prefix, idx == len(node.children) - 1)

    for idx, child in enumerate(root.children):
        _collect(child, "", idx == len(root.children) - 1)

    return "\n".join(lines)


# =============================================================================
# ── PHẦN 5: TEST PARSER (batch visualize, ghi .txt) ─────────────────────────
# =============================================================================

def test_all_annex_files(folder_path: str, verbose: bool = True) -> dict:
    """
    Quét tất cả file .md, parse title + ToC, ghi .txt tóm tắt cho từng file.
    """
    if not os.path.isdir(folder_path):
        raise IcaoParseError(f"Thư mục không tồn tại: {folder_path}")

    md_files = sorted(
        f for f in os.listdir(folder_path)
        if f.lower().endswith(".md") and os.path.isfile(os.path.join(folder_path, f))
    )

    report = {"total": len(md_files), "success": [], "failed": []}

    if verbose:
        print(f"🔍 Tìm thấy {len(md_files)} file .md trong: {folder_path}")

    for filename in md_files:
        filepath    = os.path.join(folder_path, filename)
        stem        = os.path.splitext(filename)[0]
        output_path = os.path.join(folder_path, f"{stem}.txt")

        if verbose:
            print(f"   Đang xử lý {filename}...", end=" ")

        out_lines: List[str] = [f"📄 File: {filename}", "-" * 80]

        try:
            title, root     = parse_table_of_contents(filepath)
            top_level_count = len(root.children)

            out_lines.append(f"✅ Title: {title}")
            out_lines.append(f"✅ Số mục cấp cao nhất: {top_level_count}")
            out_lines.append("")
            out_lines.append(tree_to_text(root, title=title))

            with open(output_path, "w", encoding="utf-8") as f:
                f.write("\n".join(out_lines) + "\n")

            if verbose:
                print("OK")

            report["success"].append({
                "file":            filename,
                "title":           title,
                "top_level_count": top_level_count,
                "output_file":     output_path,
            })

        except IcaoParseError as e:
            out_lines.append(f"❌ Lỗi parse: {e}")
            with open(output_path, "w", encoding="utf-8") as f:
                f.write("\n".join(out_lines) + "\n")
            if verbose:
                print(f"Lỗi parse: {e}")
            report["failed"].append({"file": filename, "error": str(e), "output_file": output_path})

        except Exception as e:
            out_lines.append(f"❌ Lỗi không xác định: {e}")
            with open(output_path, "w", encoding="utf-8") as f:
                f.write("\n".join(out_lines) + "\n")
            if verbose:
                print(f"Lỗi không xác định: {e}")
            report["failed"].append({"file": filename, "error": f"Unexpected: {e}", "output_file": output_path})

    # Ghi file tổng kết
    summary_lines: List[str] = [
        f"📊 TỔNG KẾT: {len(report['success'])}/{report['total']} file parse thành công, "
        f"{len(report['failed'])} file lỗi.",
    ]
    if report["failed"]:
        summary_lines.append("")
        summary_lines.append("Danh sách file lỗi:")
        for item in report["failed"]:
            summary_lines.append(f"   - {item['file']}: {item['error']}")

    summary_path = os.path.join(folder_path, "_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("\n".join(summary_lines) + "\n")

    if verbose:
        print(f"📊 {len(report['success'])}/{report['total']} thành công, {len(report['failed'])} lỗi. "
              f"Xem chi tiết: {summary_path}")

    return report


# =============================================================================
# ── PHẦN 6: FOOTER DETECTOR ─────────────────────────────────────────────────
# =============================================================================

_DATE_RE = re.compile(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b")

_FOOTER_PAGE_PATTERNS: List[Tuple[str, re.Pattern]] = [
    ("roman_paren",  re.compile(r"\(([ivxlcIVXLC]{2,})\)")),
    ("attachment",   re.compile(r"\b(ATT\s+[A-Z]-\d+)\b",  re.IGNORECASE)),
    ("appendix",     re.compile(r"\b(APP\s+\d+-\d+)\b",    re.IGNORECASE)),
    ("part_complex", re.compile(r"\b([IVXivx]{1,5}[A-Z]?-\d+-\d+)\b")),
    ("chap_page",    re.compile(r"\b(\d{1,3}-\d{1,3})\b")),
    ("bare_int",     re.compile(r"(?<![/\d])(\d{1,3})(?![/\d])")),
]


def _extract_page_from_footer_line(line: str) -> Optional[str]:
    clean = _DATE_RE.sub("", line)

    for kind, pat in _FOOTER_PAGE_PATTERNS:
        m = pat.search(clean)
        if m:
            token = m.group(1).strip()
            if kind == "bare_int":
                try:
                    n = int(token)
                    if n < 1 or n > 9999:
                        continue
                except ValueError:
                    continue
            return token
    return None


def detect_footer_positions(filepath: str) -> List[Tuple[int, str]]:
    """
    Trả về list (line_index, page_token) cho mỗi dòng footer trong file.
    """
    results: List[Tuple[int, str]] = []
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        for idx, raw_line in enumerate(f):
            line = raw_line.rstrip("\n").rstrip("\r")
            if not _DATE_RE.search(line):
                continue
            page = _extract_page_from_footer_line(line)
            if page:
                results.append((idx, page))
    return results


# =============================================================================
# ── PHẦN 7: PAGE TOKEN → INDEX MAPPING ──────────────────────────────────────
# =============================================================================

def _normalize_page(page: str) -> str:
    return re.sub(r"\s+", "", page.lower())


def build_page_to_line_map(footer_positions: List[Tuple[int, str]]) -> Dict[str, int]:
    """
    Từ list (line_idx, page_token) → dict {normalized_page: line_idx}.
    """
    mapping: Dict[str, int] = {}
    for line_idx, page in footer_positions:
        mapping[_normalize_page(page)] = line_idx
    return mapping


# =============================================================================
# ── PHẦN 8: FLATTEN TOC TREE → SEGMENTS ─────────────────────────────────────
# =============================================================================

@dataclass
class Segment:
    """Một đoạn nội dung cần extract: metadata + page range."""
    document:   str
    part:       Optional[str]
    chapter:    Optional[str]
    section:    Optional[str]
    page_start: Optional[str]
    page_end:   Optional[str]


def flatten_toc_to_segments(root: ContentNode, title: str) -> List[Segment]:
    """
    Duyệt cây TOC và tạo list Segment theo thứ tự xuất hiện trong tài liệu.
    """
    segments: List[Segment] = []

    def _walk(
        node: ContentNode,
        current_part:    Optional[str],
        current_chapter: Optional[str],
    ) -> None:
        title_clean = node.title.strip()
        new_part    = current_part
        new_chapter = current_chapter

        if _PART_RE.match(title_clean):
            new_part    = title_clean
            new_chapter = None
        elif _TOP_LEVEL_RE.match(title_clean):
            new_chapter = title_clean

        if node.children:
            for child in node.children:
                _walk(child, new_part, new_chapter)
        else:
            is_structural = bool(
                _PART_RE.match(title_clean) or _TOP_LEVEL_RE.match(title_clean)
            )
            segments.append(Segment(
                document   = title,
                part       = new_part,
                chapter    = new_chapter,
                section    = None if is_structural else title_clean,
                page_start = node.page,
                page_end   = None,
            ))

    for child in root.children:
        _walk(child, None, None)

    for i in range(len(segments) - 1):
        segments[i].page_end = segments[i + 1].page_start

    return segments


# =============================================================================
# ── PHẦN 9: CONTENT EXTRACTOR ────────────────────────────────────────────────
# =============================================================================

def _find_toc_end_line(filepath: str) -> int:
    in_toc = False
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        for idx, raw_line in enumerate(f):
            stripped = raw_line.strip()
            if not in_toc:
                if _TOC_START_RE.match(stripped):
                    in_toc = True
            else:
                if _TOC_END_RE.match(stripped):
                    return idx
    return 0


def read_all_lines(filepath: str) -> List[str]:
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        return [line.rstrip("\n").rstrip("\r") for line in f]


def _find_prev_footer_line(
    footer_positions: List[Tuple[int, str]],
    page_start:       Optional[str],
    page_map:         Dict[str, int],
    toc_end_line:     int,
) -> int:
    if page_start is None:
        return toc_end_line

    norm = _normalize_page(page_start)
    if norm not in page_map:
        return toc_end_line

    target_line = page_map[norm]

    prev_line = toc_end_line
    for line_idx, _ in footer_positions:
        if line_idx < target_line:
            prev_line = line_idx
        else:
            break

    return prev_line


# =============================================================================
# ── PHẦN 10: ORCHESTRATOR CHÍNH ──────────────────────────────────────────────
# =============================================================================

def extract_sections_to_json(filepath: str, output_path: Optional[str] = None) -> List[dict]:
    """
    Parse file markdown ICAO Annex, cắt nội dung theo từng subsection và
    trả về list dict. Ghi ra JSON nếu output_path được cung cấp.
    """
    title, toc_root = parse_table_of_contents(filepath)
    segments = flatten_toc_to_segments(toc_root, title)
    footer_positions = detect_footer_positions(filepath)
    page_map         = build_page_to_line_map(footer_positions)
    toc_end_line     = _find_toc_end_line(filepath)
    all_lines        = read_all_lines(filepath)
    file_total_lines = len(all_lines)

    records: List[dict] = []

    for seg in segments:
        prev_footer_line = _find_prev_footer_line(
            footer_positions, seg.page_start, page_map, toc_end_line
        )

        start_line = prev_footer_line + 1

        norm_end = _normalize_page(seg.page_end) if seg.page_end else None
        if norm_end and norm_end in page_map:
            end_line = page_map[norm_end]
        else:
            end_line = file_total_lines - 1

        start_line = max(start_line, toc_end_line + 1)
        end_line   = min(end_line, file_total_lines - 1)

        if start_line > end_line:
            content = ""
        else:
            content = "\n".join(all_lines[start_line: end_line + 1]).strip()

        records.append({
            "document":   seg.document,
            "part":       seg.part,
            "chapter":    seg.chapter,
            "section":    seg.section,
            "page_start": seg.page_start,
            "page_end":   seg.page_end,
            "content":    content,
        })

    if output_path:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=2)

    return records


# =============================================================================
# ── PHẦN 11: BATCH PROCESSOR ─────────────────────────────────────────────────
# =============================================================================

def process_all_annex_files(
    folder_path:   str,
    output_folder: Optional[str] = None,
    verbose:       bool          = True,
) -> dict:
    """
    Quét tất cả file .md trong folder_path, extract → JSON riêng từng file.
    """
    if not os.path.isdir(folder_path):
        raise IcaoParseError(f"Thư mục không tồn tại: {folder_path}")

    out_dir = output_folder or folder_path
    os.makedirs(out_dir, exist_ok=True)

    md_files = sorted(
        f for f in os.listdir(folder_path)
        if f.lower().endswith(".md")
        and os.path.isfile(os.path.join(folder_path, f))
    )

    report = {"total": len(md_files), "success": [], "failed": []}

    iterator = tqdm(md_files, desc="Xử lý ICAO Annex", unit="file") if verbose else md_files

    for filename in iterator:
        filepath    = os.path.join(folder_path, filename)
        stem        = os.path.splitext(filename)[0]
        output_path = os.path.join(out_dir, f"{stem}.json")

        if verbose:
            iterator.set_postfix_str(filename[:50])  # type: ignore[union-attr]

        try:
            records = extract_sections_to_json(filepath, output_path=output_path)
            report["success"].append({
                "file":         filename,
                "output_file":  output_path,
                "record_count": len(records),
            })
        except IcaoParseError as e:
            report["failed"].append({"file": filename, "error": str(e)})
            if verbose:
                tqdm.write(f"  ❌ {filename}: {e}")
        except Exception as e:
            report["failed"].append({"file": filename, "error": f"Unexpected: {e}"})
            if verbose:
                tqdm.write(f"  ❌ {filename}: Unexpected error: {e}")

    summary_path = os.path.join(out_dir, "_extraction_summary.txt")
    _write_extraction_summary(report, folder_path, out_dir, summary_path)

    if verbose:
        print(f"\n📊 {len(report['success'])}/{report['total']} thành công, "
              f"{len(report['failed'])} lỗi. Summary: {summary_path}")

    return report


def _write_extraction_summary(
    report: dict,
    input_folder: str,
    output_folder: str,
    summary_path: str,
) -> None:
    """Ghi file tổng kết extraction ra đĩa."""
    lines = [
        "TỔNG KẾT EXTRACTION",
        "====================",
        f"Thư mục input : {input_folder}",
        f"Thư mục output: {output_folder}",
        f"Tổng file     : {report['total']}",
        f"Thành công    : {len(report['success'])}",
        f"Lỗi           : {len(report['failed'])}",
        "",
    ]
    if report["success"]:
        lines.append("Files thành công:")
        for item in report["success"]:
            lines.append(
                f"  ✅ {item['file']} → {item['record_count']} records → {item['output_file']}"
            )
    if report["failed"]:
        lines.append("")
        lines.append("Files lỗi:")
        for item in report["failed"]:
            lines.append(f"  ❌ {item['file']}: {item['error']}")

    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


# =============================================================================
# ── PHẦN 12: MERGE JSON OUTPUTS ──────────────────────────────────────────────
# =============================================================================

def merge_json_outputs(
    json_folder: str,
    output_file: Optional[str] = None,
    verbose:     bool          = True,
) -> int:
    """
    Gộp tất cả file .json trong json_folder (bỏ qua _extraction_summary.txt
    và file output chính nếu trùng tên) thành 1 file JSON duy nhất.

    Mỗi record được bổ sung thêm trường ``"source_file"`` để truy vết nguồn.

    Args:
        json_folder: Thư mục chứa các file JSON đã extract.
        output_file: Đường dẫn file output (mặc định: <json_folder>/_all_records.json).
        verbose:     In tiến trình ra console.

    Returns:
        Tổng số record đã gộp.
    """
    if not os.path.isdir(json_folder):
        raise IcaoParseError(f"Thư mục không tồn tại: {json_folder}")

    out_file = output_file or os.path.join(json_folder, "_all_records.json")

    json_files = sorted(
        f for f in os.listdir(json_folder)
        if f.lower().endswith(".json")
        and os.path.isfile(os.path.join(json_folder, f))
        and os.path.abspath(os.path.join(json_folder, f)) != os.path.abspath(out_file)
        and not f.startswith("_")
    )

    if verbose:
        print(f"🔗 Đang gộp {len(json_files)} file JSON từ: {json_folder}")

    all_records: List[dict] = []

    for filename in json_files:
        filepath = os.path.join(json_folder, filename)
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, list):
                if verbose:
                    print(f"  ⚠️  Bỏ qua {filename}: không phải list JSON")
                continue
            for rec in data:
                rec["source_file"] = filename
            all_records.extend(data)
            if verbose:
                print(f"  ✅ {filename}: {len(data)} records")
        except (json.JSONDecodeError, OSError) as e:
            if verbose:
                print(f"  ❌ {filename}: {e}")

    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(all_records, f, ensure_ascii=False, indent=2)

    if verbose:
        print(f"\n✅ Đã gộp {len(all_records)} records → {out_file}")

    return len(all_records)


# =============================================================================
# ── PHẦN 13: VALIDATE EXTRACTION RESULTS ────────────────────────────────────
# =============================================================================

def validate_extraction_results(
    json_folder: str,
    verbose:     bool = True,
) -> dict:
    """
    Kiểm tra chất lượng các file JSON đã extract trong json_folder.

    Phân tích cho từng file:
    - Tổng số records
    - Records có content rỗng (có thể bị miss khi detect footer)
    - Records có content quá ngắn (< 50 ký tự, nghi ngờ lỗi cắt)
    - Records thiếu page_start
    - Phân bổ document/part/chapter

    Returns:
        {
            "total_files":   int,
            "total_records": int,
            "files": [
                {
                    "file":            str,
                    "records":         int,
                    "empty_content":   int,
                    "short_content":   int,   # < 50 chars
                    "missing_page":    int,
                    "empty_pct":       float, # % records rỗng
                }
            ],
            "global": {
                "total_empty":   int,
                "total_short":   int,
                "total_missing_page": int,
                "empty_pct":     float,
            }
        }
    """
    if not os.path.isdir(json_folder):
        raise IcaoParseError(f"Thư mục không tồn tại: {json_folder}")

    json_files = sorted(
        f for f in os.listdir(json_folder)
        if f.lower().endswith(".json")
        and os.path.isfile(os.path.join(json_folder, f))
        and not f.startswith("_")
    )

    if verbose:
        print(f"🔍 Đang validate {len(json_files)} file JSON trong: {json_folder}")

    file_stats = []
    g_total    = 0
    g_empty    = 0
    g_short    = 0
    g_missing  = 0

    for filename in json_files:
        filepath = os.path.join(json_folder, filename)
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            if verbose:
                print(f"  ❌ Không đọc được {filename}: {e}")
            continue

        if not isinstance(data, list):
            continue

        n_total   = len(data)
        n_empty   = sum(1 for r in data if not r.get("content", "").strip())
        n_short   = sum(
            1 for r in data
            if r.get("content", "").strip() and len(r.get("content", "").strip()) < 50
        )
        n_missing = sum(1 for r in data if not r.get("page_start"))
        empty_pct = round(n_empty / n_total * 100, 1) if n_total else 0.0

        stat = {
            "file":          filename,
            "records":       n_total,
            "empty_content": n_empty,
            "short_content": n_short,
            "missing_page":  n_missing,
            "empty_pct":     empty_pct,
        }
        file_stats.append(stat)

        g_total   += n_total
        g_empty   += n_empty
        g_short   += n_short
        g_missing += n_missing

        if verbose:
            flag = "⚠️ " if empty_pct > 20 else "✅"
            print(
                f"  {flag} {filename}: {n_total} records | "
                f"rỗng={n_empty} ({empty_pct}%) | "
                f"ngắn={n_short} | thiếu page={n_missing}"
            )

    g_empty_pct = round(g_empty / g_total * 100, 1) if g_total else 0.0

    summary = {
        "total_files":   len(file_stats),
        "total_records": g_total,
        "files":         file_stats,
        "global": {
            "total_empty":        g_empty,
            "total_short":        g_short,
            "total_missing_page": g_missing,
            "empty_pct":          g_empty_pct,
        },
    }

    if verbose:
        print(
            f"\n📊 Tổng kết: {len(file_stats)} files | {g_total} records | "
            f"rỗng={g_empty} ({g_empty_pct}%) | ngắn={g_short} | thiếu page={g_missing}"
        )

    return summary


# =============================================================================
# ── PHẦN 14: RUN FULL (EXTRACT + MERGE + VALIDATE) ───────────────────────────
# =============================================================================

def run_full_extraction(
    folder_path:     str,
    output_folder:   Optional[str] = None,
    do_merge:        bool          = True,
    do_validate:     bool          = True,
    merge_file:      Optional[str] = None,
    verbose:         bool          = True,
) -> dict:
    """
    Chạy toàn bộ pipeline cho 1 folder ICAO Annex:
        1. Extract tất cả .md → JSON riêng từng file  (process_all_annex_files)
        2. [tuỳ chọn] Merge tất cả JSON → 1 file gộp (merge_json_outputs)
        3. [tuỳ chọn] Validate chất lượng JSON output (validate_extraction_results)

    Args:
        folder_path:   Thư mục chứa file .md nguồn.
        output_folder: Thư mục lưu JSON output (mặc định = folder_path).
        do_merge:      Có gộp JSON thành 1 file không (mặc định True).
        do_validate:   Có chạy validate không (mặc định True).
        merge_file:    Đường dẫn file merge output (mặc định _all_records.json).
        verbose:       In tiến trình.

    Returns:
        {
            "extraction": <report từ process_all_annex_files>,
            "merge":      {"output_file": str, "total_records": int} | None,
            "validation": <report từ validate_extraction_results> | None,
        }
    """
    result: dict = {"extraction": None, "merge": None, "validation": None}

    out_dir = output_folder or folder_path
    os.makedirs(out_dir, exist_ok=True)

    # ── Bước 1: Extract ──────────────────────────────────────────────────────
    if verbose:
        print("=" * 60)
        print("📥 BƯỚC 1/3: EXTRACT SECTIONS → JSON")
        print("=" * 60)

    extraction_report = process_all_annex_files(
        folder_path=folder_path,
        output_folder=out_dir,
        verbose=verbose,
    )
    result["extraction"] = extraction_report

    # ── Bước 2: Merge ────────────────────────────────────────────────────────
    if do_merge:
        if verbose:
            print("\n" + "=" * 60)
            print("🔗 BƯỚC 2/3: MERGE TẤT CẢ JSON → 1 FILE")
            print("=" * 60)

        out_merge = merge_file or os.path.join(out_dir, "_all_records.json")
        total_merged = merge_json_outputs(
            json_folder=out_dir,
            output_file=out_merge,
            verbose=verbose,
        )
        result["merge"] = {
            "output_file":   out_merge,
            "total_records": total_merged,
        }

    # ── Bước 3: Validate ─────────────────────────────────────────────────────
    if do_validate:
        if verbose:
            print("\n" + "=" * 60)
            print("🔎 BƯỚC 3/3: VALIDATE CHẤT LƯỢNG JSON")
            print("=" * 60)

        validation_report = validate_extraction_results(
            json_folder=out_dir,
            verbose=verbose,
        )
        result["validation"] = validation_report

        # Ghi validate report ra file
        validate_out = os.path.join(out_dir, "_validation_report.json")
        with open(validate_out, "w", encoding="utf-8") as f:
            json.dump(validation_report, f, ensure_ascii=False, indent=2)
        if verbose:
            print(f"📝 Validation report → {validate_out}")

    # ── Tóm tắt cuối ─────────────────────────────────────────────────────────
    if verbose:
        print("\n" + "=" * 60)
        print("🏁 HOÀN THÀNH RUN-FULL")
        print("=" * 60)
        ext = result["extraction"]
        print(f"  Extract  : {len(ext['success'])}/{ext['total']} files thành công")
        if result["merge"]:
            print(f"  Merge    : {result['merge']['total_records']} records → {result['merge']['output_file']}")
        if result["validation"]:
            v = result["validation"]["global"]
            print(
                f"  Validate : {result['validation']['total_records']} records | "
                f"rỗng={v['total_empty']} ({v['empty_pct']}%)"
            )

    return result


# =============================================================================
# ── CLI ───────────────────────────────────────────────────────────────────────
# =============================================================================

_HELP_TEXT = """
icao_parser_extractor.py  —  ICAO Annex Markdown → JSON pipeline

CÁCH DÙNG:
  python icao_parser_extractor.py <command> [args] [options]

COMMANDS:
  --parse     <folder>              Parse TOC + ghi .txt (không extract content)
  --extract   <file.md> [out.json]  Extract 1 file → JSON
  --batch     <folder> [out_folder] Extract toàn bộ folder → JSON riêng từng file
  --full      <folder> [out_folder] Extract + Merge + Validate toàn bộ folder  ← RUN FULL
  --merge     <json_folder> [out]   Gộp tất cả .json thành 1 file
  --validate  <json_folder>         Kiểm tra chất lượng JSON đã extract
  --help / -h                       Hiện hướng dẫn này

OPTIONS (dùng với --full):
  --no-merge      Bỏ bước merge
  --no-validate   Bỏ bước validate

VÍ DỤ:
  # Extract 1 file
  python icao_parser_extractor.py --extract data/annex1.md out/annex1.json

  # Extract toàn bộ folder, mỗi file 1 JSON riêng
  python icao_parser_extractor.py --batch data/annexes/ out/json/

  # Chạy full pipeline (extract + merge + validate)
  python icao_parser_extractor.py --full data/annexes/ out/json/

  # Chỉ merge các JSON đã có
  python icao_parser_extractor.py --merge out/json/ out/all.json

  # Chỉ validate
  python icao_parser_extractor.py --validate out/json/
"""


def _print_help() -> None:
    print(_HELP_TEXT.strip())


def main(argv: Optional[List[str]] = None) -> int:
    """
    Entry point CLI. Trả về exit code (0 = OK, 1 = lỗi).
    """
    args = argv if argv is not None else sys.argv[1:]

    if not args or args[0] in ("--help", "-h"):
        _print_help()
        return 0

    cmd = args[0]

    # ── --parse ───────────────────────────────────────────────────────────────
    if cmd == "--parse":
        folder = args[1] if len(args) > 1 else "."
        try:
            test_all_annex_files(folder)
        except IcaoParseError as e:
            print(f"❌ {e}")
            return 1
        return 0

    # ── --extract ─────────────────────────────────────────────────────────────
    if cmd == "--extract":
        if len(args) < 2:
            print("❌ Thiếu tham số: --extract <file.md> [out.json]")
            return 1
        filepath = args[1]
        out_path = args[2] if len(args) > 2 else os.path.splitext(filepath)[0] + ".json"
        try:
            records = extract_sections_to_json(filepath, output_path=out_path)
            print(f"✅ {len(records)} records → {out_path}")
        except IcaoParseError as e:
            print(f"❌ {e}")
            return 1
        return 0

    # ── --batch ───────────────────────────────────────────────────────────────
    if cmd == "--batch":
        if len(args) < 2:
            print("❌ Thiếu tham số: --batch <folder> [out_folder]")
            return 1
        folder     = args[1]
        out_folder = args[2] if len(args) > 2 else None
        try:
            report = process_all_annex_files(folder, output_folder=out_folder, verbose=True)
            return 0 if not report["failed"] else 1
        except IcaoParseError as e:
            print(f"❌ {e}")
            return 1

    # ── --full ────────────────────────────────────────────────────────────────
    if cmd == "--full":
        if len(args) < 2:
            print("❌ Thiếu tham số: --full <folder> [out_folder]")
            return 1
        folder     = args[1]
        out_folder = args[2] if len(args) > 2 else None
        rest_flags = args[3:]
        do_merge    = "--no-merge"    not in rest_flags
        do_validate = "--no-validate" not in rest_flags
        try:
            result = run_full_extraction(
                folder_path=folder,
                output_folder=out_folder,
                do_merge=do_merge,
                do_validate=do_validate,
                verbose=True,
            )
            return 0 if not result["extraction"]["failed"] else 1
        except IcaoParseError as e:
            print(f"❌ {e}")
            return 1

    # ── --merge ───────────────────────────────────────────────────────────────
    if cmd == "--merge":
        if len(args) < 2:
            print("❌ Thiếu tham số: --merge <json_folder> [out_file]")
            return 1
        json_folder = args[1]
        out_file    = args[2] if len(args) > 2 else None
        try:
            merge_json_outputs(json_folder, output_file=out_file, verbose=True)
        except IcaoParseError as e:
            print(f"❌ {e}")
            return 1
        return 0

    # ── --validate ────────────────────────────────────────────────────────────
    if cmd == "--validate":
        if len(args) < 2:
            print("❌ Thiếu tham số: --validate <json_folder>")
            return 1
        json_folder = args[1]
        try:
            validate_extraction_results(json_folder, verbose=True)
        except IcaoParseError as e:
            print(f"❌ {e}")
            return 1
        return 0

    # ── Legacy: path trực tiếp (backward-compat với CLI cũ) ──────────────────
    target = args[0]
    output = args[1] if len(args) > 1 else None

    if os.path.isdir(target):
        # Folder không có flag rõ ràng → chạy --batch (hành vi cũ)
        try:
            process_all_annex_files(target, output_folder=output, verbose=True)
        except IcaoParseError as e:
            print(f"❌ {e}")
            return 1
        return 0

    if os.path.isfile(target):
        out_path = output or (os.path.splitext(target)[0] + ".json")
        try:
            records = extract_sections_to_json(target, output_path=out_path)
            print(f"✅ {len(records)} records → {out_path}")
        except IcaoParseError as e:
            print(f"❌ {e}")
            return 1
        return 0

    print(f"❌ Không nhận ra lệnh hoặc không tìm thấy: {target}")
    print("   Chạy --help để xem hướng dẫn.")
    return 1


if __name__ == "__main__":
    sys.exit(main())