#!/usr/bin/env python3
"""
eval_retrieval.py
==================
Đánh giá hiệu suất retrieval của FAISS index (embedding BAAI/bge-m3, xây
dựng bởi faiss_indexer.py) trên tập câu hỏi test_question.json.

Cách đánh giá — PHÂN CẤP metadata:
    document -> part -> chapter -> section -> page

    Với mỗi chunk retrieve được, ta so khớp lần lượt từ cấp thô (document)
    tới cấp mịn (page). Một cấp CHỈ được tính là "đúng" nếu:
        (a) chính cấp đó khớp với ground-truth, VÀ
        (b) TẤT CẢ các cấp thô hơn phía trước cũng đã khớp (cascade).
    Nếu ground-truth không có giá trị ở một cấp nào đó (null, ví dụ nhiều
    Annex không có "part"), cấp đó được coi là "không áp dụng" và không
    làm gãy chuỗi cascade.

Metric tính cho MỖI cấp (document/part/chapter/section/page):
    - Accuracy@1 (= Recall@1): retrieved top-1 có khớp cascade không.
    - Recall@K (K tuỳ chọn, mặc định 1/3/5/10): trong top-K có ÍT NHẤT
      1 chunk khớp cascade tới cấp đó không.
    - MRR: Mean Reciprocal Rank của chunk khớp cascade đầu tiên.
    - nDCG@K: đánh giá có tính đến thứ hạng của TẤT CẢ chunk khớp trong top-K.

Knowledge Graph (tuỳ chọn, --use-kg):
    Với các câu hỏi bị retrieve SAI document ở top-1, dùng KG (Neo4j, xây
    bởi build_kg.py) để kiểm tra xem document ground-truth và document bị
    retrieve nhầm có liên kết REFERENCES với nhau không. Nhờ đó phân loại
    lỗi thành 2 nhóm:
        - "Nhầm document liên quan" (2 document có tham chiếu nhau trong KG,
          nội dung dễ gây nhầm lẫn ngữ nghĩa — ví dụ Annex 6 tham chiếu
          DO-178C) -> lỗi retrieval "chấp nhận được", gợi ý cần re-rank
          hoặc chunk nhỏ hơn.
        - "Nhầm hoàn toàn không liên quan" -> lỗi retrieval nghiêm trọng
          hơn, đáng để điều tra riêng (embedding kém, câu hỏi mơ hồ...).

Output (lưu vào --out_dir, mặc định retrieve_result/):
    - eval_report.txt              : báo cáo tổng kết dạng text.
    - eval_summary.json            : toàn bộ metric dạng JSON (để dùng lại).
    - per_question_results.json    : chi tiết từng câu hỏi + top-K retrieved.
    - recall_by_level.png          : Recall@K theo từng cấp metadata.
    - mrr_ndcg_by_level.png        : MRR & nDCG@K theo từng cấp.
    - hierarchical_funnel.png      : biểu đồ "phễu" độ chính xác giảm dần
                                      theo phân cấp (Top-1 vs Recall@K_max).
    - document_confusion_top.png   : top các cặp (ground-truth -> retrieved)
                                      bị nhầm document nhiều nhất.
    - kg_error_breakdown.png       : (nếu --use-kg) tỉ lệ lỗi document liên
                                      quan / không liên quan theo KG.

Cài đặt thư viện cần thiết:
    pip install faiss-cpu FlagEmbedding numpy matplotlib tqdm --break-system-packages
    # (tuỳ chọn, nếu dùng --use-kg)
    pip install neo4j --break-system-packages

Usage:
    python eval_retrieval.py test_question.json \\
        --faiss_dir faiss_store --out_dir retrieve_result --top_k 5

    # Kèm phân tích lỗi document-level bằng Knowledge Graph:
    python eval_retrieval.py test_question.json --use-kg \\
        --neo4j-password yourpass

Lưu ý: script này import get_device() và load_bge_m3() TRỰC TIẾP từ
faiss_indexer.py để đảm bảo câu hỏi được embedding CÙNG một cách với lúc
index (cùng model, cùng cấu hình fp16/device). Vì vậy eval_retrieval.py
phải được đặt CÙNG THƯ MỤC với faiss_indexer.py.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from tqdm import tqdm

# Ép stdout/stderr dùng UTF-8 (tránh lỗi khi redirect ra file trên Windows)
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

import matplotlib
matplotlib.use("Agg")  # headless: không cần màn hình, chỉ lưu file PNG
import matplotlib.pyplot as plt

# ── Tái sử dụng load model / chọn device từ faiss_indexer.py (bắt buộc
#    phải nằm cùng thư mục) để đảm bảo câu hỏi được embed đúng như lúc
#    build index ────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from faiss_indexer import get_device, load_bge_m3
except ImportError as e:
    print(
        "❌ Không import được faiss_indexer.py (get_device/load_bge_m3).\n"
        "   eval_retrieval.py cần được đặt CÙNG THƯ MỤC với faiss_indexer.py.\n"
        f"   Chi tiết lỗi: {e}",
        file=sys.stderr,
    )
    raise

import faiss  # noqa: E402  (import sau khi set sys.path, không ảnh hưởng)


# =============================================================================
# ── HẰNG SỐ ───────────────────────────────────────────────────────────────
# =============================================================================

LEVELS = ["document", "part", "chapter", "section", "page"]
LEVEL_LABELS = {
    "document": "Document",
    "part": "Part",
    "chapter": "Chapter",
    "section": "Section",
    "page": "Page",
}
_PAGE_NUM_RE = re.compile(r"\d+")


# =============================================================================
# ── HÀM TIỆN ÍCH SO KHỚP METADATA (PHÂN CẤP) ────────────────────────────────
# =============================================================================

def norm(v) -> Optional[str]:
    """Chuẩn hoá 1 giá trị metadata: None/rỗng/"null" -> None, còn lại thì
    strip + gộp khoảng trắng."""
    if v is None:
        return None
    s = str(v).strip()
    if not s or s.lower() in ("none", "null", "n/a", "na"):
        return None
    return re.sub(r"\s+", " ", s)


def level_match(gt_val, meta_val) -> Optional[bool]:
    """So khớp 1 cấp metadata (không phải page).
    Trả về:
        None  -> ground-truth không có giá trị (không áp dụng cấp này)
        True  -> khớp (so sánh không phân biệt hoa/thường)
        False -> có ground-truth nhưng không khớp / chunk thiếu giá trị
    """
    g = norm(gt_val)
    if g is None:
        return None
    m = norm(meta_val)
    if m is None:
        return False
    return g.casefold() == m.casefold()


def _page_to_int(v) -> Optional[int]:
    """Lấy số nguyên đầu tiên xuất hiện trong page string (vd '1-1' -> 1,
    'A-12' -> 12). Trả None nếu không tìm được số nào (page kiểu chữ La Mã...)."""
    if v is None:
        return None
    m = _PAGE_NUM_RE.search(str(v))
    return int(m.group(0)) if m else None


def match_page(gt_start, gt_end, meta_start, meta_end) -> Optional[bool]:
    """So khớp cấp page bằng cách kiểm tra overlap giữa 2 khoảng trang.
    Trả None nếu ground-truth không có page nào."""
    if norm(gt_start) is None and norm(gt_end) is None:
        return None

    gs, ge = _page_to_int(gt_start), _page_to_int(gt_end)
    ms, me = _page_to_int(meta_start), _page_to_int(meta_end)

    if gs is None or ms is None:
        # Không parse được số (vd page dạng chữ La Mã) -> so sánh string thô
        return norm(gt_start) == norm(meta_start) and norm(gt_end) == norm(meta_end)

    if ge is None:
        ge = gs
    if me is None:
        me = ms
    return max(gs, ms) <= min(ge, me)  # có giao nhau giữa 2 khoảng trang


def evaluate_chunk(gt: dict, meta: dict) -> Tuple[Dict[str, bool], Dict[str, Optional[bool]]]:
    """So khớp 1 chunk retrieve được với ground-truth theo cascade.

    Trả về:
        cascade: dict level -> bool. cascade[level] = True nghĩa là chunk
                 này khớp ĐÚNG tới tận cấp `level` (mọi cấp thô hơn phía
                 trước cũng khớp hoặc không áp dụng).
        raw:     dict level -> Optional[bool]. Kết quả so khớp THÔ (chưa
                 cascade) của riêng từng cấp, None = ground-truth không có
                 giá trị ở cấp đó (không áp dụng).
    """
    raw = {
        "document": level_match(gt.get("document"), meta.get("document")),
        "part": level_match(gt.get("part"), meta.get("part")),
        "chapter": level_match(gt.get("chapter"), meta.get("chapter")),
        "section": level_match(gt.get("section"), meta.get("section")),
        "page": match_page(
            gt.get("page_start"), gt.get("page_end"),
            meta.get("page_start"), meta.get("page_end"),
        ),
    }

    cascade: Dict[str, bool] = {}
    ok = True
    for level in LEVELS:
        level_ok = raw[level]
        level_ok = True if level_ok is None else level_ok  # N/A => pass-through
        ok = ok and level_ok
        cascade[level] = ok

    return cascade, raw


# =============================================================================
# ── LOAD DỮ LIỆU ─────────────────────────────────────────────────────────────
# =============================================================================

def load_test_questions(path) -> List[dict]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON array trong {path}, got {type(data).__name__}")
    for i, r in enumerate(data):
        if not r.get("question"):
            raise ValueError(f"Câu hỏi thứ {i} thiếu field 'question'")
    return data


def load_faiss_store(faiss_dir: Path):
    index_path = faiss_dir / "index.faiss"
    meta_path = faiss_dir / "chunk_metadata.json"
    config_path = faiss_dir / "index_config.json"

    if not index_path.exists():
        raise FileNotFoundError(f"Không tìm thấy {index_path}")
    if not meta_path.exists():
        raise FileNotFoundError(f"Không tìm thấy {meta_path}")

    index = faiss.read_index(str(index_path))

    with open(meta_path, "r", encoding="utf-8") as f:
        meta_list = json.load(f)

    config = {}
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)

    if index.ntotal != len(meta_list):
        print(
            f"⚠️  Cảnh báo: index.ntotal ({index.ntotal}) != số chunk metadata "
            f"({len(meta_list)}). Kết quả tra metadata theo id có thể bị lệch.",
            file=sys.stderr,
        )

    return index, meta_list, config


# =============================================================================
# ── EMBEDDING CÂU HỎI & TRUY VẤN FAISS ──────────────────────────────────────
# =============================================================================

def embed_questions(questions: List[str], model, batch_size: int, max_length: int) -> np.ndarray:
    if not questions:
        return np.zeros((0, 0), dtype="float32")

    all_vecs = []
    for i in tqdm(range(0, len(questions), batch_size), desc="Embedding câu hỏi", unit="batch"):
        batch = questions[i:i + batch_size]
        out = model.encode(
            batch,
            batch_size=batch_size,
            max_length=max_length,
            return_dense=True,
            return_sparse=False,
            return_colbert_vecs=False,
        )
        all_vecs.append(np.asarray(out["dense_vecs"], dtype="float32"))

    vecs = np.vstack(all_vecs)
    faiss.normalize_L2(vecs)  # phải normalize giống lúc build index (cosine qua IP)
    return vecs


def search(index, query_vecs: np.ndarray, top_k: int):
    return index.search(query_vecs, top_k)


# =============================================================================
# ── METRIC CHUẨN: RECALL@K, MRR, nDCG@K (tính riêng cho từng cấp) ──────────
# =============================================================================

def ndcg_at_k(relevances: List[int], k: int) -> float:
    rel = relevances[:k]
    dcg = sum(r / math.log2(i + 2) for i, r in enumerate(rel))
    ideal = sorted(rel, reverse=True)
    idcg = sum(r / math.log2(i + 2) for i, r in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def compute_metrics(per_query_level_lists: Dict[str, List[List[bool]]],
                     recall_ks: List[int], ndcg_k: int) -> Dict[str, Dict[str, float]]:
    """
    per_query_level_lists[level] là list (1 phần tử / câu hỏi) của list
    bool theo rank (True nếu chunk ở rank đó khớp cascade tới `level`).
    """
    metrics: Dict[str, Dict[str, float]] = {}
    for level in LEVELS:
        lists = per_query_level_lists[level]
        n = len(lists) or 1
        level_metrics: Dict[str, float] = {}

        for k in recall_ks:
            hits = sum(1 for lst in lists if any(lst[:k]))
            level_metrics[f"recall@{k}"] = hits / n

        rr_sum = 0.0
        for lst in lists:
            for idx, m in enumerate(lst):
                if m:
                    rr_sum += 1.0 / (idx + 1)
                    break
        level_metrics["mrr"] = rr_sum / n

        ndcg_sum = sum(ndcg_at_k([1 if m else 0 for m in lst], ndcg_k) for lst in lists)
        level_metrics[f"ndcg@{ndcg_k}"] = ndcg_sum / n

        metrics[level] = level_metrics

    return metrics


# =============================================================================
# ── KNOWLEDGE GRAPH: PHÂN LOẠI LỖI DOCUMENT-LEVEL ──────────────────────────
# =============================================================================

class KGHelper:
    """Wrapper mỏng quanh Neo4j, chỉ dùng để hỏi 2 Document có REFERENCES
    nhau không (đồ thị được build sẵn bởi build_kg.py)."""

    def __init__(self, uri: str, user: str, password: str):
        from neo4j import GraphDatabase  # import mềm, chỉ cần khi --use-kg
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        self._cache: Dict[Tuple[str, str], bool] = {}
        # ping thử để fail sớm nếu không kết nối được
        with self.driver.session() as session:
            session.run("RETURN 1")

    def close(self) -> None:
        self.driver.close()

    def are_documents_related(self, doc_a: str, doc_b: str) -> bool:
        key = tuple(sorted((doc_a, doc_b)))
        if key in self._cache:
            return self._cache[key]
        query = (
            "MATCH (a:Document {name: $a})-[:REFERENCES]-(b:Document {name: $b}) "
            "RETURN count(*) AS c"
        )
        with self.driver.session() as session:
            rec = session.run(query, a=doc_a, b=doc_b).single()
            related = bool(rec and rec["c"] > 0)
        self._cache[key] = related
        return related


def classify_mismatches_with_kg(doc_mismatches: List[Tuple[Optional[str], Optional[str], int]],
                                 kg: KGHelper) -> Tuple[Dict[str, int], List[dict]]:
    counts = {"Nhầm document liên quan (có REFERENCES trong KG)": 0,
              "Nhầm document không liên quan": 0}
    detail = []
    for gt_doc, pred_doc, qi in doc_mismatches:
        related = bool(gt_doc and pred_doc and kg.are_documents_related(gt_doc, pred_doc))
        key = ("Nhầm document liên quan (có REFERENCES trong KG)" if related
               else "Nhầm document không liên quan")
        counts[key] += 1
        detail.append({
            "question_index": qi, "ground_truth_document": gt_doc,
            "predicted_document": pred_doc, "related_in_kg": related,
        })
    return counts, detail


# =============================================================================
# ── VISUALIZE ────────────────────────────────────────────────────────────────
# =============================================================================

def plot_recall_by_level(metrics, recall_ks, out_path):
    levels = LEVELS
    x = np.arange(len(levels))
    n_k = len(recall_ks)
    width = 0.8 / n_k

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.viridis(np.linspace(0.15, 0.85, n_k))
    for i, k in enumerate(recall_ks):
        vals = [metrics[level][f"recall@{k}"] for level in levels]
        xpos = x - 0.4 + width * i + width / 2
        bars = ax.bar(xpos, vals, width=width, label=f"Recall@{k}", color=colors[i])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}",
                     ha="center", va="bottom", fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels([LEVEL_LABELS[l] for l in levels])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Recall / Accuracy")
    ax.set_title("Recall@K theo từng cấp metadata (phân cấp document→...→page)")
    ax.legend(ncol=n_k, loc="upper center", bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_mrr_ndcg(metrics, ndcg_k, out_path):
    levels = LEVELS
    x = np.arange(len(levels))
    width = 0.35

    mrr_vals = [metrics[l]["mrr"] for l in levels]
    ndcg_vals = [metrics[l][f"ndcg@{ndcg_k}"] for l in levels]

    fig, ax = plt.subplots(figsize=(9, 6))
    b1 = ax.bar(x - width / 2, mrr_vals, width, label="MRR", color="#4C72B0")
    b2 = ax.bar(x + width / 2, ndcg_vals, width, label=f"nDCG@{ndcg_k}", color="#DD8452")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015,
                     f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels([LEVEL_LABELS[l] for l in levels])
    ax.set_ylim(0, 1.08)
    ax.set_title("MRR & nDCG theo từng cấp metadata")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_hierarchical_funnel(metrics, recall_ks, out_path):
    levels = LEVELS
    x = np.arange(len(levels))
    max_k = max(recall_ks)

    top1 = [metrics[l]["recall@1"] for l in levels]
    topk = [metrics[l][f"recall@{max_k}"] for l in levels]

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(x, top1, marker="o", linewidth=2.5, label="Top-1 (Accuracy@1)", color="#C44E52")
    ax.plot(x, topk, marker="s", linewidth=2, linestyle="--",
            label=f"Recall@{max_k}", color="#55A868")

    for xi, v in zip(x, top1):
        ax.annotate(f"{v:.2f}", (xi, v), textcoords="offset points", xytext=(0, 10),
                    ha="center", fontsize=8, color="#C44E52")
    for xi, v in zip(x, topk):
        ax.annotate(f"{v:.2f}", (xi, v), textcoords="offset points", xytext=(0, -14),
                    ha="center", fontsize=8, color="#55A868")

    ax.set_xticks(x)
    ax.set_xticklabels([LEVEL_LABELS[l] for l in levels])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Accuracy")
    ax.set_title("Hierarchical funnel: độ chính xác giảm dần qua các cấp metadata")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_document_confusion(doc_mismatches, out_path, top_n=15):
    counter = Counter(
        (norm(a) or "(rỗng)", norm(b) or "(không retrieve được / rỗng)")
        for a, b, _ in doc_mismatches
    )
    common = counter.most_common(top_n)
    if not common:
        return

    def _short(s, n=40):
        return s if len(s) <= n else s[: n - 1] + "…"

    labels = [f"{_short(a)}  ⇒  {_short(b)}" for (a, b), _ in common]
    counts = [c for _, c in common]

    fig, ax = plt.subplots(figsize=(11, max(4, 0.45 * len(labels))))
    ax.barh(range(len(labels)), counts, color="#C44E52")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Số câu hỏi")
    ax.set_title(f"Top {len(labels)} nhầm lẫn document (ground-truth ⇒ retrieved top-1)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_kg_error_breakdown(kg_counts: Dict[str, int], out_path):
    labels = [l for l, v in kg_counts.items() if v > 0]
    values = [kg_counts[l] for l in labels]
    if not values:
        return
    colors = ["#DD8452", "#4C72B0"]

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.pie(values, labels=[f"{l}\n({v} câu)" for l, v in zip(labels, values)],
           autopct="%1.0f%%", colors=colors[: len(labels)], startangle=90)
    ax.set_title("Phân loại lỗi document-level bằng Knowledge Graph\n(quan hệ REFERENCES giữa Document)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# =============================================================================
# ── GHI BÁO CÁO ──────────────────────────────────────────────────────────────
# =============================================================================

def write_json_outputs(out_dir: Path, metrics, per_question_results, kg_counts,
                        config, args, n_questions, applicable_counts):
    summary = {
        "model_name": config.get("model_name"),
        "num_questions": n_questions,
        "top_k_search": max(args.top_k, max(args.recall_ks)),
        "recall_ks": args.recall_ks,
        "applicable_counts": applicable_counts,
        "metrics": metrics,
        "kg_error_breakdown": kg_counts,
    }
    with open(out_dir / "eval_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    with open(out_dir / "per_question_results.json", "w", encoding="utf-8") as f:
        json.dump(per_question_results, f, ensure_ascii=False, indent=2)


def write_text_report(out_dir: Path, metrics, n_questions, recall_ks,
                       applicable_counts, doc_mismatches, kg_counts, model_name):
    lines = []
    lines.append("BÁO CÁO ĐÁNH GIÁ RETRIEVAL (BGE-M3 + FAISS)")
    lines.append("=" * 60)
    lines.append(f"Model embedding      : {model_name}")
    lines.append(f"Số câu hỏi test      : {n_questions}")
    lines.append(f"Recall@K được tính   : {recall_ks}")
    lines.append("")
    lines.append("Số câu hỏi có ground-truth ở mỗi cấp (phần còn lại là N/A):")
    for level in LEVELS:
        lines.append(f"  - {LEVEL_LABELS[level]:<10}: {applicable_counts[level]}/{n_questions}")
    lines.append("")

    header = f"{'Cấp':<10}" + "".join(f"Recall@{k:<8}" for k in recall_ks) + f"{'MRR':<10}{'nDCG@' + str(max(recall_ks)):<10}"
    lines.append("KẾT QUẢ THEO PHÂN CẤP (cascade: cấp sau chỉ đúng nếu mọi cấp trước cũng đúng)")
    lines.append("-" * len(header))
    lines.append(header)
    lines.append("-" * len(header))
    max_k = max(recall_ks)
    for level in LEVELS:
        m = metrics[level]
        row = f"{LEVEL_LABELS[level]:<10}"
        row += "".join(f"{m[f'recall@{k}']:<16.3f}" for k in recall_ks)
        row += f"{m['mrr']:<10.3f}{m[f'ndcg@{max_k}']:<10.3f}"
        lines.append(row)
    lines.append("")

    n_doc_wrong = len(doc_mismatches)
    lines.append(f"Số câu bị SAI document ở top-1: {n_doc_wrong}/{n_questions} "
                 f"({n_doc_wrong / n_questions:.1%})" if n_questions else "")

    if kg_counts:
        lines.append("")
        lines.append("PHÂN TÍCH LỖI DOCUMENT-LEVEL BẰNG KNOWLEDGE GRAPH:")
        for k, v in kg_counts.items():
            lines.append(f"  - {k}: {v}")

    lines.append("")
    lines.append("Diễn giải nhanh:")
    lines.append("  - Accuracy@1 (=Recall@1) ở cấp 'document' cho biết retrieval có tìm")
    lines.append("    đúng tài liệu nguồn ngay ở kết quả số 1 hay không.")
    lines.append("  - Càng xuống cấp dưới (part/chapter/section/page), số liệu càng khắt")
    lines.append("    khe hơn (phải đúng MỌI cấp phía trên) -> số liệu giảm dần là bình")
    lines.append("    thường, phản ánh đúng độ khó tăng dần của bài toán.")
    lines.append("  - Nếu Recall@10 >> Recall@1 ở 1 cấp nào đó: retrieval CÓ tìm được")
    lines.append("    đoạn đúng nhưng xếp hạng chưa tối ưu -> nên xem xét re-ranking.")

    text = "\n".join(lines)
    with open(out_dir / "eval_report.txt", "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print("\n" + text)


# =============================================================================
# ── MAIN ─────────────────────────────────────────────────────────────────────
# =============================================================================

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Đánh giá retrieval FAISS/BGE-M3 theo phân cấp metadata, có hỗ trợ KG.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("test_questions_json", help="Đường dẫn tới test_question.json")
    parser.add_argument("--faiss_dir", default="faiss_store", help="Thư mục chứa index.faiss/chunk_metadata.json")
    parser.add_argument("--out_dir", default="retrieve_result", help="Thư mục lưu kết quả đánh giá")
    parser.add_argument("--top_k", type=int, default=5, help="Số chunk lưu chi tiết mỗi câu hỏi trong report")
    parser.add_argument("--recall_ks", type=int, nargs="+", default=[1, 3, 5, 10], help="Các K để tính Recall@K")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_length", type=int, default=512, help="Max token length khi embed câu hỏi")
    parser.add_argument("--device", default=None)
    parser.add_argument("--use-kg", action="store_true", help="Dùng Knowledge Graph (Neo4j) để phân tích lỗi document-level")
    parser.add_argument("--neo4j-uri", default=os.environ.get("NEO4J_URI", "bolt://localhost:7687"))
    parser.add_argument("--neo4j-user", default=os.environ.get("NEO4J_USER", "neo4j"))
    parser.add_argument("--neo4j-password", default=os.environ.get("NEO4J_PASSWORD"))
    args = parser.parse_args()

    if 1 not in args.recall_ks:
        args.recall_ks = sorted(set(args.recall_ks) | {1})
    else:
        args.recall_ks = sorted(set(args.recall_ks))

    faiss_dir = Path(args.faiss_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"📥 Loading FAISS index & metadata từ {faiss_dir}", file=sys.stderr)
    index, meta_list, config = load_faiss_store(faiss_dir)
    print(f"✅ Index có {index.ntotal} vectors, {len(meta_list)} chunk metadata", file=sys.stderr)

    print(f"📥 Loading test questions từ {args.test_questions_json}", file=sys.stderr)
    qa_records = load_test_questions(args.test_questions_json)
    n_questions = len(qa_records)
    print(f"✅ Loaded {n_questions} câu hỏi", file=sys.stderr)
    if n_questions == 0:
        print("❌ Không có câu hỏi nào để đánh giá.", file=sys.stderr)
        return 1

    model_name = config.get("model_name", "BAAI/bge-m3")
    device = get_device(args.device)
    print(f"🧠 Loading BGE-M3 ({model_name}) trên {device}", file=sys.stderr)
    model = load_bge_m3(model_name, device)

    questions = [r["question"] for r in qa_records]
    query_vecs = embed_questions(questions, model, args.batch_size, args.max_length)

    top_k_search = max(args.top_k, max(args.recall_ks))
    print(f"🔍 Truy vấn FAISS (top_k={top_k_search})...", file=sys.stderr)
    scores, ids = search(index, query_vecs, top_k_search)

    per_query_level_lists: Dict[str, List[List[bool]]] = {level: [] for level in LEVELS}
    per_question_results = []
    doc_mismatches: List[Tuple[Optional[str], Optional[str], int]] = []

    for qi, gt in enumerate(tqdm(qa_records, desc="Đánh giá từng câu hỏi", unit="câu")):
        id_row = ids[qi]
        score_row = scores[qi]
        retrieved_metas = [
            meta_list[i] if 0 <= i < len(meta_list) else {}
            for i in id_row
        ]

        level_lists_this_query = {level: [] for level in LEVELS}
        rank_details = []
        for rank, (meta, score, cid) in enumerate(zip(retrieved_metas, score_row, id_row)):
            cascade, raw = evaluate_chunk(gt, meta)
            for level in LEVELS:
                level_lists_this_query[level].append(cascade[level])
            rank_details.append({
                "rank": rank + 1,
                "chunk_id": meta.get("chunk_id"),
                "score": float(score),
                "document": meta.get("document"),
                "part": meta.get("part"),
                "chapter": meta.get("chapter"),
                "section": meta.get("section"),
                "page_start": meta.get("page_start"),
                "page_end": meta.get("page_end"),
                "raw_match": raw,
                "cascade_match": cascade,
            })

        for level in LEVELS:
            per_query_level_lists[level].append(level_lists_this_query[level])

        top1_meta = retrieved_metas[0] if retrieved_metas else {}
        if norm(top1_meta.get("document")) != norm(gt.get("document")):
            doc_mismatches.append((gt.get("document"), top1_meta.get("document"), qi))

        per_question_results.append({
            "index": qi,
            "question": gt["question"],
            "ground_truth": {k: gt.get(k) for k in
                              ["document", "part", "chapter", "section", "page_start", "page_end"]},
            "top1_cascade_match": {level: level_lists_this_query[level][0] for level in LEVELS},
            "retrieved_top_k": rank_details[: args.top_k],
        })

    metrics = compute_metrics(per_query_level_lists, args.recall_ks, ndcg_k=max(args.recall_ks))

    applicable_counts = {
        "document": n_questions,
        "part": sum(1 for r in qa_records if norm(r.get("part")) is not None),
        "chapter": sum(1 for r in qa_records if norm(r.get("chapter")) is not None),
        "section": sum(1 for r in qa_records if norm(r.get("section")) is not None),
        "page": sum(1 for r in qa_records
                     if norm(r.get("page_start")) is not None or norm(r.get("page_end")) is not None),
    }

    kg_counts = None
    if args.use_kg:
        try:
            print(f"🔗 Kết nối Neo4j ({args.neo4j_uri}) để phân tích lỗi document-level...", file=sys.stderr)
            kg = KGHelper(args.neo4j_uri, args.neo4j_user, args.neo4j_password)
            kg_counts, kg_detail = classify_mismatches_with_kg(doc_mismatches, kg)
            kg.close()
            with open(out_dir / "kg_error_detail.json", "w", encoding="utf-8") as f:
                json.dump(kg_detail, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"⚠️  Không dùng được KG (bỏ qua phần phân tích này): {e}", file=sys.stderr)
            kg_counts = None

    write_json_outputs(out_dir, metrics, per_question_results, kg_counts, config,
                        args, n_questions, applicable_counts)
    write_text_report(out_dir, metrics, n_questions, args.recall_ks,
                       applicable_counts, doc_mismatches, kg_counts, model_name)

    print(f"🖼️  Đang vẽ biểu đồ...", file=sys.stderr)
    plot_recall_by_level(metrics, args.recall_ks, out_dir / "recall_by_level.png")
    plot_mrr_ndcg(metrics, max(args.recall_ks), out_dir / "mrr_ndcg_by_level.png")
    plot_hierarchical_funnel(metrics, args.recall_ks, out_dir / "hierarchical_funnel.png")
    if doc_mismatches:
        plot_document_confusion(doc_mismatches, out_dir / "document_confusion_top.png")
    if kg_counts:
        plot_kg_error_breakdown(kg_counts, out_dir / "kg_error_breakdown.png")

    print(f"\n🎉 Hoàn tất. Toàn bộ kết quả đã lưu tại: {out_dir}/", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())