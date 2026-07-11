"""
qa_stats.py

Thống kê dữ liệu QA (định dạng: document, part, chapter, section,
page_start, page_end, question, answer) được lưu trong test_question.json,
và trực quan hoá bằng matplotlib.

Cách dùng:
    python qa_stats.py --input test_question.json --outdir stats_output

Yêu cầu:
    pip install matplotlib
"""

import argparse
import json
import os
import sys
from collections import Counter
from statistics import mean, median

import matplotlib.pyplot as plt


# --------------------------------------------------------------------------- #
# Đọc dữ liệu
# --------------------------------------------------------------------------- #
def load_qa_data(path: str) -> list:
    """
    Đọc file JSON chứa danh sách các record QA.
    Hỗ trợ 2 dạng phổ biến:
      1) Một list các dict: [ {...}, {...}, ... ]
      2) Nhiều dict JSON nối tiếp nhau (JSON Lines không chuẩn / có dấu phẩy thừa)
    """
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read().strip()

    # Trường hợp chuẩn: một JSON array hợp lệ
    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            data = [data]
        return data
    except json.JSONDecodeError:
        pass

    # Trường hợp file là nhiều object JSON dán liền nhau, có thể có dấu phẩy
    # thừa ở cuối cùng (ví dụ copy nhiều lần các block {...},{...},)
    cleaned = raw.strip()
    if cleaned.endswith(","):
        cleaned = cleaned[:-1]
    if not cleaned.startswith("["):
        cleaned = "[" + cleaned
    if not cleaned.endswith("]"):
        cleaned = cleaned + "]"

    try:
        data = json.loads(cleaned)
        if isinstance(data, dict):
            data = [data]
        return data
    except json.JSONDecodeError as e:
        print(f"Không thể parse file JSON '{path}': {e}", file=sys.stderr)
        sys.exit(1)


# --------------------------------------------------------------------------- #
# Thống kê
# --------------------------------------------------------------------------- #
def word_count(text) -> int:
    if not text:
        return 0
    return len(str(text).split())


def compute_stats(records: list) -> dict:
    n = len(records)

    doc_counter = Counter()
    chapter_counter = Counter()
    section_counter = Counter()
    part_counter = Counter()

    q_lengths = []
    a_lengths = []

    missing_fields = Counter()

    for r in records:
        doc = r.get("document") or "N/A"
        part = r.get("part") or "N/A"
        chapter = r.get("chapter") or "N/A"
        section = r.get("section") or "N/A"
        question = r.get("question", "")
        answer = r.get("answer", "")

        doc_counter[doc] += 1
        part_counter[part] += 1
        chapter_counter[chapter] += 1
        section_counter[section] += 1

        q_lengths.append(word_count(question))
        a_lengths.append(word_count(answer))

        for field in ("document", "chapter", "question", "answer"):
            if not r.get(field):
                missing_fields[field] += 1

    stats = {
        "total_records": n,
        "unique_documents": len(doc_counter),
        "unique_chapters": len(chapter_counter),
        "unique_sections": len(section_counter),
        "records_per_document": doc_counter,
        "records_per_chapter": chapter_counter,
        "records_per_part": part_counter,
        "question_length_words": {
            "min": min(q_lengths) if q_lengths else 0,
            "max": max(q_lengths) if q_lengths else 0,
            "mean": round(mean(q_lengths), 2) if q_lengths else 0,
            "median": median(q_lengths) if q_lengths else 0,
        },
        "answer_length_words": {
            "min": min(a_lengths) if a_lengths else 0,
            "max": max(a_lengths) if a_lengths else 0,
            "mean": round(mean(a_lengths), 2) if a_lengths else 0,
            "median": median(a_lengths) if a_lengths else 0,
        },
        "missing_fields": missing_fields,
        "raw_question_lengths": q_lengths,
        "raw_answer_lengths": a_lengths,
    }
    return stats


def print_summary(stats: dict) -> None:
    print("=" * 60)
    print("TÓM TẮT THỐNG KÊ DỮ LIỆU QA")
    print("=" * 60)
    print(f"Tổng số cặp QA          : {stats['total_records']}")
    print(f"Số document khác nhau   : {stats['unique_documents']}")
    print(f"Số chapter khác nhau    : {stats['unique_chapters']}")
    print(f"Số section khác nhau    : {stats['unique_sections']}")
    print("-" * 60)
    print("Số QA theo document:")
    for doc, cnt in stats["records_per_document"].most_common():
        print(f"  - {doc}: {cnt}")
    print("-" * 60)
    print("Độ dài câu hỏi (số từ):", stats["question_length_words"])
    print("Độ dài câu trả lời (số từ):", stats["answer_length_words"])
    print("-" * 60)
    if stats["missing_fields"]:
        print("Cảnh báo - các trường bị thiếu/rỗng:")
        for field, cnt in stats["missing_fields"].items():
            print(f"  - {field}: thiếu ở {cnt} record")
    else:
        print("Không có trường bắt buộc nào bị thiếu.")
    print("=" * 60)


# --------------------------------------------------------------------------- #
# Trực quan hoá
# --------------------------------------------------------------------------- #
def build_summary_table_data(stats: dict) -> list:
    """
    Chuẩn bị dữ liệu dạng bảng (list các hàng [Chỉ số, Giá trị]) từ stats,
    để vẽ trực tiếp bằng ax.table().
    """
    q = stats["question_length_words"]
    a = stats["answer_length_words"]
    top_docs = stats["records_per_document"].most_common(5)

    rows = [
        ["Tổng số cặp QA", stats["total_records"]],
        ["Số document khác nhau", stats["unique_documents"]],
        ["Số chapter khác nhau", stats["unique_chapters"]],
        ["Số section khác nhau", stats["unique_sections"]],
        ["Độ dài câu hỏi (từ) min/median/mean/max",
         f'{q["min"]} / {q["median"]} / {q["mean"]} / {q["max"]}'],
        ["Độ dài câu trả lời (từ) min/median/mean/max",
         f'{a["min"]} / {a["median"]} / {a["mean"]} / {a["max"]}'],
    ]

    for doc, cnt in top_docs:
        doc_short = doc if len(doc) <= 45 else doc[:42] + "..."
        rows.append([f"  Document: {doc_short}", cnt])

    if stats["missing_fields"]:
        missing_str = ", ".join(f"{f}: {c}" for f, c in stats["missing_fields"].items())
        rows.append(["Trường bị thiếu/rỗng", missing_str])
    else:
        rows.append(["Trường bị thiếu/rỗng", "Không có"])

    return rows


def plot_summary_table(stats: dict, outpath: str, show: bool = False) -> None:
    """
    Vẽ MỘT figure riêng, chỉ chứa bảng tóm tắt số liệu.
    """
    table_rows = build_summary_table_data(stats)

    # Chiều cao figure co giãn theo số hàng của bảng
    n_rows = len(table_rows) + 1  # +1 cho hàng header
    fig_height = max(2.5, 0.45 * n_rows)

    fig, ax = plt.subplots(figsize=(10, fig_height))
    fig.suptitle("Bảng tóm tắt số liệu QA", fontsize=14, fontweight="bold")
    ax.axis("off")

    table = ax.table(
        cellText=table_rows,
        colLabels=["Chỉ số", "Giá trị"],
        cellLoc="left",
        colLoc="left",
        loc="center",
        colWidths=[0.65, 0.35],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.5)

    # Tô màu header
    for col in range(2):
        cell = table[0, col]
        cell.set_facecolor("#4C72B0")
        cell.get_text().set_color("white")
        cell.get_text().set_fontweight("bold")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(outpath, dpi=150, bbox_inches="tight")
    print(f"Đã lưu bảng tóm tắt tại: {outpath}")

    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_charts(stats: dict, outpath: str, show: bool = False) -> None:
    """
    Vẽ MỘT figure riêng, chứa 4 biểu đồ (không có bảng):
      1) Số lượng QA theo document (bar chart, ngang)
      2) Số lượng QA theo chapter (bar chart, ngang, top 15)
      3) Histogram độ dài câu hỏi (số từ)
      4) Histogram độ dài câu trả lời (số từ)
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Thống kê dữ liệu QA (test_question.json)", fontsize=16, fontweight="bold")

    # 1) QA theo document
    ax = axes[0, 0]
    doc_items = stats["records_per_document"].most_common()
    docs = [d for d, _ in doc_items]
    doc_vals = [v for _, v in doc_items]
    docs_short = [d if len(d) <= 40 else d[:37] + "..." for d in docs]
    ax.barh(docs_short, doc_vals, color="#4C72B0")
    ax.set_title("Số lượng QA theo Document")
    ax.set_xlabel("Số cặp QA")
    ax.invert_yaxis()

    # 2) QA theo chapter (top 15 để tránh quá tải)
    ax = axes[0, 1]
    chapter_items = stats["records_per_chapter"].most_common(15)
    chapters = [c for c, _ in chapter_items]
    chapter_vals = [v for _, v in chapter_items]
    chapters_short = [c if len(c) <= 35 else c[:32] + "..." for c in chapters]
    ax.barh(chapters_short, chapter_vals, color="#55A868")
    ax.set_title("Số lượng QA theo Chapter (Top 15)")
    ax.set_xlabel("Số cặp QA")
    ax.invert_yaxis()

    # 3) Histogram độ dài câu hỏi
    ax = axes[1, 0]
    ax.hist(stats["raw_question_lengths"], bins=15, color="#C44E52", edgecolor="black")
    ax.set_title("Phân bố độ dài câu hỏi (số từ)")
    ax.set_xlabel("Số từ")
    ax.set_ylabel("Số lượng câu hỏi")

    # 4) Histogram độ dài câu trả lời
    ax = axes[1, 1]
    ax.hist(stats["raw_answer_lengths"], bins=15, color="#8172B2", edgecolor="black")
    ax.set_title("Phân bố độ dài câu trả lời (số từ)")
    ax.set_xlabel("Số từ")
    ax.set_ylabel("Số lượng câu trả lời")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(outpath, dpi=150)
    print(f"Đã lưu biểu đồ tại: {outpath}")

    if show:
        # Chỉ mở cửa sổ hiển thị khi được yêu cầu. plt.show() sẽ CHẶN
        # terminal cho đến khi bạn đóng cửa sổ biểu đồ lại.
        plt.show()
    else:
        plt.close(fig)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser(description="Thống kê và trực quan hoá dữ liệu QA.")
    parser.add_argument(
        "--input", "-i",
        default="test_question.json",
        help="Đường dẫn tới file test_question.json (mặc định: test_question.json)",
    )
    parser.add_argument(
        "--outdir", "-o",
        default=".",
        help="Thư mục lưu biểu đồ output (mặc định: thư mục hiện tại)",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Mở cửa sổ hiển thị biểu đồ sau khi lưu (sẽ chặn terminal cho đến khi đóng cửa sổ)",
    )
    args = parser.parse_args()

    if not os.path.isfile(args.input):
        print(f"Không tìm thấy file: {args.input}", file=sys.stderr)
        sys.exit(1)

    os.makedirs(args.outdir, exist_ok=True)

    records = load_qa_data(args.input)
    stats = compute_stats(records)
    print_summary(stats)

    table_path = os.path.join(args.outdir, "qa_stats_table.png")
    chart_path = os.path.join(args.outdir, "qa_stats_charts.png")

    plot_summary_table(stats, table_path, show=args.show)
    plot_charts(stats, chart_path, show=args.show)


if __name__ == "__main__":
    main()