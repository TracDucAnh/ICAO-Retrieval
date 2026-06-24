#!/usr/bin/env python3
"""
mardown_docs.py

Quet toan bo file PDF trong thu muc `documents/`, convert sang Markdown
bang thu vien `markitdown`, va luu ket qua vao thu muc `mardown/` voi
cau truc thu muc con GIONG HET ben documents.

Vi du:
    documents/icao-annexes/1.pdf  ->  mardown/icao-annexes/1.md
    documents/books/abc.pdf       ->  mardown/books/abc.md

Cach dung:
    python mardown_docs.py
    python mardown_docs.py --src documents --dst mardown
    python mardown_docs.py --force          # convert lai ca file da ton tai
"""

import argparse
import logging
import sys
from pathlib import Path

try:
    from markitdown import MarkItDown
except ImportError:
    print(
        "Thieu thu vien 'markitdown'. Cai dat bang:\n"
        "    pip install markitdown\n"
        "(hoac: pip install 'markitdown[pdf]' neu can ho tro PDF day du)",
        file=sys.stderr,
    )
    sys.exit(1)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("mardown_docs")


def find_pdf_files(src_dir: Path) -> list[Path]:
    """Tim toan bo file .pdf trong src_dir (de quy, khong phan biet hoa/thuong)."""
    return sorted(p for p in src_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".pdf")


def convert_pdf_to_markdown(md_converter: MarkItDown, pdf_path: Path) -> str:
    """Convert 1 file PDF sang noi dung markdown (text)."""
    result = md_converter.convert(str(pdf_path))
    return result.text_content


def process_documents(
    src_dir: Path,
    dst_dir: Path,
    force: bool = False,
) -> tuple[int, int, int]:
    """
    Duyet src_dir, convert tat ca PDF sang markdown, luu vao dst_dir
    voi cau truc thu muc tuong ung.

    Tra ve: (so file thanh cong, so file bo qua, so file loi)
    """
    pdf_files = find_pdf_files(src_dir)

    if not pdf_files:
        logger.warning("Khong tim thay file PDF nao trong '%s'", src_dir)
        return 0, 0, 0

    logger.info("Tim thay %d file PDF trong '%s'", len(pdf_files), src_dir)

    md_converter = MarkItDown()

    success, skipped, failed = 0, 0, 0

    for pdf_path in pdf_files:
        # Duong dan tuong doi so voi documents/, vi du: icao-annexes/1.pdf
        rel_path = pdf_path.relative_to(src_dir)

        # Doi duoi .pdf -> .md, giu nguyen cau truc thu muc con
        md_rel_path = rel_path.with_suffix(".md")
        md_path = dst_dir / md_rel_path

        if md_path.exists() and not force:
            logger.info("Bo qua (da ton tai): %s", md_rel_path)
            skipped += 1
            continue

        try:
            logger.info("Dang convert: %s", rel_path)
            markdown_text = convert_pdf_to_markdown(md_converter, pdf_path)

            md_path.parent.mkdir(parents=True, exist_ok=True)
            md_path.write_text(markdown_text, encoding="utf-8")

            logger.info("  -> Da luu: %s", md_rel_path)
            success += 1
        except Exception as exc:  # noqa: BLE001 - muon log moi loi va tiep tuc file ke tiep
            logger.error("  -> Loi khi convert '%s': %s", rel_path, exc)
            failed += 1

    return success, skipped, failed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert toan bo PDF trong documents/ sang Markdown trong markdown/, giu nguyen cau truc thu muc."
    )
    parser.add_argument(
        "--src",
        type=str,
        default="documents",
        help="Thu muc nguon chua cac file PDF (mac dinh: documents)",
    )
    parser.add_argument(
        "--dst",
        type=str,
        default="markdown",
        help="Thu muc dich de luu file markdown (mac dinh: markdown)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Convert lai va ghi de ca nhung file markdown da ton tai",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Lay thu muc goc la noi dat file script nay, de chay duoc du goi
    # tu bat ky dau (vi du: VIETTEL/markdown_docs.py)
    base_dir = Path(__file__).resolve().parent

    src_dir = Path(args.src)
    if not src_dir.is_absolute():
        src_dir = base_dir / src_dir

    dst_dir = Path(args.dst)
    if not dst_dir.is_absolute():
        dst_dir = base_dir / dst_dir

    if not src_dir.exists():
        logger.error("Thu muc nguon khong ton tai: %s", src_dir)
        sys.exit(1)

    dst_dir.mkdir(parents=True, exist_ok=True)

    success, skipped, failed = process_documents(src_dir, dst_dir, force=args.force)

    logger.info(
        "Hoan tat. Thanh cong: %d | Bo qua: %d | Loi: %d",
        success,
        skipped,
        failed,
    )


if __name__ == "__main__":
    main()