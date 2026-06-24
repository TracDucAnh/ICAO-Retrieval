#!/usr/bin/env python3
"""
faiss_indexer.py

Build a FAISS dense-vector index over ICAO annex records using BAAI/bge-m3
embeddings.

INPUT
-----
A JSON file (e.g. icao-annexes-json/_all_records.json) holding a list of
records shaped like:

    {
        "document": "Annex 19 — Safety Management",
        "part": null,
        "chapter": null,
        "section": "4. Public disclosure",
        "page_start": "APP 3-3",
        "page_end": "APP 3-3",
        "content": "..."
    }

WHAT IT DOES
------------
1. Each record gets a stable `record_id` = its index in the JSON array.
2. `content` is tokenized with the BGE-M3 tokenizer. If it fits in
   --max_tokens (default 2048) it becomes a single chunk. Otherwise it is
   split into overlapping chunks (overlap = --overlap_ratio * max_tokens,
   default 15%).
3. Every chunk only stores a `char_start` / `char_end` span back into the
   ORIGINAL record's `content` string (never a copy of the text itself in
   the metadata). This means raw text for any chunk can always be losslessly
   recovered from `_all_records.json`:

       record   = records[meta["record_id"]]
       raw_text = record["content"][meta["char_start"]:meta["char_end"]]

   `chunk_id` is formatted as "<record_id>::chunk<NNN>" so it's human
   readable and directly carries the record_id needed for that lookup.
4. Each chunk's text is embedded with BAAI/bge-m3 (dense vector) via the
   FlagEmbedding library.
5. Vectors are L2-normalized and added to a faiss.IndexFlatIP (cosine
   similarity via inner product). Embeddings are added in the exact same
   order as the metadata list, so FAISS internal id `i` always corresponds
   to `chunk_metadata[i]`.

OUTPUT (written to --out_dir)
------------------------------
  index.faiss          the FAISS index
  chunk_metadata.json  list of per-chunk metadata, aligned by FAISS id
  index_config.json    model/build settings, for the retriever to reuse

USAGE
-----
    python faiss_indexer.py icao-annexes-json/_all_records.json \
        --out_dir faiss_store

    # custom chunk size / overlap / batch size
    python faiss_indexer.py icao-annexes-json/_all_records.json \
        --out_dir faiss_store --max_tokens 2048 --overlap_ratio 0.15 \
        --batch_size 8 --device cpu

See faiss_retriever.py for querying the index this script produces.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #

def load_records(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        records = json.load(f)
    if not isinstance(records, list):
        raise ValueError(
            f"Expected a JSON array of records in {json_path}, got {type(records).__name__}"
        )
    return records


# --------------------------------------------------------------------------- #
# Chunking
# --------------------------------------------------------------------------- #

def chunk_record_content(content, tokenizer, max_tokens, overlap_ratio):
    """
    Split `content` into chunks of at most `max_tokens` tokens, using a
    sliding window with `overlap_ratio` overlap when content is longer than
    max_tokens.

    Returns a list of dicts: {"char_start", "char_end", "n_tokens"}
    (char spans index into `content` itself).
    """
    if not content or not content.strip():
        return []

    encoding = tokenizer(content, add_special_tokens=False, return_offsets_mapping=True)
    offsets = encoding["offset_mapping"]
    n_tokens = len(offsets)
    if n_tokens == 0:
        return []

    if n_tokens <= max_tokens:
        return [{
            "char_start": offsets[0][0],
            "char_end": offsets[-1][1],
            "n_tokens": n_tokens,
        }]

    stride = max(1, int(max_tokens * (1 - overlap_ratio)))

    spans = []
    start = 0
    while start < n_tokens:
        end = min(start + max_tokens, n_tokens)
        spans.append({
            "char_start": offsets[start][0],
            "char_end": offsets[end - 1][1],
            "n_tokens": end - start,
        })
        if end == n_tokens:
            break
        start += stride

    return spans


def build_chunks(records, tokenizer, max_tokens, overlap_ratio):
    """
    Walk every record and build the flat list of chunk texts + aligned
    chunk metadata (same order/index in both lists -> same FAISS id later).
    """
    chunk_texts = []
    chunk_meta = []

    for record_id, record in enumerate(records):
        content = record.get("content") or ""
        spans = chunk_record_content(content, tokenizer, max_tokens, overlap_ratio)

        for chunk_idx, span in enumerate(spans):
            chunk_text = content[span["char_start"]:span["char_end"]]
            chunk_id = f"{record_id}::chunk{chunk_idx:03d}"

            chunk_texts.append(chunk_text)
            chunk_meta.append({
                "chunk_id": chunk_id,
                "record_id": record_id,
                "chunk_idx": chunk_idx,
                "n_chunks_in_record": len(spans),
                "char_start": span["char_start"],
                "char_end": span["char_end"],
                "n_tokens": span["n_tokens"],
                # denormalized fields kept only for convenience/filtering,
                # the source of truth for raw text stays _all_records.json
                "document": record.get("document"),
                "part": record.get("part"),
                "chapter": record.get("chapter"),
                "section": record.get("section"),
                "page_start": record.get("page_start"),
                "page_end": record.get("page_end"),
            })

    return chunk_texts, chunk_meta


# --------------------------------------------------------------------------- #
# Embedding (heavy deps imported lazily so --help / chunk logic don't need them)
# --------------------------------------------------------------------------- #

def get_device(requested):
    if requested:
        return requested
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def load_bge_m3(model_name, device):
    from FlagEmbedding import BGEM3FlagModel
    return BGEM3FlagModel(model_name, use_fp16=(device != "cpu"), device=device)


def embed_chunks(chunk_texts, model, batch_size, max_tokens):
    if not chunk_texts:
        return np.zeros((0, 0), dtype="float32")

    all_vecs = []
    total = len(chunk_texts)
    for i in range(0, total, batch_size):
        batch = chunk_texts[i:i + batch_size]
        out = model.encode(
            batch,
            batch_size=batch_size,
            max_length=max_tokens + 16,  # small headroom for special tokens
            return_dense=True,
            return_sparse=False,
            return_colbert_vecs=False,
        )
        all_vecs.append(np.asarray(out["dense_vecs"], dtype="float32"))
        done = min(i + batch_size, total)
        print(f"  embedded {done}/{total} chunks", file=sys.stderr)

    return np.vstack(all_vecs)


# --------------------------------------------------------------------------- #
# FAISS index
# --------------------------------------------------------------------------- #

def build_faiss_index(vectors):
    import faiss

    if vectors.shape[0] == 0:
        raise ValueError("No vectors to index (no chunks were produced).")

    vectors = np.ascontiguousarray(vectors, dtype="float32")
    faiss.normalize_L2(vectors)  # so inner product == cosine similarity

    dim = vectors.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(vectors)
    return index


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main():
    parser = argparse.ArgumentParser(
        description="Build a FAISS BGE-M3 index over ICAO annex records."
    )
    parser.add_argument(
        "records_json",
        help="Path to _all_records.json (a JSON array of {document, part, chapter, "
             "section, page_start, page_end, content} records).",
    )
    parser.add_argument(
        "--out_dir",
        required=True,
        help="Directory to write index.faiss / chunk_metadata.json / index_config.json into.",
    )
    parser.add_argument("--model_name", default="BAAI/bge-m3",
                         help="Embedding model (default: BAAI/bge-m3).")
    parser.add_argument("--max_tokens", type=int, default=2048,
                         help="Max tokens per chunk (default: 2048).")
    parser.add_argument("--overlap_ratio", type=float, default=0.15,
                         help="Overlap fraction of max_tokens used when a record's "
                              "content must be split into multiple chunks (default: 0.15).")
    parser.add_argument("--batch_size", type=int, default=12,
                         help="Embedding batch size (default: 12).")
    parser.add_argument("--device", default=None,
                         help="cuda / cpu. Default: auto-detect.")
    args = parser.parse_args()

    if not (0.0 <= args.overlap_ratio < 1.0):
        parser.error("--overlap_ratio must be in [0.0, 1.0)")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading records from {args.records_json}", file=sys.stderr)
    records = load_records(args.records_json)
    print(f"Loaded {len(records)} records", file=sys.stderr)

    print(f"Loading tokenizer for {args.model_name}", file=sys.stderr)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    chunk_texts, chunk_meta = build_chunks(records, tokenizer, args.max_tokens, args.overlap_ratio)
    print(f"Built {len(chunk_texts)} chunks from {len(records)} records "
          f"(max_tokens={args.max_tokens}, overlap_ratio={args.overlap_ratio})", file=sys.stderr)

    device = get_device(args.device)
    print(f"Loading BGE-M3 ({args.model_name}) on {device}", file=sys.stderr)
    model = load_bge_m3(args.model_name, device)

    print("Embedding chunks...", file=sys.stderr)
    vectors = embed_chunks(chunk_texts, model, args.batch_size, args.max_tokens)

    print("Building FAISS index...", file=sys.stderr)
    index = build_faiss_index(vectors)

    index_path = out_dir / "index.faiss"
    meta_path = out_dir / "chunk_metadata.json"
    config_path = out_dir / "index_config.json"

    import faiss
    faiss.write_index(index, str(index_path))

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(chunk_meta, f, ensure_ascii=False, indent=2)

    with open(config_path, "w", encoding="utf-8") as f:
        json.dump({
            "model_name": args.model_name,
            "max_tokens": args.max_tokens,
            "overlap_ratio": args.overlap_ratio,
            "embedding_dim": int(vectors.shape[1]) if vectors.shape[0] else None,
            "n_chunks": len(chunk_texts),
            "n_records": len(records),
            "source_records_json": str(Path(args.records_json).resolve()),
        }, f, ensure_ascii=False, indent=2)

    print(f"Done.\n  index    -> {index_path}\n  metadata -> {meta_path}\n  config   -> {config_path}",
          file=sys.stderr)


if __name__ == "__main__":
    main()