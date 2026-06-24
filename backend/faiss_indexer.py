#!/usr/bin/env python3
"""
faiss_indexer.py
...
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm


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
    chunk_texts = []
    chunk_meta = []

    for record_id, record in enumerate(tqdm(records, desc="Chunking records", unit="rec")):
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
                "document": record.get("document"),
                "part": record.get("part"),
                "chapter": record.get("chapter"),
                "section": record.get("section"),
                "page_start": record.get("page_start"),
                "page_end": record.get("page_end"),
            })

    return chunk_texts, chunk_meta


# --------------------------------------------------------------------------- #
# Embedding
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

    import tqdm as tqdm_module

    all_vecs = []
    total = len(chunk_texts)

    with tqdm(total=total, desc="Embedding chunks", unit="chunk") as pbar:
        for i in range(0, total, batch_size):
            batch = chunk_texts[i:i + batch_size]

            # Patch disable flag trực tiếp
            tqdm_module.tqdm.__init__.__defaults__  # đảm bảo access được

            _orig_print = tqdm_module.tqdm.display

            # Cách đơn giản nhất: set TQDM_DISABLE env var tạm thời
            import os
            os.environ["TQDM_DISABLE"] = "1"
            try:
                out = model.encode(
                    batch,
                    batch_size=batch_size,
                    max_length=max_tokens + 16,
                    return_dense=True,
                    return_sparse=False,
                    return_colbert_vecs=False,
                )
            finally:
                del os.environ["TQDM_DISABLE"]

            all_vecs.append(np.asarray(out["dense_vecs"], dtype="float32"))
            pbar.update(len(batch))

    return np.vstack(all_vecs)


# --------------------------------------------------------------------------- #
# FAISS index
# --------------------------------------------------------------------------- #

def build_faiss_index(vectors):
    import faiss

    if vectors.shape[0] == 0:
        raise ValueError("No vectors to index (no chunks were produced).")

    vectors = np.ascontiguousarray(vectors, dtype="float32")

    with tqdm(total=1, desc="Normalizing vectors (L2)", unit="step") as pbar:
        faiss.normalize_L2(vectors)
        pbar.update(1)

    dim = vectors.shape[1]
    index = faiss.IndexFlatIP(dim)

    with tqdm(total=1, desc="Adding vectors to FAISS index", unit="step") as pbar:
        index.add(vectors)
        pbar.update(1)

    return index


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main():
    parser = argparse.ArgumentParser(
        description="Build a FAISS BGE-M3 index over ICAO annex records."
    )
    parser.add_argument("records_json")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--model_name", default="BAAI/bge-m3")
    parser.add_argument("--max_tokens", type=int, default=2048)
    parser.add_argument("--overlap_ratio", type=float, default=0.15)
    parser.add_argument("--batch_size", type=int, default=12)
    parser.add_argument("--device", default=None)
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

    vectors = embed_chunks(chunk_texts, model, args.batch_size, args.max_tokens)

    index = build_faiss_index(vectors)

    index_path = out_dir / "index.faiss"
    meta_path = out_dir / "chunk_metadata.json"
    config_path = out_dir / "index_config.json"

    steps = ["Saving FAISS index", "Saving chunk metadata", "Saving index config"]
    with tqdm(total=len(steps), desc="Writing outputs", unit="file") as pbar:
        import faiss as _faiss
        _faiss.write_index(index, str(index_path))
        pbar.set_postfix_str("index.faiss"); pbar.update(1)

        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(chunk_meta, f, ensure_ascii=False, indent=2)
        pbar.set_postfix_str("chunk_metadata.json"); pbar.update(1)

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
        pbar.set_postfix_str("index_config.json"); pbar.update(1)

    print(f"Done.\n  index    -> {index_path}\n  metadata -> {meta_path}\n  config   -> {config_path}",
          file=sys.stderr)


if __name__ == "__main__":
    main()