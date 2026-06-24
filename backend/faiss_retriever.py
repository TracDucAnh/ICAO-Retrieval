#!/usr/bin/env python3
"""
faiss_retriever.py

Query the FAISS index built by faiss_indexer.py and recover the EXACT raw
text of every hit straight from the original _all_records.json — the
index/metadata never stores a copy of the chunk text itself.

USAGE (CLI)
-----------
    python faiss_retriever.py \
        --index_dir faiss_store \
        --records_json icao-annexes-json/_all_records.json \
        --query "Who must protect cockpit voice recorder data?" \
        --top_k 5

USAGE (as a library)
---------------------
    from faiss_retriever import FaissRetriever

    retriever = FaissRetriever(
        index_dir="faiss_store",
        records_json="icao-annexes-json/_all_records.json",
    )
    hits = retriever.search("public disclosure of safety data", top_k=5)
    for h in hits:
        print(h["score"], h["chunk_id"], h["chunk_text"][:200])

    # Direct lookup if you already have a chunk_id (e.g. from a previous
    # search result you saved) and just want the raw text back:
    raw = retriever.get_text_by_chunk_id("4::chunk001")
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np


class FaissRetriever:
    def __init__(self, index_dir, records_json, model_name=None, device=None):
        import faiss  # local import: keep module import light for non-search use

        index_dir = Path(index_dir)

        with open(index_dir / "index_config.json", "r", encoding="utf-8") as f:
            self.config = json.load(f)

        with open(index_dir / "chunk_metadata.json", "r", encoding="utf-8") as f:
            self.chunk_meta = json.load(f)  # aligned by FAISS id: chunk_meta[i] <-> faiss id i

        self.chunk_id_to_pos = {m["chunk_id"]: i for i, m in enumerate(self.chunk_meta)}

        self.index = faiss.read_index(str(index_dir / "index.faiss"))

        with open(records_json, "r", encoding="utf-8") as f:
            self.records = json.load(f)

        self._model_name = model_name or self.config["model_name"]
        self._device = device
        self._model = None  # lazy-loaded on first search() call

    # ----------------------------------------------------------------- #
    # raw-text lookups (the core mapping the indexer was built to support)
    # ----------------------------------------------------------------- #

    def get_record(self, record_id):
        return self.records[record_id]

    def get_text_for_meta(self, meta):
        """Recover the exact chunk text for a chunk_metadata entry."""
        record = self.records[meta["record_id"]]
        return record["content"][meta["char_start"]:meta["char_end"]]

    def get_text_by_chunk_id(self, chunk_id):
        pos = self.chunk_id_to_pos.get(chunk_id)
        if pos is None:
            raise KeyError(f"Unknown chunk_id: {chunk_id}")
        return self.get_text_for_meta(self.chunk_meta[pos])

    def get_full_record_content(self, record_id):
        """Full, unchunked content of the parent record (useful for giving an
        LLM more surrounding context than a single chunk)."""
        return self.records[record_id]["content"]

    # ----------------------------------------------------------------- #
    # embedding + search
    # ----------------------------------------------------------------- #

    def _ensure_model(self):
        if self._model is not None:
            return
        device = self._device
        if device is None:
            try:
                import torch
                device = "cuda" if torch.cuda.is_available() else "cpu"
            except Exception:
                device = "cpu"
        from FlagEmbedding import BGEM3FlagModel
        self._model = BGEM3FlagModel(self._model_name, use_fp16=(device != "cpu"), device=device)

    def embed_query(self, query):
        import faiss
        self._ensure_model()
        out = self._model.encode(
            [query],
            max_length=self.config.get("max_tokens", 2048) + 16,
            return_dense=True,
            return_sparse=False,
            return_colbert_vecs=False,
        )
        vec = np.asarray(out["dense_vecs"], dtype="float32")
        faiss.normalize_L2(vec)
        return vec

    def search(self, query, top_k=5):
        qvec = self.embed_query(query)
        scores, ids = self.index.search(qvec, top_k)

        results = []
        for score, faiss_id in zip(scores[0], ids[0]):
            if faiss_id == -1:
                continue
            meta = self.chunk_meta[faiss_id]
            results.append({
                "score": float(score),
                "chunk_id": meta["chunk_id"],
                "record_id": meta["record_id"],
                "chunk_idx": meta["chunk_idx"],
                "document": meta["document"],
                "part": meta["part"],
                "chapter": meta["chapter"],
                "section": meta["section"],
                "page_start": meta["page_start"],
                "page_end": meta["page_end"],
                "chunk_text": self.get_text_for_meta(meta),
            })
        return results


def main():
    parser = argparse.ArgumentParser(description="Query a BGE-M3 FAISS index built by faiss_indexer.py")
    parser.add_argument("--index_dir", required=True, help="Directory produced by faiss_indexer.py --out_dir")
    parser.add_argument("--records_json", required=True, help="Path to the original _all_records.json")
    parser.add_argument("--query", required=True)
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--model_name", default=None, help="Override embedding model (default: from index_config.json)")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    retriever = FaissRetriever(
        index_dir=args.index_dir,
        records_json=args.records_json,
        model_name=args.model_name,
        device=args.device,
    )
    results = retriever.search(args.query, top_k=args.top_k)

    if not results:
        print("No results.")
        return

    for i, r in enumerate(results, 1):
        print(f"\n#{i}  score={r['score']:.4f}  chunk_id={r['chunk_id']}")
        print(f"    document: {r['document']}")
        print(f"    section : {r['section']}   pages: {r['page_start']}-{r['page_end']}")
        print(f"    text    : {r['chunk_text'][:400]}{'...' if len(r['chunk_text']) > 400 else ''}")


if __name__ == "__main__":
    main()