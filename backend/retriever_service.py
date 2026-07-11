from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from threading import Thread
from typing import Any, Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from faiss_retriever import FaissRetriever

# --------------------------------------------------------------------------- #
# Progress bar: use real tqdm if available, otherwise fall back to a minimal
# drop-in replacement so the file never crashes if tqdm isn't installed.
# --------------------------------------------------------------------------- #
try:
    from tqdm import tqdm as _tqdm

    _HAS_TQDM = True
except Exception:  # pragma: no cover - environment-dependent
    _HAS_TQDM = False

    class _tqdm:  # minimal drop-in replacement for tqdm
        def __init__(
            self,
            iterable=None,
            total: Optional[int] = None,
            desc: str = "",
            unit: str = "",
            disable: bool = False,
            leave: bool = True,
        ) -> None:
            self.iterable = iterable
            if total is not None:
                self.total = total
            elif iterable is not None and hasattr(iterable, "__len__"):
                self.total = len(iterable)
            else:
                self.total = None
            self.desc = desc
            self.unit = unit
            self.disable = disable
            self.n = 0
            if not self.disable and self.desc:
                print(f"[progress] {self.desc}: starting (total={self.total or '?'})", file=sys.stderr, flush=True)

        def __iter__(self):
            for item in self.iterable:
                yield item
                self.update(1)
            self.close()

        def update(self, n: int = 1) -> None:
            self.n += n

        def set_description(self, desc: str) -> None:
            self.desc = desc

        def close(self) -> None:
            if not self.disable and self.desc:
                print(f"[progress] {self.desc}: done ({self.n}/{self.total or self.n})", file=sys.stderr, flush=True)

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb) -> None:
            self.close()


tqdm = _tqdm


class ICAORetrieverService:
    """RAG service for ICAO document retrieval and answer generation.

    All progress/status messages are printed to stderr (via `_log` / `_stage`)
    so they never interfere with JSON printed to stdout.

    NOTE on LLM calling convention:
    Qwen2.5-Instruct models are trained on a chat format (<|im_start|>...<|im_end|>).
    Feeding them a raw, un-templated string makes them treat the prompt as a partial
    transcript and "continue" it (hallucinating fake "Human:"/"Assistant:" turns).
    To avoid this, all LLM calls in this file go through `_llm_generate`, which:
      1. Builds proper chat messages and uses `tokenizer.apply_chat_template(...)`.
      2. Passes both the tokenizer's EOS token and Qwen's `<|im_end|>` token as
         valid stop tokens.
      3. Optionally attaches a `StoppingCriteria` that aborts generation the moment
         known "leak" markers (e.g. "Human:", "Task:") start appearing.
      4. Runs generated text through `_strip_contamination` as a final safety net.

    NOTE on multilingual support:
    The FAISS index (built with BGE-M3) and the underlying ICAO records are English-only,
    so retrieval quality is best when the *search* query is English. Users, however, may
    ask in any language. To bridge this:
      1. `_detect_language_and_translate` runs FIRST and asks Qwen to (a) detect the
         language of the raw user prompt and (b) translate it into English. Every
         downstream retrieval step (`refine_query`, `retriever.search`, keyword
         reranking) operates on this English text, since that's what the BGE-M3 index
         was built against.
      2. The detected language name is then threaded through to `_generate_casual_payload`
         / `_generate_qa_payload`, which instruct Qwen to write the final answer (and, for
         `qa`, the question/options/explanation) back in the user's original language,
         even though the retrieved context chunks themselves stay in English.
      3. If the LLM is unavailable, translation is skipped and the pipeline transparently
         falls back to treating the prompt as English (previous behavior).
    """

    # Markers that indicate the model has started hallucinating a fake transcript
    # continuation instead of answering. Used both as generation stop-strings and
    # as a post-hoc cut point.
    _LEAK_MARKERS_STOP = [
        "Human:",
        "H:",
        "Task:",
        "User request",
        "Assistant:",
        "ICAO Retrieval Assistant",
        "Rewritten query:",
    ]
    _LEAK_MARKERS = [m.lower() for m in _LEAK_MARKERS_STOP] + ["system:"]

    def __init__(
        self,
        index_dir: Optional[str] = None,
        records_json: Optional[str] = None,
        embedding_model: str = "BAAI/bge-m3",
        llm_model: str = "Qwen/Qwen2.5-3B-Instruct",
        device: Optional[str] = None,
        top_k: int = 5,
        use_kg: bool = False,
        show_progress: bool = True,
        quantize: Optional[str] = None,
    ) -> None:
        self.index_dir = Path(index_dir or ROOT / "faiss_store").resolve()
        self.records_json = Path(records_json or ROOT / "icao-annexes-json" / "_all_records.json").resolve()
        self.embedding_model = embedding_model
        self.llm_model = llm_model
        self.device = device
        self.top_k = top_k
        self.use_kg = use_kg
        self.show_progress = show_progress
        # "int4" / "int8" -> load the LLM quantized via bitsandbytes (needs
        # `pip install bitsandbytes accelerate` and a CUDA GPU). None/"" ->
        # normal full-precision (bf16/fp16/fp32) loading, same as before.
        self.quantize = (quantize or "").strip().lower() or None
        if self.quantize not in (None, "int4", "int8"):
            raise ValueError(f"quantize must be 'int4', 'int8', or None, got {quantize!r}")

        self._log("Initializing ICAORetrieverService...")
        self._log(f"Index dir     : {self.index_dir}")
        self._log(f"Records json  : {self.records_json}")
        self._log(f"Embedding model: {self.embedding_model}")
        self._log(f"LLM model     : {self.llm_model}")

        with self._stage(f"Loading FAISS retriever ({self.embedding_model})"):
            self.retriever = FaissRetriever(
                index_dir=str(self.index_dir),
                records_json=str(self.records_json),
                model_name=self.embedding_model,
                device=self.device,
            )

        self.tokenizer = None
        self.model = None
        self.model_device = None  # cached torch.device, decided once in _ensure_llm()
        self.llm_ready = False
        self.llm_error = None
        self._ensure_llm()

        if self.llm_ready:
            self._log("Service ready (LLM enabled).")
        else:
            self._log("Service ready (LLM unavailable — will use fallback heuristics).")

    # ------------------------------------------------------------------ #
    # Progress helpers
    # ------------------------------------------------------------------ #

    def _log(self, message: str) -> None:
        if not self.show_progress:
            return
        timestamp = datetime.now().strftime("%H:%M:%S")
        print(f"[{timestamp}] [retriever_service] {message}", file=sys.stderr, flush=True)

    @contextmanager
    def _stage(self, name: str, step: Optional[int] = None, total: Optional[int] = None):
        prefix = f"[{step}/{total}] " if step and total else ""
        start = time.time()
        self._log(f"{prefix}> {name}...")
        try:
            yield
        except Exception:
            elapsed = time.time() - start
            self._log(f"{prefix}x {name} FAILED ({elapsed:.2f}s)")
            raise
        else:
            elapsed = time.time() - start
            self._log(f"{prefix}\u2713 {name} done ({elapsed:.2f}s)")

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def handle_request(self, request: Dict[str, Any]) -> Dict[str, Any]:
        prompt = request.get("prompt") or request.get("user_prompt") or request.get("question") or ""
        if not prompt:
            raise ValueError("request must contain a non-empty prompt/user_prompt/question")

        task = request.get("task") or "casual_answer"
        top_k = int(request.get("top_k") or self.top_k)
        self._log(f"Handling request | task={task} | top_k={top_k}")
        return self.retrieve_answer(prompt, task=task, top_k=top_k)

    def retrieve_answer(self, user_prompt: str, task: str = "casual_answer", top_k: int = 5) -> Dict[str, Any]:
        task = (task or "casual_answer").strip().lower()
        top_k = max(1, int(top_k or self.top_k))

        stage_names = ["Analyze query (detect+translate+refine)", "Vector search (dual-query)"]
        if self.use_kg:
            stage_names.append("KG expand")
        stage_names += ["Rerank hits", "Build context", f"Generate answer ({task})"]
        total_stages = len(stage_names)

        preview = user_prompt if len(user_prompt) <= 80 else user_prompt[:77] + "..."
        self._log(f"Starting retrieval pipeline ({total_stages} stages) for prompt: {preview!r}")

        # The FAISS index / ICAO records are English-only, so we translate a
        # non-English prompt into English BEFORE doing any retrieval, and
        # remember the detected language so the final answer can be written
        # back in it. Detection+translation+refinement now happen in a single
        # combined LLM call (`_analyze_query`) instead of two separate ones.
        step = 1
        with self._stage(stage_names[step - 1], step, total_stages):
            analysis = self._analyze_query(user_prompt, task=task)
        language_code = analysis["language_code"]
        language_name = analysis["language_name"]
        english_prompt = analysis["english_prompt"]
        refined_query = analysis["refined_query"]
        self._log(
            f"Detected language: {language_name} ({language_code}); "
            f"english_prompt={english_prompt!r}; refined_query={refined_query!r}"
        )
        step += 1

        # Fetch a larger pool than top_k so the reranker has real candidates to
        # work with, then trim back down to top_k after reranking.
        fetch_k = max(top_k * 2, top_k + 5)

        with self._stage(stage_names[step - 1], step, total_stages):
            # Retrieve using BOTH the English prompt and the LLM-refined query,
            # then merge/dedupe. This way we don't lose recall when the
            # rewritten query drifts from the user's original (translated)
            # wording. Both searches run against the English-only index, so we
            # always search with `english_prompt`, never the raw `user_prompt`.
            same_query = refined_query.strip().lower() == english_prompt.strip().lower()
            if not same_query and hasattr(self.retriever, "search_batch"):
                # One embedding-model call for both queries instead of two
                # separate ones (search_batch batches embed + FAISS search).
                hits_refined, hits_original = self.retriever.search_batch(
                    [refined_query, english_prompt], top_k=fetch_k
                )
                self._log(
                    f"  batched search (refined+english, 1 embed call) -> "
                    f"{len(hits_refined)} + {len(hits_original)} hit(s)"
                )
            else:
                hits_refined = self.retriever.search(refined_query, top_k=fetch_k)
                self._log(f"  refined-query search -> {len(hits_refined)} hit(s)")
                if not same_query:
                    hits_original = self.retriever.search(english_prompt, top_k=fetch_k)
                    self._log(f"  english-prompt search -> {len(hits_original)} hit(s)")
                else:
                    hits_original = []
            vector_hits = self._merge_hit_lists(hits_refined, hits_original)
        self._log(
            f"Vector search returned {len(vector_hits)} unique hit(s) "
            f"(refined={len(hits_refined)}, original={len(hits_original)})"
        )
        step += 1

        kg_hits: List[Dict[str, Any]] = []
        if self.use_kg:
            with self._stage(stage_names[step - 1], step, total_stages):
                kg_hits = self._kg_expand_query(english_prompt, refined_query, vector_hits, top_k=top_k)
            self._log(f"KG expansion returned {len(kg_hits)} extra hit(s)")
            step += 1

        with self._stage(stage_names[step - 1], step, total_stages):
            ranked_hits = self._rerank_hits(english_prompt, refined_query, vector_hits, kg_hits)
        step += 1

        context_chunks = ranked_hits[:top_k]
        self._log(f"Selected top_k={top_k} chunk(s) for context/generation after reranking.")

        with self._stage(stage_names[step - 1], step, total_stages):
            context_text = self._build_context(context_chunks)
        step += 1

        with self._stage(stage_names[step - 1], step, total_stages):
            if task == "qa":
                payload = self._generate_qa_payload(
                    user_prompt, refined_query, context_chunks, language_name=language_name
                )
            else:
                payload = self._generate_casual_payload(
                    user_prompt, refined_query, context_chunks, language_name=language_name
                )

        payload["user_prompt"] = user_prompt
        payload["refined_query"] = refined_query
        payload["task"] = task
        payload["detected_language"] = language_name
        payload["detected_language_code"] = language_code
        if language_code != "en":
            payload["english_query"] = english_prompt

        if context_chunks:
            first_hit = context_chunks[0]
            payload["document"] = first_hit.get("document")
            payload["part"] = first_hit.get("part")
            payload["chapter"] = first_hit.get("chapter")
            payload["section"] = first_hit.get("section")
            payload["page_start"] = first_hit.get("page_start")
            payload["page_end"] = first_hit.get("page_end")

        # Full list of references covering ALL retrieved/reranked chunks (not
        # just the top hit), so the frontend can display the complete source
        # list used to build the answer.
        payload["references"] = self._build_references(context_chunks)

        payload = {k: v for k, v in payload.items() if v not in (None, "", [], {})}
        self._log("Pipeline complete.")
        return payload

    # ------------------------------------------------------------------ #
    # Hit-list merging
    # ------------------------------------------------------------------ #

    @staticmethod
    def _merge_hit_lists(*hit_lists: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Merge multiple ranked hit lists, deduping by chunk_id and keeping the
        best (highest) similarity score seen for each chunk across lists."""
        merged: Dict[Any, Dict[str, Any]] = {}
        order: List[Any] = []
        for hits in hit_lists:
            for hit in hits:
                chunk_id = hit.get("chunk_id")
                key = chunk_id if chunk_id is not None else id(hit)
                if key not in merged:
                    merged[key] = dict(hit)
                    order.append(key)
                else:
                    existing_score = float(merged[key].get("score", 0.0))
                    new_score = float(hit.get("score", 0.0))
                    if new_score > existing_score:
                        merged[key]["score"] = new_score
        return [merged[key] for key in order]

    # ------------------------------------------------------------------ #
    # Language detection + translation
    #
    # The BGE-M3 FAISS index and the ICAO records behind it are English-only.
    # `_detect_language_and_translate` asks Qwen, in a single call, to detect
    # the language the user wrote in and translate the message into English so
    # every downstream retrieval step (refine_query / retriever.search /
    # keyword reranking) always runs against English text — regardless of
    # what language the user actually asked in.
    # ------------------------------------------------------------------ #

    def _detect_language_and_translate(self, user_prompt: str) -> Dict[str, str]:
        """Detect the language of `user_prompt` and translate it to English.

        Returns a dict with:
          - "language_code": best-effort ISO 639-1 code (e.g. "en", "vi", "fr")
          - "language_name": human-readable English name (e.g. "Vietnamese")
          - "english_prompt": the prompt translated into English, used for all
            retrieval (search/refine/rerank). If the prompt is already English,
            this is the prompt unchanged (not paraphrased).

        Falls back to treating the prompt as English (previous behavior) if the
        LLM is unavailable or returns something unparseable, so retrieval never
        breaks even without translation support.
        """
        default = {"language_code": "en", "language_name": "English", "english_prompt": user_prompt}
        if not user_prompt:
            return default

        if not self.llm_ready:
            self._log("LLM unavailable, skipping language detection/translation (assuming English).")
            return default

        system_prompt = (
            "You are a language detection and translation assistant for a retrieval system whose "
            "documents are English-only. Reply with a single compact JSON object and NOTHING else: "
            "no explanations, no markdown code fences, no extra conversation turns. The JSON must "
            "contain exactly these fields: \"language_code\" (ISO 639-1 code of the language the "
            "user wrote in, e.g. \"en\", \"vi\", \"fr\", \"ja\", \"zh\"), \"language_name\" (the "
            "English name of that language, e.g. \"Vietnamese\"), and \"english_prompt\" (the "
            "user's message translated into fluent, natural English, preserving its full meaning "
            "and intent as a search query; if the message is already in English, copy it "
            "unchanged rather than paraphrasing it)."
        )
        user_content = f"User message: {user_prompt}"

        self._log("Detecting language and translating query to English via LLM...")
        llm_output = self._llm_generate(
            user_content,
            system_prompt=system_prompt,
            max_new_tokens=256,
            stop_strings=self._LEAK_MARKERS_STOP,
        )
        if llm_output:
            self._log(f"Raw language-detect LLM output: {llm_output!r}")
        parsed = self._parse_llm_json(llm_output)
        if parsed and self._clean_text(str(parsed.get("english_prompt") or "")):
            language_code = self._clean_text(str(parsed.get("language_code") or "en")).lower()[:10] or "en"
            language_name = self._clean_text(str(parsed.get("language_name") or "English")) or "English"
            english_prompt = self._clean_text(str(parsed.get("english_prompt")))
            return {
                "language_code": language_code,
                "language_name": language_name,
                "english_prompt": english_prompt,
            }

        self._log("Language detection/translation unavailable or invalid; assuming English.")
        return default

    # ------------------------------------------------------------------ #
    # Query refinement
    # ------------------------------------------------------------------ #

    def refine_query(self, user_prompt: str, task: str = "casual_answer") -> str:
        if not user_prompt:
            return ""

        system_prompt = (
            "You are an ICAO retrieval query rewriter. You output exactly ONE line of plain text: "
            "the rewritten search query. Never output role labels such as 'Human:' or 'Assistant:', "
            "never output explanations, examples, or additional conversation turns."
        )
        user_content = (
            f"Task: {task}\n"
            f"User request: {user_prompt}\n\n"
            "Rewrite the user request above into a short, unambiguous search query optimized for "
            "a vector database. Output only the rewritten query text, nothing else."
        )

        if self.llm_ready:
            self._log("Refining query via LLM...")
        refined = self._llm_generate(
            user_content,
            system_prompt=system_prompt,
            max_new_tokens=64,
            stop_strings=self._LEAK_MARKERS_STOP,
        )
        if refined:
            self._log(f"Raw refine-query LLM output: {refined!r}")
            refined = self._strip_contamination(refined)
            # Extra safety net: only ever keep the first non-empty line.
            for line in refined.splitlines():
                line = line.strip()
                if line:
                    refined = line
                    break
            refined = self._clean_text(refined)
            if refined:
                if len(refined) > 1024:
                    refined = refined[:1024]
                return refined

        self._log("LLM refine unavailable/empty, using fallback keyword extraction.")
        return self._fallback_refine_query(user_prompt)

    def _fallback_refine_query(self, user_prompt: str) -> str:
        text = self._clean_text(user_prompt)
        if not text:
            return ""
        tokens = re.findall(r"[A-Za-z0-9]+", text.lower())
        tokens = [t for t in tokens if len(t) > 2]
        return " ".join(tokens[:20])

    # ------------------------------------------------------------------ #
    # Combined analyze step (language detect + translate + refine)
    #
    # `_detect_language_and_translate` and `refine_query` above are each a
    # full LLM round-trip. Every round-trip pays a fixed cost (prompt
    # prefill, spinning up the TextIteratorStreamer thread, etc.) on top of
    # the tokens actually generated, so calling them back-to-back on every
    # request was 2 round-trips before generation even started. `_analyze_query`
    # asks the LLM to do both jobs in ONE call instead, cutting that to 1.
    # The two standalone methods are kept as-is (not removed) so anything
    # else calling them directly keeps working unchanged.
    # ------------------------------------------------------------------ #

    def _analyze_query(self, user_prompt: str, task: str = "casual_answer") -> Dict[str, str]:
        """Detect language, translate to English, AND refine into a search
        query — all in a single LLM call.

        Returns a dict with: language_code, language_name, english_prompt,
        refined_query. Falls back to the same heuristics used by
        `_detect_language_and_translate` / `_fallback_refine_query` (calling
        the standalone methods as a safety net) if the LLM is unavailable or
        returns something unparseable, so output quality never regresses
        relative to the previous 2-call flow.
        """
        default = {"language_code": "en", "language_name": "English", "english_prompt": user_prompt}
        if not user_prompt:
            return {**default, "refined_query": ""}

        if not self.llm_ready:
            self._log("LLM unavailable, skipping combined analyze (assuming English, fallback refine).")
            return {**default, "refined_query": self._fallback_refine_query(user_prompt)}

        system_prompt = (
            "You are a language-detection, translation, and search-query-rewriting assistant for "
            "a retrieval system whose documents are English-only. Reply with a single compact "
            "JSON object and NOTHING else: no explanations, no markdown code fences, no extra "
            "conversation turns. The JSON must contain exactly these fields: \"language_code\" "
            "(ISO 639-1 code of the language the user wrote in, e.g. \"en\", \"vi\", \"fr\", "
            "\"ja\", \"zh\"), \"language_name\" (the English name of that language, e.g. "
            "\"Vietnamese\"), \"english_prompt\" (the user's message translated into fluent, "
            "natural English, preserving its full meaning and intent; if already English, copy "
            "it unchanged rather than paraphrasing it), and \"refined_query\" (a short, "
            "unambiguous English search query optimized for a vector database, rewritten from "
            "english_prompt for the given task; never role labels, explanations, or extra turns)."
        )
        user_content = f"Task: {task}\nUser message: {user_prompt}"

        self._log("Analyzing query via LLM (detect+translate+refine in 1 call)...")
        llm_output = self._llm_generate(
            user_content,
            system_prompt=system_prompt,
            max_new_tokens=320,
            stop_strings=self._LEAK_MARKERS_STOP,
        )
        if llm_output:
            self._log(f"Raw analyze-query LLM output: {llm_output!r}")
        parsed = self._parse_llm_json(llm_output)
        if parsed and self._clean_text(str(parsed.get("english_prompt") or "")):
            language_code = self._clean_text(str(parsed.get("language_code") or "en")).lower()[:10] or "en"
            language_name = self._clean_text(str(parsed.get("language_name") or "English")) or "English"
            english_prompt = self._clean_text(str(parsed.get("english_prompt")))
            refined_query = self._clean_text(str(parsed.get("refined_query") or "")) or english_prompt
            if len(refined_query) > 1024:
                refined_query = refined_query[:1024]
            return {
                "language_code": language_code,
                "language_name": language_name,
                "english_prompt": english_prompt,
                "refined_query": refined_query,
            }

        self._log("Combined analyze unavailable/invalid; falling back to the 2-call path for this request.")
        lang_info = self._detect_language_and_translate(user_prompt)
        refined_query = self.refine_query(lang_info["english_prompt"], task=task)
        return {**lang_info, "refined_query": refined_query}

    # ------------------------------------------------------------------ #
    # Retrieval + reranking
    # ------------------------------------------------------------------ #

    def _kg_expand_query(self, user_prompt: str, refined_query: str, vector_hits: List[Dict[str, Any]], top_k: int) -> List[Dict[str, Any]]:
        if not self.use_kg:
            return []

        # Lightweight KG-style expansion using document titles and chunk metadata.
        # If Neo4j is configured later, this method can be upgraded to query the graph
        # directly; for now it performs document-level expansion based on metadata overlap.
        expanded = []
        seen = {hit.get("chunk_id") for hit in vector_hits if hit.get("chunk_id")}
        keywords = self._extract_keywords(user_prompt + " " + refined_query)
        for hit in tqdm(vector_hits, desc="KG expanding", unit="hit", disable=not self.show_progress, leave=False):
            doc_name = (hit.get("document") or "").lower()
            overlap = sum(1 for kw in keywords if kw and kw.lower() in doc_name)
            if overlap > 0 and hit.get("chunk_id") not in seen:
                expanded.append(hit)
                seen.add(hit.get("chunk_id"))
        return expanded[:top_k]

    def _rerank_hits(
        self,
        user_prompt: str,
        refined_query: str,
        vector_hits: List[Dict[str, Any]],
        kg_hits: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        keywords = self._extract_keywords(user_prompt + " " + refined_query)
        ranked: List[Dict[str, Any]] = []
        seen = set()
        combined = vector_hits + kg_hits

        for hit in tqdm(combined, desc="Reranking hits", unit="hit", disable=not self.show_progress, leave=False):
            chunk_id = hit.get("chunk_id")
            if not chunk_id or chunk_id in seen:
                continue
            seen.add(chunk_id)

            text = (hit.get("chunk_text") or "").lower()
            doc = (hit.get("document") or "").lower()
            chapter = (hit.get("chapter") or "").lower()
            section = (hit.get("section") or "").lower()

            score = float(hit.get("score", 0.0))
            overlap = sum(1 for kw in keywords if kw and kw.lower() in text)
            score += overlap * 0.05
            if any(kw and kw.lower() in doc for kw in keywords):
                score += 0.15
            if any(kw and kw.lower() in chapter for kw in keywords):
                score += 0.10
            if any(kw and kw.lower() in section for kw in keywords):
                score += 0.10

            hit = dict(hit)
            hit["reranked_score"] = score
            ranked.append(hit)

        ranked.sort(key=lambda x: x.get("reranked_score", 0.0), reverse=True)
        self._log(f"Reranked {len(ranked)} unique hit(s)")
        return ranked

    def _build_context(self, hits: List[Dict[str, Any]]) -> str:
        if not hits:
            self._log("No chunks to build context from.")
            return "No relevant context found."

        lines = []
        for idx, hit in enumerate(
            tqdm(hits, desc="Building context", unit="chunk", disable=not self.show_progress, leave=False), 1
        ):
            meta = []
            for key in ["document", "part", "chapter", "section"]:
                value = hit.get(key)
                if value not in (None, ""):
                    meta.append(f"{key}: {value}")
            if hit.get("page_start") or hit.get("page_end"):
                meta.append(f"pages: {hit.get('page_start') or '?'}-{hit.get('page_end') or '?'}")
            location = " | ".join(meta) if meta else "location: unknown"
            chunk_text = self._clean_text(hit.get("chunk_text") or "")

            # Detailed per-chunk logging: metadata + score + full chunk text,
            # printed to stderr so it never pollutes the JSON on stdout.
            self._log(
                f"Chunk [{idx}/{len(hits)}] chunk_id={hit.get('chunk_id')!r} "
                f"score={hit.get('score')} reranked_score={hit.get('reranked_score')} | {location}"
            )
            self._log(f"Chunk [{idx}/{len(hits)}] text: {chunk_text}")

            lines.append(f"[{idx}] {location}\n{chunk_text}")
        return "\n\n".join(lines)

    def _build_references(self, hits: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Build the full list of source references for every retrieved chunk
        (not just the top hit), so callers/frontends can show all k sources
        actually used to build the answer."""
        references = []
        for idx, hit in enumerate(hits, 1):
            chunk_text = self._clean_text(hit.get("chunk_text") or "")
            snippet = chunk_text if len(chunk_text) <= 300 else chunk_text[:297] + "..."
            references.append(
                {
                    "rank": idx,
                    "chunk_id": hit.get("chunk_id"),
                    "document": hit.get("document"),
                    "part": hit.get("part"),
                    "chapter": hit.get("chapter"),
                    "section": hit.get("section"),
                    "page_start": hit.get("page_start"),
                    "page_end": hit.get("page_end"),
                    "score": hit.get("score"),
                    "reranked_score": hit.get("reranked_score"),
                    "snippet": snippet,
                }
            )
        return references

    # ------------------------------------------------------------------ #
    # LLM integration
    # ------------------------------------------------------------------ #

    def _ensure_llm(self) -> None:
        self._log(f"Loading LLM: {self.llm_model}")
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except Exception as exc:  # pragma: no cover - environment-dependent
            self.llm_error = str(exc)
            self._log(f"transformers not available, LLM disabled: {exc}")
            return

        try:
            import torch
        except Exception as exc:  # pragma: no cover - environment-dependent
            self.llm_error = str(exc)
            self._log(f"torch not available, LLM disabled: {exc}")
            return

        try:
            with self._stage("Loading tokenizer"):
                self.tokenizer = AutoTokenizer.from_pretrained(self.llm_model)

            # Decide the device ONCE here (not on every _llm_generate call) and
            # cache it on self.model_device, so generation never has to
            # recompute it or call .to(device) again after this.
            if torch.cuda.is_available() and self.device != "cpu":
                self.model_device = torch.device(self.device or "cuda")
            else:
                self.model_device = torch.device("cpu")

            # Quantized loading (int4/int8 via bitsandbytes) needs a CUDA
            # device and the bitsandbytes/accelerate packages. If either is
            # missing, log a warning and fall back to normal full-precision
            # loading instead of crashing the whole service.
            quantization_config = None
            if self.quantize:
                if self.model_device.type != "cuda":
                    self._log(
                        f"WARNING: quantize={self.quantize!r} requested but no CUDA device is "
                        "available; ignoring and loading full-precision instead."
                    )
                    self.quantize = None
                else:
                    try:
                        from transformers import BitsAndBytesConfig
                        import bitsandbytes  # noqa: F401  (import-checks availability)
                    except Exception as exc:
                        self._log(
                            f"WARNING: quantize={self.quantize!r} requested but bitsandbytes is not "
                            f"installed ({exc}). Install with: pip install bitsandbytes accelerate. "
                            "Falling back to full-precision loading."
                        )
                        self.quantize = None
                    else:
                        compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                        if self.quantize == "int4":
                            quantization_config = BitsAndBytesConfig(
                                load_in_4bit=True,
                                bnb_4bit_compute_dtype=compute_dtype,
                                bnb_4bit_quant_type="nf4",
                                bnb_4bit_use_double_quant=True,
                            )
                        else:  # "int8"
                            quantization_config = BitsAndBytesConfig(load_in_8bit=True)

            if quantization_config is not None:
                # bitsandbytes places quantized layers on-device itself via
                # `device_map`; calling .to(device) afterwards on an already
                # quantized model is unsupported, so we deliberately skip it
                # (unlike the full-precision branch below).
                self._log(
                    f"Loading model weights quantized ({self.quantize}, bitsandbytes) on "
                    f"{self.model_device}..."
                )
                with self._stage(f"Loading model weights (quantized {self.quantize}, this can take a while on first run)"):
                    self.model = AutoModelForCausalLM.from_pretrained(
                        self.llm_model,
                        quantization_config=quantization_config,
                        device_map=str(self.model_device),
                    )
            else:
                # Load weights directly in the right dtype instead of defaulting
                # to fp32. Qwen2.5-Instruct checkpoints are published in
                # bfloat16; generating in fp32 on GPU runs ~2x slower for no
                # quality gain. CPU stays fp32 since bf16 kernel support is
                # inconsistent there.
                if self.model_device.type == "cuda":
                    torch_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                else:
                    torch_dtype = torch.float32
                self._log(f"Loading model weights in {torch_dtype} on {self.model_device}...")
                with self._stage("Loading model weights (this can take a while on first run)"):
                    try:
                        # Newer transformers renamed the kwarg torch_dtype -> dtype
                        # (torch_dtype still works but logs a deprecation warning).
                        self.model = AutoModelForCausalLM.from_pretrained(self.llm_model, dtype=torch_dtype)
                    except TypeError:
                        # Older transformers doesn't know "dtype" yet.
                        self.model = AutoModelForCausalLM.from_pretrained(self.llm_model, torch_dtype=torch_dtype)
                    self.model.to(self.model_device)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            if getattr(self.tokenizer, "chat_template", None) is None:
                self._log(
                    "WARNING: tokenizer has no chat_template — Qwen Instruct models expect one. "
                    "Falling back to plain-text prompting, which is more prone to transcript "
                    "hallucination ('Human:'/'Assistant:' leakage)."
                )
            self.model.eval()
            self.llm_ready = True
        except Exception as exc:  # pragma: no cover - environment-dependent
            self.llm_error = str(exc)
            self.llm_ready = False
            self._log(f"LLM load failed: {exc}")

    def _get_eos_token_ids(self) -> List[int]:
        """Qwen chat models end a turn with the special '<|im_end|>' token, which is
        NOT necessarily the same as tokenizer.eos_token_id. If we only stop on the
        generic eos token, generation can run past the assistant's turn and start
        hallucinating a new fake turn. We stop on either."""
        eos_ids: List[int] = []
        if self.tokenizer.eos_token_id is not None:
            eos_ids.append(self.tokenizer.eos_token_id)
        try:
            im_end_id = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
            unk_id = getattr(self.tokenizer, "unk_token_id", None)
            if im_end_id is not None and im_end_id != unk_id and im_end_id not in eos_ids:
                eos_ids.append(im_end_id)
        except Exception:
            pass
        return eos_ids or [self.tokenizer.eos_token_id]

    def _build_stopping_criteria(self, prompt_len: int, stop_strings: Optional[List[str]]):
        """Builds a StoppingCriteria that aborts generation as soon as the decoded
        continuation contains one of `stop_strings`. This is a defense-in-depth
        measure on top of the chat template / eos fix, in case the model still
        starts drifting into a fake transcript."""
        if not stop_strings:
            return None
        try:
            from transformers import StoppingCriteria, StoppingCriteriaList
        except Exception:
            return None

        tokenizer = self.tokenizer
        needles = list(stop_strings)

        class _StopOnSubstrings(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):  # noqa: D401
                generated_ids = input_ids[0][prompt_len:]
                if generated_ids.shape[0] == 0:
                    return False
                text = tokenizer.decode(generated_ids, skip_special_tokens=True)
                return any(needle in text for needle in needles)

        return StoppingCriteriaList([_StopOnSubstrings()])

    @classmethod
    def _strip_contamination(cls, text: str) -> str:
        """Cuts `text` at the first point where a known transcript-leak marker
        appears (e.g. 'Human:', 'Task:'), so any hallucinated continuation never
        reaches downstream parsing/display."""
        if not text:
            return text
        lowered = text.lower()
        cut_at = len(text)
        for marker in cls._LEAK_MARKERS:
            idx = lowered.find(marker)
            if idx != -1:
                cut_at = min(cut_at, idx)
        return text[:cut_at].strip()

    def _llm_generate(
        self,
        user_content: str,
        system_prompt: Optional[str] = None,
        max_new_tokens: int = 256,
        stop_strings: Optional[List[str]] = None,
    ) -> Optional[str]:
        if not self.llm_ready or self.model is None or self.tokenizer is None:
            return None

        try:
            import torch
        except Exception:
            return None

        try:
            messages: List[Dict[str, str]] = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": user_content})

            used_chat_template = True
            attention_mask = None
            try:
                encoded = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_tensors="pt",
                    return_dict=True,
                )
                input_ids = encoded["input_ids"]
                attention_mask = encoded.get("attention_mask")
            except TypeError:
                # Older transformers: apply_chat_template doesn't support return_dict.
                input_ids = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_tensors="pt",
                )
                attention_mask = torch.ones_like(input_ids)
            except Exception as exc:
                # No chat template on this tokenizer at all -> legacy plain-text prompt.
                used_chat_template = False
                self._log(f"Chat template unavailable ({exc}); falling back to plain-text prompt.")
                text = f"{system_prompt}\n\n{user_content}" if system_prompt else user_content
                tokenized = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=2048)
                input_ids = tokenized["input_ids"]
                attention_mask = tokenized.get("attention_mask")

            self._log(
                f"Tokenized prompt ({input_ids.shape[1]} tokens, chat_template={used_chat_template})..."
            )

            # Device was already decided once in _ensure_llm() and the model
            # moved there at load time; reuse the cached device instead of
            # recomputing it and calling .to() again on every single call.
            model_device = self.model_device or torch.device("cpu")

            inputs: Dict[str, Any] = {"input_ids": input_ids.to(model_device)}
            if attention_mask is not None:
                inputs["attention_mask"] = attention_mask.to(model_device)

            prompt_len = input_ids.shape[1]
            stopping_criteria = self._build_stopping_criteria(prompt_len, stop_strings)

            return self._generate_with_progress(
                inputs, max_new_tokens, model_device, stopping_criteria=stopping_criteria
            )
        except Exception as exc:  # pragma: no cover - environment-dependent
            self.llm_error = str(exc)
            self._log(f"Generation failed: {exc}")
            return None

    def _generate_with_progress(
        self,
        inputs: Dict[str, Any],
        max_new_tokens: int,
        model_device,
        stopping_criteria=None,
    ) -> str:
        """Generate text, showing a live token-by-token progress bar when possible."""
        try:
            from transformers import TextIteratorStreamer
        except Exception:
            return self._generate_blocking(inputs, max_new_tokens, stopping_criteria=stopping_criteria)

        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)
        generation_kwargs = dict(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=self.tokenizer.eos_token_id,
            eos_token_id=self._get_eos_token_ids(),
            streamer=streamer,
        )
        if stopping_criteria is not None:
            generation_kwargs["stopping_criteria"] = stopping_criteria

        self._log(f"Generating on {model_device} (max_new_tokens={max_new_tokens})...")
        thread = Thread(target=self.model.generate, kwargs=generation_kwargs)
        thread.start()

        output_text = ""
        try:
            with tqdm(
                total=max_new_tokens, desc="LLM generate", unit="tok", disable=not self.show_progress, leave=False
            ) as pbar:
                for chunk in streamer:
                    output_text += chunk
                    pbar.update(1)
        finally:
            thread.join()

        output_text = output_text.strip()
        self._log(f"Generation complete ({len(output_text)} chars).")
        return output_text

    def _generate_blocking(
        self,
        inputs: Dict[str, Any],
        max_new_tokens: int,
        stopping_criteria=None,
    ) -> str:
        """Fallback path (older transformers without TextIteratorStreamer): no live
        token progress, just a start/elapsed-time log."""
        import torch

        self._log("Streaming not available in this transformers version, generating without live token progress...")
        start = time.time()
        generate_kwargs = dict(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=self.tokenizer.eos_token_id,
            eos_token_id=self._get_eos_token_ids(),
        )
        if stopping_criteria is not None:
            generate_kwargs["stopping_criteria"] = stopping_criteria
        with torch.no_grad():
            outputs = self.model.generate(**generate_kwargs)
        output_text = self.tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        self._log(f"Generation complete ({time.time() - start:.2f}s).")
        return output_text.strip()

    def _generate_casual_payload(
        self,
        user_prompt: str,
        refined_query: str,
        hits: List[Dict[str, Any]],
        language_name: str = "English",
    ) -> Dict[str, Any]:
        context = self._build_context(hits)
        is_english = not language_name or language_name.strip().lower() == "english"
        language_instruction = (
            "Write the value of the \"answer\" field in English."
            if is_english
            else (
                f"The retrieved context below is in English, and the user's original question "
                f"(given as \"User prompt\") was written in {language_name}. Write the value of "
                f"the \"answer\" field in {language_name} — translate/compose your answer into "
                f"{language_name} even though you are reasoning over English context. Do NOT "
                "translate the metadata field values (document, part, chapter, section) — copy "
                "those exactly as they appear in the context."
            )
        )
        system_prompt = (
            "You answer as a precise ICAO retrieval assistant. Reply with a single compact JSON "
            "object and NOTHING else: no explanations, no markdown code fences, no extra "
            "conversation turns. The JSON must include the fields: document, part, chapter, "
            "section, page_start, page_end, user_prompt, answer. Use the provided context to "
            f"answer the user's question. If a field is unavailable, omit it. {language_instruction}"
        )
        user_content = (
            f"User prompt: {user_prompt}\n\n"
            f"Refined prompt: {refined_query}\n\n"
            f"Context:\n{context}\n"
        )

        if self.llm_ready:
            self._log(f"Requesting LLM answer (casual_answer, language={language_name})...")
        llm_output = self._llm_generate(
            user_content,
            system_prompt=system_prompt,
            # 256 was too tight: the JSON schema puts "answer" (the longest
            # field, e.g. a multi-item Vietnamese list) LAST, after document/
            # part/chapter/section/etc, so long answers got cut off before the
            # closing brace -> invalid JSON -> the whole answer was discarded.
            # Generation still stops at EOS/<|im_end|> for short answers (see
            # do_sample=False in _generate_with_progress), so this doesn't
            # slow down the common case — it just gives long answers room to
            # finish instead of being thrown away.
            max_new_tokens=640,
            stop_strings=self._LEAK_MARKERS_STOP,
        )
        if llm_output:
            self._log(f"Raw casual_answer LLM output:\n{llm_output}")
        parsed = self._parse_llm_json(llm_output)
        if parsed:
            self._log("LLM returned a valid JSON payload.")
            return parsed

        self._log("Falling back to heuristic summary (LLM unavailable or returned invalid JSON).")
        first_hit = hits[0] if hits else {}
        answer = self._summarize_hit(first_hit, user_prompt)
        if not is_english:
            # No LLM available to translate the fallback summary, so it stays in
            # English; make that explicit rather than silently mismatching the
            # language the user asked in.
            answer = f"{answer} (Note: automatic translation to {language_name} was unavailable.)"
        return {
            "answer": answer,
            "document": first_hit.get("document"),
            "part": first_hit.get("part"),
            "chapter": first_hit.get("chapter"),
            "section": first_hit.get("section"),
            "page_start": first_hit.get("page_start"),
            "page_end": first_hit.get("page_end"),
        }

    def _generate_qa_payload(
        self,
        user_prompt: str,
        refined_query: str,
        hits: List[Dict[str, Any]],
        language_name: str = "English",
    ) -> Dict[str, Any]:
        context = self._build_context(hits)
        is_english = not language_name or language_name.strip().lower() == "english"
        language_instruction = (
            "Write the values of the \"question\", \"options\", \"correct_answer\", and "
            "\"explanation\" fields in English."
            if is_english
            else (
                f"The retrieved context below is in English, and the user's original question "
                f"(given as \"User prompt\") was written in {language_name}. Write the values of "
                f"the \"question\", \"options\", \"correct_answer\", and \"explanation\" fields in "
                f"{language_name}, even though you are reasoning over English context. Do NOT "
                "translate the metadata field values (document, part, chapter, section) — copy "
                "those exactly as they appear in the context."
            )
        )
        system_prompt = (
            "You answer as an ICAO assessment assistant. Reply with a single compact JSON object "
            "and NOTHING else: no explanations, no markdown code fences, no extra conversation "
            "turns. The JSON must include the fields: document, part, chapter, section, "
            f"page_start, page_end, question, options, correct_answer, explanation. {language_instruction}"
        )
        user_content = (
            f"User prompt: {user_prompt}\n\n"
            f"Refined prompt: {refined_query}\n\n"
            f"Context:\n{context}\n"
        )

        if self.llm_ready:
            self._log(f"Requesting LLM answer (qa, language={language_name})...")
        llm_output = self._llm_generate(
            user_content,
            system_prompt=system_prompt,
            # See casual_answer above: give the model room to finish
            # question+options+explanation instead of truncating mid-JSON.
            max_new_tokens=640,
            stop_strings=self._LEAK_MARKERS_STOP,
        )
        if llm_output:
            self._log(f"Raw qa LLM output:\n{llm_output}")
        parsed = self._parse_llm_json(llm_output)
        if parsed:
            self._log("LLM returned a valid JSON payload.")
            return parsed

        self._log("Falling back to heuristic QA payload (LLM unavailable or returned invalid JSON).")
        first_hit = hits[0] if hits else {}
        question = f"What is the main point in the retrieved ICAO content related to: {user_prompt}?"
        explanation = "The answer should be grounded in the retrieved ICAO text."
        if not is_english:
            # No LLM available to translate the fallback QA payload, so it stays
            # in English; make that explicit rather than silently mismatching
            # the language the user asked in.
            explanation = f"{explanation} (Note: automatic translation to {language_name} was unavailable.)"
        return {
            "document": first_hit.get("document"),
            "part": first_hit.get("part"),
            "chapter": first_hit.get("chapter"),
            "section": first_hit.get("section"),
            "page_start": first_hit.get("page_start"),
            "page_end": first_hit.get("page_end"),
            "question": question,
            "options": ["A. Refer to the source document", "B. Use the retrieved passage", "C. Ask another question", "D. Ignore the context"],
            "correct_answer": "A. Refer to the source document",
            "explanation": explanation,
        }

    def _parse_llm_json(self, llm_output: Optional[str]) -> Optional[Dict[str, Any]]:
        if not llm_output:
            return None
        text = self._strip_contamination(llm_output).strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*", "", text)
            text = re.sub(r"\s*```$", "", text)
        # Match a closed object first; if generation got cut off before the
        # closing brace (hit max_new_tokens mid-answer), there won't be one,
        # so fall back to "everything from the first { onward" and let
        # _repair_truncated_json try to close it below instead of giving up.
        match = re.search(r"\{.*\}", text, re.S)
        candidate = match.group(0) if match else text[text.find("{"):] if "{" in text else None
        if not candidate:
            return None
        try:
            payload = json.loads(candidate)
            if isinstance(payload, dict):
                return payload
        except Exception:
            pass

        # Best-effort recovery: the model was mid-way through a valid JSON
        # object (often mid-string, inside the long "answer"/"explanation"
        # field) when it hit max_new_tokens. Rather than discarding an
        # otherwise-correct, correct-language answer just because the last
        # closing quote/brace never got generated, close it off and retry.
        repaired = self._repair_truncated_json(candidate)
        if repaired is not None:
            self._log("Recovered a truncated JSON answer (generation hit max_new_tokens before closing it).")
            return repaired
        return None

    @staticmethod
    def _repair_truncated_json(text: str) -> Optional[Dict[str, Any]]:
        """Closes off a JSON object that was cut off mid-generation: if the
        cut happened inside a string, add the missing closing quote; then add
        as many closing braces as needed to balance the ones seen. Only ever
        called on output that already failed a normal json.loads, so this
        can't make a well-formed response worse — it can only rescue an
        otherwise-discarded one."""
        if not text:
            return None
        candidate = text.strip()
        if not candidate.startswith("{"):
            return None

        in_string = False
        escape = False
        depth = 0
        for ch in candidate:
            if escape:
                escape = False
                continue
            if ch == "\\":
                escape = True
                continue
            if ch == '"':
                in_string = not in_string
                continue
            if not in_string:
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1

        fixed = candidate
        if in_string:
            fixed += '"'
        if depth > 0:
            fixed += "}" * depth

        try:
            payload = json.loads(fixed)
            if isinstance(payload, dict):
                return payload
        except Exception:
            return None
        return None

    def _summarize_hit(self, hit: Dict[str, Any], user_prompt: str) -> str:
        text = self._clean_text(hit.get("chunk_text") or "")
        if not text:
            return f"I could not find a direct answer for: {user_prompt}"
        sentence = re.split(r"(?<=[.!?])\s+", text)[0]
        if len(sentence) > 200:
            sentence = sentence[:197] + "..."
        return sentence

    @staticmethod
    def _extract_keywords(text: str) -> List[str]:
        cleaned = re.sub(r"[^A-Za-z0-9\s]", " ", text.lower())
        tokens = [t for t in cleaned.split() if len(t) > 2]
        return list(dict.fromkeys(tokens))

    @staticmethod
    def _clean_text(text: str) -> str:
        return re.sub(r"\s+", " ", (text or "").strip())


def create_service(
    index_dir: Optional[str] = None,
    records_json: Optional[str] = None,
    embedding_model: str = "BAAI/bge-m3",
    llm_model: str = "Qwen/Qwen2.5-3B-Instruct",
    device: Optional[str] = None,
    top_k: int = 5,
    use_kg: bool = False,
    show_progress: bool = True,
    quantize: Optional[str] = None,
) -> ICAORetrieverService:
    return ICAORetrieverService(
        index_dir=index_dir,
        records_json=records_json,
        embedding_model=embedding_model,
        llm_model=llm_model,
        device=device,
        top_k=top_k,
        use_kg=use_kg,
        show_progress=show_progress,
        quantize=quantize,
    )


# --------------------------------------------------------------------------- #
# HTTP server
#
# The retriever + LLM are the expensive part to load. `create_service(...)`
# below is called EXACTLY ONCE, right before the server starts accepting
# connections. Every HTTP request afterwards reuses that same in-memory
# `ICAORetrieverService` instance — nothing gets reloaded and no subprocess
# gets spawned per request; the process just stays alive listening on a port.
# --------------------------------------------------------------------------- #

try:
    from pydantic import BaseModel, Field
except ImportError:
    BaseModel = object  # placeholder, chỉ để module import không lỗi khi thiếu pydantic
    Field = None


class QueryRequest(BaseModel):
    prompt: Optional[str] = Field(
        default=None, description="User question (any of prompt/user_prompt/question works)"
    )
    user_prompt: Optional[str] = None
    question: Optional[str] = None
    task: str = "casual_answer"
    top_k: Optional[int] = None


def create_app(service: ICAORetrieverService):
    """Build a FastAPI app wrapping an already-loaded `service` instance."""
    try:
        from fastapi import FastAPI, HTTPException
        from fastapi.middleware.cors import CORSMiddleware
    except ImportError as exc:
        raise RuntimeError(
            "FastAPI/pydantic are required to run this as a server. Install with:\n"
            '    pip install fastapi "uvicorn[standard]"'
        ) from exc

    app = FastAPI(title="ICAO Retriever Service", version="1.0.0")

    # Let a browser-based frontend on a different origin/port call this API
    # directly. Set ALLOWED_ORIGINS="https://your-frontend.com,..." in
    # production instead of leaving it wide open.
    origins_env = os.environ.get("ALLOWED_ORIGINS", "*")
    allow_origins = (
        ["*"] if origins_env.strip() == "*" else [o.strip() for o in origins_env.split(",") if o.strip()]
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allow_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # model.generate(...) on one shared model instance isn't safe to run
    # concurrently. This lock makes overlapping requests queue and run one at
    # a time instead of racing on the same GPU/model state.
    inference_lock = asyncio.Lock()

    @app.get("/")
    async def root():
        return {
            "service": "ICAO Retriever Service",
            "llm_ready": service.llm_ready,
            "endpoints": {
                "GET /health": "health check + LLM status",
                "POST /query": "body: {prompt|user_prompt|question, task, top_k} -> retrieval + generation payload",
            },
        }

    @app.get("/health")
    async def health():
        return {
            "status": "ok",
            "llm_ready": service.llm_ready,
            "llm_error": service.llm_error,
            "llm_model": service.llm_model,
            "embedding_model": service.embedding_model,
        }

    @app.post("/query")
    async def query(req: QueryRequest):
        payload = req.model_dump(exclude_none=True) if hasattr(req, "model_dump") else req.dict(exclude_none=True)
        async with inference_lock:
            try:
                # Runs the blocking, CPU/GPU-bound pipeline in a worker thread
                # so the event loop stays free to accept new connections
                # while this request is being processed.
                result = await asyncio.to_thread(service.handle_request, payload)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except Exception as exc:  # pragma: no cover - environment-dependent
                raise HTTPException(status_code=500, detail=str(exc)) from exc
        return result

    return app


def run_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    index_dir: Optional[str] = None,
    records_json: Optional[str] = None,
    embedding_model: str = "BAAI/bge-m3",
    llm_model: str = "Qwen/Qwen2.5-3B-Instruct",
    device: Optional[str] = None,
    top_k: int = 5,
    use_kg: bool = False,
    show_progress: bool = True,
    quantize: Optional[str] = None,
) -> None:
    """Load the model(s) once, then block forever serving HTTP requests."""
    try:
        import uvicorn
    except ImportError as exc:
        raise RuntimeError(
            "uvicorn is required to run this as a server. Install with:\n"
            '    pip install fastapi "uvicorn[standard]"'
        ) from exc

    service = create_service(
        index_dir=index_dir,
        records_json=records_json,
        embedding_model=embedding_model,
        llm_model=llm_model,
        device=device,
        top_k=top_k,
        use_kg=use_kg,
        show_progress=show_progress,
        quantize=quantize,
    )
    app = create_app(service)

    print(
        f"[retriever_service] Ready. Listening on http://{host}:{port}  (GET /health, POST /query)",
        file=sys.stderr,
        flush=True,
    )
    # IMPORTANT: keep a single worker (the default below). Extra worker
    # processes would each load their own copy of the LLM into memory.
    uvicorn.run(app, host=host, port=port, log_level="info" if show_progress else "warning")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ICAO Retriever Service")
    parser.add_argument("--host", default=os.environ.get("HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)))
    parser.add_argument("--index-dir", default=os.environ.get("INDEX_DIR"))
    parser.add_argument("--records-json", default=os.environ.get("RECORDS_JSON"))
    parser.add_argument("--embedding-model", default=os.environ.get("EMBEDDING_MODEL", "BAAI/bge-m3"))
    parser.add_argument("--llm-model", default=os.environ.get("LLM_MODEL", "Qwen/Qwen2.5-3B-Instruct"))
    parser.add_argument("--device", default=os.environ.get("DEVICE"))
    parser.add_argument("--top-k", type=int, default=int(os.environ.get("TOP_K", 5)))
    parser.add_argument("--use-kg", action="store_true", default=os.environ.get("USE_KG", "0") == "1")
    parser.add_argument(
        "--quantize",
        choices=["int4", "int8"],
        default=os.environ.get("QUANTIZE") or None,
        help="load the LLM quantized via bitsandbytes (requires a CUDA GPU + "
        "`pip install bitsandbytes accelerate`). Omit for normal bf16/fp16/fp32 loading.",
    )
    parser.add_argument("--quiet", action="store_true", help="disable progress/stage logging")
    parser.add_argument(
        "--once",
        action="store_true",
        help="legacy mode: load everything, run ONE hardcoded sample query, print it, and exit "
        "(no server). Useful as a quick smoke test.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()

    if args.once:
        # Legacy one-shot smoke test: loads everything, runs ONE sample query, exits.
        service = create_service(
            index_dir=args.index_dir,
            records_json=args.records_json,
            embedding_model=args.embedding_model,
            llm_model=args.llm_model,
            device=args.device,
            top_k=args.top_k,
            use_kg=args.use_kg,
            show_progress=not args.quiet,
            quantize=args.quantize,
        )
        sample = service.retrieve_answer(
            "Which specific organization is responsible for developing and maintaining the International System of Units (SI) that is mandated as the standard system for international civil aviation?",
            task="casual_answer",
            top_k=5,
        )
        print(json.dumps(sample, ensure_ascii=False, indent=2))
    else:
        # Default: load the model(s) ONCE, then keep the process alive,
        # listening on a real port for requests from the frontend.
        run_server(
            host=args.host,
            port=args.port,
            index_dir=args.index_dir,
            records_json=args.records_json,
            embedding_model=args.embedding_model,
            llm_model=args.llm_model,
            device=args.device,
            top_k=args.top_k,
            use_kg=args.use_kg,
            show_progress=not args.quiet,
            quantize=args.quantize,
        )