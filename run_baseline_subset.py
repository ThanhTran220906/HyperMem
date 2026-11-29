#!/usr/bin/env python3
"""
HyperMem Baseline Runner on a LoCoMo Subset (Instrumented, Unmodified Core Logic)

Runs the exact HyperMem 6-stage pipeline on selected LoCoMo conversations (default:
the 2 longest conversations, Conv 6 & Conv 7) with full instrumentation:
  - Stage 1 (Write): Episode boundary detection (should_end + smart_mask) + tokens + time
  - Stage 2 (Write): Topic aggregation + Fact extraction + Hypergraph building + tokens + time
  - Stage 3 (Index): BM25Okapi + Dense embedding propagation h'_v = h_v + 0.5*sum(h_e) + time
  - Stage 4 (Read):  Top-down retrieval (kT=15, kE=25, kF=30, RRF k=60) + FULL per-layer logs + latency
  - Stage 5 (Read):  CoT Response generation + per-query/per-category tokens + latency
  - Stage 6 (Eval):  LLM-as-a-Judge (3 rounds, majority vote + mean/std) + judge tokens + summary tables

Supports local SentenceTransformer (Qwen/Qwen3-Embedding-0.6B) or remote HTTP vLLM embeddings.

Usage:
  python run_baseline_subset.py --check-only
  python run_baseline_subset.py --convs 6 7
  python run_baseline_subset.py --convs 6 7 --stages 1 2 3 4 5 6
"""

import argparse
import asyncio
import json
import os
import pickle
import sys
import time
import traceback
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import nltk
import numpy as np
import torch
from dotenv import load_dotenv
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from openai import AsyncOpenAI
from rich.console import Console
from rich.table import Table

# Ensure project root is on sys.path and load .env BEFORE importing ExperimentConfig
PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env", override=False)
sys.path.insert(0, str(PROJECT_ROOT))

# Enforce paper retrieval hyperparameters unless overridden in .env
os.environ.setdefault("HYPERMEM_EXPERIMENT_NAME", "HyperMem-baseline-subset")
os.environ.setdefault("HYPERMEM_USE_RERANKER", "false")
os.environ.setdefault("HYPERMEM_INITIAL_CANDIDATES", "100")
os.environ.setdefault("HYPERMEM_TOPIC_TOP_K", "15")
os.environ.setdefault("HYPERMEM_EPISODE_TOP_K", "25")
os.environ.setdefault("HYPERMEM_FACT_TOP_K", "30")

from hypermem.config import ExperimentConfig
from hypermem.extractors.conv_episode_extractor import ConvEpisodeExtractor
from hypermem.extractors.hypergraph_extractor import HypergraphExtractor
from hypermem.llm.embedding_provider import EmbeddingProvider
from hypermem.llm.llm_provider import LLMProvider
from hypermem.main.stage1_memory_extraction import (
    convert_conversation_to_raw_data_list,
    episode_extraction_from_conversation,
    load_locomo_raw_data,
)
from hypermem.main.stage2_hypergraph_extraction import (
    extract_facts_for_topics,
    extract_topics_for_episodes,
    load_episodes_from_json,
    load_fact_results,
    load_topic_results,
    save_fact_results,
    save_topic_results,
)
from hypermem.main.stage3_hypergraph_index import (
    build_bm25_index_for_single_conv,
    build_embedding_index_for_single_conv,
    ensure_nltk_data,
)
from hypermem.main.stage4_hypergraph_retrieval import (
    RRF_K,
    detect_question_type,
    format_hierarchical_results,
    get_connected_episodes,
    get_connected_facts,
    reciprocal_rank_fusion,
    search_with_bm25,
    search_with_emb,
)
from hypermem.main.stage5_response import locomo_response
from hypermem.structure import Hypergraph
from hypermem.utils.datetime_utils import from_iso_format, get_now_with_timezone

console = Console()

CATEGORY_NAMES = {
    1: "Multi-Hop",
    2: "Temporal",
    3: "Open Domain",
    4: "Single-Hop",
}


# ==================== Local / HTTP Embedding Provider ====================


class LocalSentenceTransformerEmbeddingProvider(EmbeddingProvider):
    """Drop-in EmbeddingProvider backed by local SentenceTransformer (e.g., Qwen/Qwen3-Embedding-0.6B)."""

    def __init__(self, model_name: str = "Qwen/Qwen3-Embedding-0.6B", batch_size: int = 8, max_seq_length: int = 2048):
        super().__init__(base_url="local://sentence-transformers", model_name=model_name)
        from sentence_transformers import SentenceTransformer

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.batch_size = 32 if self.device == "cuda" else batch_size
        model_kwargs = {"dtype": torch.float32} if self.device == "cpu" else {}
        console.print(f"[cyan][Embed][/cyan] Loading local model '{model_name}' on device='{self.device}' (max_seq_length={max_seq_length}, batch_size={self.batch_size})...")
        t0 = time.perf_counter()
        self.model = SentenceTransformer(model_name, device=self.device, model_kwargs=model_kwargs)
        self.model.max_seq_length = max_seq_length
        console.print(f"[green][Embed][/green] Loaded in {time.perf_counter() - t0:.2f}s")

    def embed(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        vecs = self.model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=False,
            normalize_embeddings=False,
            convert_to_numpy=True,
        )
        return vecs.tolist()


def create_embedding_provider(config: ExperimentConfig) -> EmbeddingProvider:
    mode = os.environ.get("HYPERMEM_EMBEDDING_MODE", "local").strip().lower()
    if mode == "local":
        model_name = os.environ.get("HYPERMEM_LOCAL_EMBEDDING_MODEL", "Qwen/Qwen3-Embedding-0.6B")
        return LocalSentenceTransformerEmbeddingProvider(model_name=model_name)
    return EmbeddingProvider(
        base_url=config.embedding_config["base_url"],
        model_name=config.embedding_config["model_name"],
        max_retries=config.embedding_max_retries,
    )


def get_llm_settings(config: ExperimentConfig) -> Tuple[dict, dict]:
    """Resolve main LLM and Judge LLM configs, respecting .env overrides."""
    main_cfg = config.llm_config[config.llm_service].copy()
    if os.environ.get("HYPERMEM_LLM_MODEL"):
        main_cfg["model"] = os.environ["HYPERMEM_LLM_MODEL"]
    if os.environ.get("HYPERMEM_LLM_BASE_URL"):
        main_cfg["base_url"] = os.environ["HYPERMEM_LLM_BASE_URL"]
    main_cfg["api_key"] = os.environ.get("OPENROUTER_API_KEY", main_cfg.get("api_key", ""))

    judge_cfg = config.judge_llm_config.copy()
    if os.environ.get("HYPERMEM_JUDGE_MODEL"):
        judge_cfg["model"] = os.environ["HYPERMEM_JUDGE_MODEL"]
    if os.environ.get("HYPERMEM_JUDGE_BASE_URL"):
        judge_cfg["base_url"] = os.environ["HYPERMEM_JUDGE_BASE_URL"]
    judge_cfg["api_key"] = os.environ.get("OPENROUTER_API_KEY", judge_cfg.get("api_key", ""))
    return main_cfg, judge_cfg


class DirectAsyncOpenAIProvider:
    """OpenAI-SDK-backed provider compatible with HyperMem's LLMProvider interface.
    Works cleanly with direct OpenAI API, OpenRouter, and local vLLM without extra fields."""

    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: str,
        temperature: float = 0.0,
        max_tokens: int = 16384,
        max_retries: int = 5,
    ):
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self.client = AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=180.0)
        self.reset_accumulated_stats()

    def reset_accumulated_stats(self) -> None:
        self.accumulated_stats = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "call_count": 0,
            "total_duration": 0.0,
        }

    def get_accumulated_stats(self) -> dict:
        return self.accumulated_stats.copy()

    async def generate(
        self,
        prompt: str,
        temperature: float | None = None,
        extra_body: dict | None = None,
        response_format: dict | None = None,
    ) -> str:
        t0 = time.perf_counter()
        kwargs: Dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature if temperature is not None else self.temperature,
            "max_tokens": self.max_tokens,
        }
        if response_format is not None:
            kwargs["response_format"] = response_format
        if extra_body is not None:
            kwargs["extra_body"] = extra_body

        last_err = None
        for attempt in range(self.max_retries):
            try:
                resp = await self.client.chat.completions.create(**kwargs)
                dur = time.perf_counter() - t0
                usage = getattr(resp, "usage", None)
                if usage:
                    pt = usage.prompt_tokens or 0
                    ct = usage.completion_tokens or 0
                    tt = usage.total_tokens or (pt + ct)
                    self.accumulated_stats["prompt_tokens"] += pt
                    self.accumulated_stats["completion_tokens"] += ct
                    self.accumulated_stats["total_tokens"] += tt
                self.accumulated_stats["call_count"] += 1
                self.accumulated_stats["total_duration"] += dur
                return resp.choices[0].message.content or ""
            except Exception as e:
                last_err = e
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(min(2 ** attempt, 16))
        raise RuntimeError(f"LLM generate failed after {self.max_retries} attempts: {last_err}")


def make_llm_provider(main_cfg: dict):
    return DirectAsyncOpenAIProvider(
        model=main_cfg["model"],
        api_key=main_cfg["api_key"],
        base_url=main_cfg["base_url"],
        temperature=main_cfg.get("temperature", 0.0),
        max_tokens=main_cfg.get("max_tokens", 16384),
    )


# ==================== Connectivity Check ====================


async def run_check_only(config: ExperimentConfig) -> bool:
    main_cfg, judge_cfg = get_llm_settings(config)
    console.print("\n[bold cyan]=== HyperMem Baseline Pre-Flight Check ===[/bold cyan]")
    console.print(f"  Experiment : {config.experiment_name}")
    console.print(f"  Main LLM   : {main_cfg['model']} @ {main_cfg['base_url']}")
    console.print(f"  Judge LLM  : {judge_cfg['model']} @ {judge_cfg['base_url']}")
    console.print(f"  Embedding  : mode={os.environ.get('HYPERMEM_EMBEDDING_MODE', 'local')}, model={os.environ.get('HYPERMEM_LOCAL_EMBEDDING_MODEL', config.embedding_config['model_name'])}")
    console.print(f"  Top-K      : kT={config.retrieval_config['topic_top_k']}, kE={config.retrieval_config['episode_top_k']}, kF={config.retrieval_config['fact_top_k']}")

    if not main_cfg.get("api_key"):
        console.print("[red][FAIL] OPENROUTER_API_KEY is empty in HyperMem/.env[/red]")
        return False

    # 1. Main LLM test
    llm = make_llm_provider(main_cfg)
    t0 = time.perf_counter()
    reply = await llm.generate("Reply with exactly: OK", temperature=0)
    stats = llm.get_accumulated_stats()
    console.print(f"[green][OK][/green] Main LLM responded ({time.perf_counter()-t0:.2f}s): {reply.strip()[:40]} | tokens={stats}")

    # 2. Judge LLM test
    judge_client = AsyncOpenAI(api_key=judge_cfg["api_key"], base_url=judge_cfg["base_url"])
    t0 = time.perf_counter()
    j_resp = await judge_client.chat.completions.create(
        model=judge_cfg["model"],
        messages=[{"role": "user", "content": 'Return JSON: {"label": "CORRECT"}'}],
        temperature=0,
        max_tokens=32,
    )
    j_txt = (j_resp.choices[0].message.content or "").strip()
    console.print(f"[green][OK][/green] Judge LLM responded ({time.perf_counter()-t0:.2f}s): {j_txt[:60]}")

    # 3. Embedding test
    emb = create_embedding_provider(config)
    t0 = time.perf_counter()
    vecs = emb.embed(["HyperMem baseline connectivity test"])
    console.print(f"[green][OK][/green] Embedding dim={len(vecs[0])} ({time.perf_counter()-t0:.2f}s)")
    return True


# ==================== Instrumented Stage 4 Retrieval ====================


def instrumented_hierarchical_retrieval(
    query: str,
    hypergraph: Dict[str, Any],
    bm25,
    docs: List[Dict],
    emb_index: List[Dict],
    embedding_provider: EmbeddingProvider,
    config: ExperimentConfig,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Exact HyperMem top-down retrieval (BM25 + Dense + RRF k=60, output_type='011')
    with COMPLETE, UNTRUNCATED per-layer logging of every selected Topic, Episode, and Fact.
    """
    t_start = time.perf_counter()

    topic_top_k = config.retrieval_config["topic_top_k"]
    episode_top_k = config.retrieval_config["episode_top_k"]
    fact_top_k = config.retrieval_config["fact_top_k"]
    question_type = detect_question_type(query)

    results: Dict[str, Any] = {"topics": [], "episodes": [], "facts": []}

    # ---------- Layer 1: Topic Retrieval (top-kT) ----------
    t_l1 = time.perf_counter()
    bm25_topics = search_with_bm25(query=query, bm25=bm25, docs=docs, doc_type="topic", top_n=topic_top_k)
    emb_topics = search_with_emb(query=query, emb_index=emb_index, embedding_provider=embedding_provider, doc_type="topic", top_n=topic_top_k)
    topic_results = reciprocal_rank_fusion([bm25_topics, emb_topics], top_n=topic_top_k, k=RRF_K)[:topic_top_k]
    l1_ms = (time.perf_counter() - t_l1) * 1000.0

    bm25_topic_map = {d.get("id"): float(s) for d, s in bm25_topics}
    emb_topic_map = {d.get("id"): float(s) for d, s in emb_topics}
    results["topics"] = topic_results
    relevant_topic_ids = {d["id"] for d, _ in topic_results}

    layer1_log = {
        "k_config": topic_top_k,
        "total_topics_in_hg": len(hypergraph.get("topics", {})),
        "selected_count": len(topic_results),
        "duration_ms": round(l1_ms, 2),
        "selected_topics": [
            {
                "rank": rank + 1,
                "topic_id": d.get("id", ""),
                "title": d.get("title", ""),
                "summary": d.get("summary", ""),
                "episode_count": len(d.get("episode_ids", [])),
                "rrf_score": round(float(score), 6),
                "bm25_score": round(bm25_topic_map.get(d.get("id"), 0.0), 4),
                "dense_score": round(emb_topic_map.get(d.get("id"), 0.0), 4),
            }
            for rank, (d, score) in enumerate(topic_results)
        ],
    }

    # ---------- Layer 2: Episode Retrieval (top-kE within connected_episodes) ----------
    t_l2 = time.perf_counter()
    connected_episodes = get_connected_episodes(relevant_topic_ids, hypergraph) if relevant_topic_ids else {}

    bm25_episodes: List[Tuple[Dict, float]] = []
    emb_episodes: List[Tuple[Dict, float]] = []
    episode_results: List[Tuple[Dict, float]] = []

    if connected_episodes:
        # Exact HyperMem Stage 4 BM25 post-filter behavior
        bm25_ep_raw = search_with_bm25(query=query, bm25=bm25, docs=docs, doc_type="episode", top_n=episode_top_k * 2)
        for doc, score in bm25_ep_raw:
            doc_data = doc.get("data", doc) if isinstance(doc, dict) and "data" in doc else doc
            if doc_data.get("id") in connected_episodes:
                bm25_episodes.append((doc_data, score))
        bm25_episodes = sorted(bm25_episodes, key=lambda x: x[1], reverse=True)[:episode_top_k]

        # Exact HyperMem Stage 4 Dense filtered cosine similarity
        filtered_ep_emb = [
            item for item in emb_index
            if item.get("type") == "episode" and item.get("id") in connected_episodes
        ]
        if filtered_ep_emb:
            q_vec = np.array(embedding_provider.embed([query])[0])
            ep_mat = np.array([item["embedding"] for item in filtered_ep_emb])
            q_vec = q_vec / (np.linalg.norm(q_vec) + 1e-8)
            ep_mat = ep_mat / (np.linalg.norm(ep_mat, axis=1, keepdims=True) + 1e-8)
            scores = embedding_provider.cosine_similarity(q_vec, ep_mat)
            emb_episodes = sorted(
                [(filtered_ep_emb[i]["data"], float(scores[i])) for i in range(len(filtered_ep_emb))],
                key=lambda x: x[1],
                reverse=True,
            )[:episode_top_k]

        episode_results = reciprocal_rank_fusion([bm25_episodes, emb_episodes], top_n=episode_top_k, k=RRF_K)[:episode_top_k]

    l2_ms = (time.perf_counter() - t_l2) * 1000.0
    bm25_ep_map = {d.get("id"): float(s) for d, s in bm25_episodes}
    emb_ep_map = {d.get("id"): float(s) for d, s in emb_episodes}
    results["episodes"] = episode_results
    relevant_episode_ids = {d["id"] for d, _ in episode_results}

    layer2_log = {
        "k_config": episode_top_k,
        "total_episodes_in_hg": len(hypergraph.get("episodes", {})),
        "connected_candidates_count": len(connected_episodes),
        "bm25_candidates_count": len(bm25_episodes),
        "dense_candidates_count": len(emb_episodes),
        "selected_count": len(episode_results),
        "duration_ms": round(l2_ms, 2),
        "selected_episodes": [
            {
                "rank": rank + 1,
                "episode_id": d.get("id", ""),
                "subject": d.get("subject", ""),
                "summary": d.get("summary", ""),
                "timestamp": str(d.get("timestamp", "")),
                "hyperedge_weight": round(float(connected_episodes.get(d.get("id"), 0.0)), 4),
                "rrf_score": round(float(score), 6),
                "bm25_score": round(bm25_ep_map.get(d.get("id"), 0.0), 4),
                "dense_score": round(emb_ep_map.get(d.get("id"), 0.0), 4),
            }
            for rank, (d, score) in enumerate(episode_results)
        ],
    }

    # ---------- Layer 3: Fact Retrieval (top-kF within connected_facts) ----------
    t_l3 = time.perf_counter()
    connected_facts = get_connected_facts(relevant_episode_ids, hypergraph) if relevant_episode_ids else {}

    bm25_facts: List[Tuple[Dict, float]] = []
    emb_facts: List[Tuple[Dict, float]] = []
    fact_results: List[Tuple[Dict, float]] = []

    if connected_facts:
        bm25_f_raw = search_with_bm25(query=query, bm25=bm25, docs=docs, doc_type="fact", top_n=fact_top_k * 2)
        for doc, score in bm25_f_raw:
            doc_data = doc.get("data", doc) if isinstance(doc, dict) and "data" in doc else doc
            if doc_data.get("id") in connected_facts:
                bm25_facts.append((doc_data, score))
        bm25_facts = sorted(bm25_facts, key=lambda x: x[1], reverse=True)[:fact_top_k]

        filtered_f_emb = [
            item for item in emb_index
            if item.get("type") == "fact" and item.get("id") in connected_facts
        ]
        if filtered_f_emb:
            q_vec = np.array(embedding_provider.embed([query])[0])
            f_mat = np.array([item["embedding"] for item in filtered_f_emb])
            q_vec = q_vec / (np.linalg.norm(q_vec) + 1e-8)
            f_mat = f_mat / (np.linalg.norm(f_mat, axis=1, keepdims=True) + 1e-8)
            scores = embedding_provider.cosine_similarity(q_vec, f_mat)
            emb_facts = sorted(
                [(filtered_f_emb[i]["data"], float(scores[i])) for i in range(len(filtered_f_emb))],
                key=lambda x: x[1],
                reverse=True,
            )[:fact_top_k]

        fact_results = reciprocal_rank_fusion([bm25_facts, emb_facts], top_n=fact_top_k, k=RRF_K)[:fact_top_k]

    l3_ms = (time.perf_counter() - t_l3) * 1000.0
    bm25_f_map = {d.get("id"): float(s) for d, s in bm25_facts}
    emb_f_map = {d.get("id"): float(s) for d, s in emb_facts}
    results["facts"] = fact_results

    layer3_log = {
        "k_config": fact_top_k,
        "total_facts_in_hg": len(hypergraph.get("facts", {})),
        "connected_candidates_count": len(connected_facts),
        "bm25_candidates_count": len(bm25_facts),
        "dense_candidates_count": len(emb_facts),
        "selected_count": len(fact_results),
        "duration_ms": round(l3_ms, 2),
        "selected_facts": [
            {
                "rank": rank + 1,
                "fact_id": d.get("id", ""),
                "content": d.get("content", ""),
                "temporal": d.get("temporal"),
                "spatial": d.get("spatial"),
                "topic_id": d.get("topic_id", ""),
                "episode_ids": d.get("episode_ids", []),
                "hyperedge_weight": round(float(connected_facts.get(d.get("id"), (0.0, ""))[0]), 4),
                "hyperedge_role": connected_facts.get(d.get("id"), (0.0, ""))[1],
                "rrf_score": round(float(score), 6),
                "bm25_score": round(bm25_f_map.get(d.get("id"), 0.0), 4),
                "dense_score": round(emb_f_map.get(d.get("id"), 0.0), 4),
            }
            for rank, (d, score) in enumerate(fact_results)
        ],
    }

    total_ms = (time.perf_counter() - t_start) * 1000.0
    detailed_log = {
        "question_type_detected": question_type,
        "total_retrieval_duration_ms": round(total_ms, 2),
        "layer1_topic": layer1_log,
        "layer2_episode": layer2_log,
        "layer3_fact": layer3_log,
    }
    return results, detailed_log


# ==================== Judge with Token Tracking ====================


async def judge_answer_with_tokens(
    llm_client: AsyncOpenAI,
    judge_model: str,
    question: str,
    gold_answer: str,
    response: str,
    max_retries: int = 5,
) -> Tuple[bool, Dict[str, int]]:
    import re

    system_prompt = (
        "You are an expert grader that determines if answers to questions match a gold standard answer"
    )
    accuracy_prompt = f"""
    Your task is to label an answer to a question as 'CORRECT' or 'WRONG'. You will be given the following data:
        (1) a question (posed by one user to another user),
        (2) a 'gold' (ground truth) answer,
        (3) a generated answer
    which you will score as CORRECT/WRONG.

    The point of the question is to ask about something one user should know about the other user based on their prior conversations.
    The gold answer will usually be a concise and short answer that includes the referenced topic, for example:
    Question: Do you remember what I got the last time I went to Hawaii?
    Gold answer: A shell necklace
    The generated answer might be much longer, but you should be generous with your grading - as long as it touches on the same topic as the gold answer, it should be counted as CORRECT.

    For time related questions, the gold answer will be a specific date, month, year, etc. The generated answer might be much longer or use relative time references (like "last Tuesday" or "next month"), but you should be generous with your grading - as long as it refers to the same date or time period as the gold answer, it should be counted as CORRECT. Even if the format differs (e.g., "May 7th" vs "7 May"), consider it CORRECT if it's the same date.

    Now it's time for the real question:
    Question: {question}
    Gold answer: {gold_answer}
    Generated answer: {response}

    First, provide a short (one sentence) explanation of your reasoning, then finish with CORRECT or WRONG.
    Do NOT include both CORRECT and WRONG in your response, or it will break the evaluation script.
    Just return the label CORRECT or WRONG in a json format with the key as "label".
    """

    last_err = None
    for attempt in range(max_retries):
        try:
            api_resp = await llm_client.chat.completions.create(
                model=judge_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": accuracy_prompt},
                ],
                temperature=0,
            )
            content = api_resp.choices[0].message.content or ""
            usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
            if hasattr(api_resp, "usage") and api_resp.usage:
                usage = {
                    "prompt_tokens": api_resp.usage.prompt_tokens or 0,
                    "completion_tokens": api_resp.usage.completion_tokens or 0,
                    "total_tokens": api_resp.usage.total_tokens or 0,
                }
            try:
                label = json.loads(content)["label"]
            except json.JSONDecodeError:
                m = re.search(r'\{[^{}]*"label"\s*:\s*"[^"]+"\s*[^{}]*\}', content)
                if m:
                    label = json.loads(m.group())["label"]
                elif "CORRECT" in content.upper() and "WRONG" not in content.upper():
                    label = "CORRECT"
                elif "WRONG" in content.upper() and "CORRECT" not in content.upper():
                    label = "WRONG"
                else:
                    raise ValueError(f"Cannot parse judge label: {content[:150]}")
            return label.strip().lower() == "correct", usage
        except Exception as e:
            last_err = e
            if attempt < max_retries - 1:
                await asyncio.sleep((2 ** attempt) * 0.5)
    raise last_err


# ==================== Main Subset Pipeline ====================


def load_json_if_exists(path: Path, default):
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return default


def save_json(path: Path, data: Any):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


async def run_stage1(
    conv_ids: List[int],
    config: ExperimentConfig,
    main_cfg: dict,
    metrics: dict,
    force: bool = False,
):
    console.print("\n[bold cyan]========== Stage 1: Memory Extraction (Episode Boundary) ==========[/bold cyan]")
    raw_data_dict = load_locomo_raw_data(config.dataset_path)
    episodes_dir = config.episodes_dir()
    episodes_dir.mkdir(parents=True, exist_ok=True)
    metrics.setdefault("stage1_episode_extraction", {})

    async def process_conv(cid: int):
        cid_str = str(cid)
        out_file = episodes_dir / f"episode_list_conv_{cid_str}.json"
        if out_file.exists() and not force:
            eps = load_episodes_from_json(str(out_file))
            console.print(f"  [cyan][CACHE][/cyan] Conv {cid}: loaded {len(eps)} existing episodes")
            return

        msgs = raw_data_dict[cid_str]
        console.print(f"  [yellow][RUN][/yellow] Conv {cid}: {len(msgs)} messages...")
        t0 = time.perf_counter()
        llm = make_llm_provider(main_cfg)
        raw_list = convert_conversation_to_raw_data_list(msgs)
        extractor = ConvEpisodeExtractor(llm_provider=llm)
        ep_list = await episode_extraction_from_conversation(
            raw_data_list=raw_list,
            llm_provider=llm,
            episode_extractor=extractor,
            smart_mask=True,
            conv_id=cid_str,
        )
        for ep in ep_list:
            if hasattr(ep, "timestamp"):
                ts = ep.timestamp
                if isinstance(ts, (int, float)):
                    ep.timestamp = datetime.fromtimestamp(ts)
                elif isinstance(ts, str):
                    ep.timestamp = from_iso_format(ts)
                elif not isinstance(ts, datetime):
                    ep.timestamp = get_now_with_timezone()

        save_json(out_file, [ep.to_dict() for ep in ep_list])
        elapsed = time.perf_counter() - t0
        stats = llm.get_accumulated_stats() or {}
        metrics["stage1_episode_extraction"][cid_str] = {
            "num_messages": len(msgs),
            "num_episodes": len(ep_list),
            "wall_time_s": round(elapsed, 2),
            "tokens": stats,
        }
        console.print(
            f"  [green][DONE][/green] Conv {cid}: {len(msgs)} msgs -> {len(ep_list)} episodes "
            f"in {elapsed:.1f}s | tokens={stats.get('total_tokens', 0):,} (calls={stats.get('call_count', 0)})"
        )

    await asyncio.gather(*(process_conv(c) for c in conv_ids))


async def run_stage2(
    conv_ids: List[int],
    config: ExperimentConfig,
    main_cfg: dict,
    metrics: dict,
    force: bool = False,
):
    console.print("\n[bold cyan]========== Stage 2: Hypergraph Extraction (Topic -> Fact -> HG) ==========[/bold cyan]")
    episodes_dir = config.episodes_dir()
    topics_dir = config.topics_dir()
    facts_dir = config.facts_dir()
    hg_dir = config.hypergraph_dir()
    for d in (topics_dir, facts_dir, hg_dir):
        d.mkdir(parents=True, exist_ok=True)
    metrics.setdefault("stage2_hypergraph_extraction", {})

    async def process_conv(cid: int):
        cid_str = str(cid)
        hg_file = hg_dir / f"hypergraph_conv_{cid_str}.json"
        if hg_file.exists() and not force:
            hg = Hypergraph.from_dict(load_json_if_exists(hg_file, {}))
            console.print(f"  [cyan][CACHE][/cyan] Conv {cid}: loaded hypergraph {hg.get_stats()}")
            return

        ep_file = episodes_dir / f"episode_list_conv_{cid_str}.json"
        episodes = load_episodes_from_json(str(ep_file))
        console.print(f"  [yellow][RUN][/yellow] Conv {cid}: {len(episodes)} episodes -> Topics & Facts...")

        # Dedicated LLM provider per conversation so accumulated token stats never collide
        llm = make_llm_provider(main_cfg)
        t_conv_start = time.perf_counter()

        # 2a. Topics
        cached_topics = None if force else load_topic_results(cid_str, topics_dir)
        topic_tokens = {}
        t_topic = 0.0
        if cached_topics is not None:
            topic_result, ep_he_results = cached_topics
            console.print(f"    [cyan][CACHE][/cyan] Conv {cid}: loaded {len(topic_result.topics) if topic_result else 0} topics")
        else:
            llm.reset_accumulated_stats()
            t0 = time.perf_counter()
            topic_result, ep_he_results = await extract_topics_for_episodes(
                episodes=episodes,
                llm_provider=llm,
            )
            t_topic = time.perf_counter() - t0
            topic_tokens = llm.get_accumulated_stats() or {}
            save_topic_results(cid_str, topic_result, ep_he_results, topics_dir)
            console.print(
                f"    [green][Topics][/green] Conv {cid}: {len(topic_result.topics) if topic_result else 0} topics "
                f"in {t_topic:.1f}s | tokens={topic_tokens.get('total_tokens', 0):,}"
            )

        # 2b. Facts
        cached_facts = None if force else load_fact_results(cid_str, facts_dir)
        fact_tokens = {}
        t_fact = 0.0
        if cached_facts is not None:
            fact_results, fact_he_results = cached_facts
            console.print(f"    [cyan][CACHE][/cyan] Conv {cid}: loaded {sum(len(r.facts) for r in fact_results)} facts")
        else:
            topics = topic_result.topics if topic_result else []
            llm.reset_accumulated_stats()
            t0 = time.perf_counter()
            fact_results, fact_he_results = await extract_facts_for_topics(
                topics=topics,
                episodes=episodes,
                llm_provider=llm,
            )
            t_fact = time.perf_counter() - t0
            fact_tokens = llm.get_accumulated_stats() or {}
            save_fact_results(cid_str, fact_results, fact_he_results, facts_dir)
            console.print(
                f"    [green][Facts][/green] Conv {cid}: {sum(len(r.facts) for r in fact_results)} facts "
                f"in {t_fact:.1f}s | tokens={fact_tokens.get('total_tokens', 0):,}"
            )

        # 2c. Hypergraph assembly
        hg = HypergraphExtractor().build_hypergraph(
            episodes=episodes,
            fact_results=fact_results,
            fact_hyperedge_results=fact_he_results,
            topic_extract_result=topic_result,
            episode_hyperedge_results=ep_he_results,
        )
        link_errors = hg.validate_bidirectional_links()
        save_json(hg_file, hg.to_dict())
        total_elapsed = time.perf_counter() - t_conv_start

        metrics["stage2_hypergraph_extraction"][cid_str] = {
            "stats": hg.get_stats(),
            "bidirectional_link_errors": len(link_errors),
            "topic_wall_time_s": round(t_topic, 2),
            "fact_wall_time_s": round(t_fact, 2),
            "total_wall_time_s": round(total_elapsed, 2),
            "topic_tokens": topic_tokens,
            "fact_tokens": fact_tokens,
        }
        console.print(f"  [green][DONE][/green] Conv {cid}: hypergraph={hg.get_stats()} (link_errors={len(link_errors)})")

    await asyncio.gather(*(process_conv(c) for c in conv_ids))


def run_stage3(
    conv_ids: List[int],
    config: ExperimentConfig,
    embedding_provider: EmbeddingProvider,
    metrics: dict,
    force: bool = False,
):
    console.print("\n[bold cyan]========== Stage 3: Index Building (BM25 + Embedding Propagation) ==========[/bold cyan]")
    ensure_nltk_data()
    stemmer = PorterStemmer()
    stop_words = set(stopwords.words("english"))

    hg_dir = config.hypergraph_dir()
    bm25_dir = config.bm25_index_dir()
    vec_dir = config.vectors_dir()
    bm25_dir.mkdir(parents=True, exist_ok=True)
    vec_dir.mkdir(parents=True, exist_ok=True)
    metrics.setdefault("stage3_index_building", {})

    for cid in conv_ids:
        t0 = time.perf_counter()
        ok_b, st_b = build_bm25_index_for_single_conv(
            conv_id=cid,
            data_dir=hg_dir,
            bm25_save_dir=bm25_dir,
            stemmer=stemmer,
            stop_words=stop_words,
            skip_existing=not force,
        )
        t_bm25 = time.perf_counter() - t0

        t1 = time.perf_counter()
        ok_e, st_e = build_embedding_index_for_single_conv(
            conv_id=cid,
            data_dir=hg_dir,
            emb_save_dir=vec_dir,
            embedding_provider=embedding_provider,
            alpha=config.node_emb_update_weight,
            aggregate_type=config.hyperedge_emb_aggregate_type,
            batch_size=64,
            skip_existing=not force,
        )
        t_emb = time.perf_counter() - t1

        if not (ok_b and ok_e):
            raise RuntimeError(f"Stage 3 failed for Conv {cid}: bm25={st_b}, emb={st_e}")

        with open(vec_dir / f"hypergraph_embedding_index_enhanced_conv_{cid}.pkl", "rb") as f:
            meta = pickle.load(f).get("metadata", {})

        metrics["stage3_index_building"][str(cid)] = {
            "bm25_status": st_b,
            "bm25_wall_time_s": round(t_bm25, 2),
            "emb_status": st_e,
            "emb_wall_time_s": round(t_emb, 2),
            "propagation_metadata": meta,
        }
        console.print(
            f"  [green][DONE][/green] Conv {cid}: BM25={st_b} ({t_bm25:.2f}s), "
            f"Emb+Prop={st_e} ({t_emb:.2f}s) | meta={meta}"
        )


def run_stage4(
    conv_ids: List[int],
    categories: List[int],
    config: ExperimentConfig,
    embedding_provider: EmbeddingProvider,
    metrics: dict,
    force: bool = False,
):
    console.print("\n[bold cyan]========== Stage 4: Hierarchical Retrieval (kT=15, kE=25, kF=30) ==========[/bold cyan]")
    save_dir = config.experiment_dir()
    search_path = save_dir / "search_results.json"
    detailed_log_path = save_dir / "detailed_retrieval_logs.json"

    if search_path.exists() and detailed_log_path.exists() and not force:
        console.print(f"  [cyan][CACHE][/cyan] Using existing retrieval outputs at {save_dir}")
        return

    with open(config.dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    all_search_results: Dict[str, List[Dict[str, Any]]] = {}
    all_detailed_logs: Dict[str, List[Dict[str, Any]]] = {}
    metrics.setdefault("stage4_retrieval", {})

    for cid in conv_ids:
        conv_data = dataset[cid]
        group_id = f"locomo_exp_user_{cid}"
        speaker_a = conv_data["conversation"].get("speaker_a", "Speaker A")
        speaker_b = conv_data["conversation"].get("speaker_b", "Speaker B")

        with open(config.hypergraph_dir() / f"hypergraph_conv_{cid}.json", "r", encoding="utf-8") as f:
            hypergraph = json.load(f)
        with open(config.bm25_index_dir() / f"hypergraph_bm25_index_conv_{cid}.pkl", "rb") as f:
            bm25_pkg = pickle.load(f)
        with open(config.vectors_dir() / f"hypergraph_embedding_index_conv_{cid}.pkl", "rb") as f:
            emb_index = pickle.load(f)

        qa_list = [
            (qa_idx, qa)
            for qa_idx, qa in enumerate(conv_data.get("qa", []))
            if qa.get("question") and qa.get("category") in categories
        ]

        console.print(f"  [yellow][RUN][/yellow] Conv {cid} ({speaker_a} & {speaker_b}): {len(qa_list)} queries...")
        t_conv = time.perf_counter()
        conv_search = []
        conv_logs = []
        latencies_ms = []

        for step, (qa_idx, qa) in enumerate(qa_list, 1):
            q = qa["question"]
            cat = qa["category"]
            ret, dlog = instrumented_hierarchical_retrieval(
                query=q,
                hypergraph=hypergraph,
                bm25=bm25_pkg["bm25"],
                docs=bm25_pkg["docs"],
                emb_index=emb_index,
                embedding_provider=embedding_provider,
                config=config,
            )
            context_str = format_hierarchical_results(
                results=ret,
                speaker_a=speaker_a,
                speaker_b=speaker_b,
                input_type=config.hypergraph_retrieval_output_type,
            )
            dur_ms = dlog["total_retrieval_duration_ms"]
            latencies_ms.append(dur_ms)

            conv_search.append({
                "qa_index": qa_idx,
                "query": q,
                "context": context_str,
                "duration_ms": dur_ms,
                "hierarchical_results": {
                    "topics_count": len(ret["topics"]),
                    "episodes_count": len(ret["episodes"]),
                    "facts_count": len(ret["facts"]),
                },
                "original_qa": qa,
            })

            conv_logs.append({
                "conv_id": cid,
                "qa_index": qa_idx,
                "category": cat,
                "category_name": CATEGORY_NAMES.get(cat, str(cat)),
                "question": q,
                "golden_answer": qa.get("answer"),
                "evidence": qa.get("evidence", []),
                "context_char_len": len(context_str),
                "context_word_count": len(context_str.split()),
                **dlog,
            })

            if step % 25 == 0 or step == len(qa_list):
                console.print(f"    Conv {cid}: {step}/{len(qa_list)} queries retrieved (avg {np.mean(latencies_ms):.1f} ms/q)")

        all_search_results[group_id] = conv_search
        all_detailed_logs[group_id] = conv_logs
        wall_s = time.perf_counter() - t_conv
        metrics["stage4_retrieval"][str(cid)] = {
            "num_queries": len(qa_list),
            "wall_time_s": round(wall_s, 2),
            "avg_retrieval_ms": round(float(np.mean(latencies_ms)), 2) if latencies_ms else 0.0,
            "p95_retrieval_ms": round(float(np.percentile(latencies_ms, 95)), 2) if latencies_ms else 0.0,
            "avg_selected_topics": round(float(np.mean([x["layer1_topic"]["selected_count"] for x in conv_logs])), 2),
            "avg_selected_episodes": round(float(np.mean([x["layer2_episode"]["selected_count"] for x in conv_logs])), 2),
            "avg_selected_facts": round(float(np.mean([x["layer3_fact"]["selected_count"] for x in conv_logs])), 2),
            "avg_context_words": round(float(np.mean([x["context_word_count"] for x in conv_logs])), 1),
        }
        console.print(f"  [green][DONE][/green] Conv {cid}: {len(qa_list)} queries in {wall_s:.1f}s (avg {np.mean(latencies_ms):.1f} ms/q)")

    save_json(search_path, all_search_results)
    save_json(detailed_log_path, all_detailed_logs)
    console.print(f"  [green][SAVED][/green] Full per-layer retrieval log -> {detailed_log_path}")


async def run_stage5(
    conv_ids: List[int],
    config: ExperimentConfig,
    main_cfg: dict,
    metrics: dict,
    force: bool = False,
):
    console.print("\n[bold cyan]========== Stage 5: CoT Response Generation (Read LLM) ==========[/bold cyan]")
    save_dir = config.experiment_dir()
    search_path = save_dir / "search_results.json"
    resp_path = save_dir / "responses.json"

    if resp_path.exists() and not force:
        console.print(f"  [cyan][CACHE][/cyan] Using existing responses at {resp_path}")
        return

    search_results = load_json_if_exists(search_path, {})
    oai_client = AsyncOpenAI(api_key=main_cfg["api_key"], base_url=main_cfg["base_url"])
    sem = asyncio.Semaphore(8)

    all_responses: Dict[str, List[Dict[str, Any]]] = {}
    metrics.setdefault("stage5_response_generation", {})

    for cid in conv_ids:
        group_id = f"locomo_exp_user_{cid}"
        items = search_results.get(group_id, [])
        console.print(f"  [yellow][RUN][/yellow] Conv {cid}: generating {len(items)} CoT answers with {main_cfg['model']}...")
        t_conv = time.perf_counter()

        async def handle_one(item: Dict[str, Any]):
            qa = item["original_qa"]
            async with sem:
                t0 = time.perf_counter()
                ans, tok = await locomo_response(
                    oai_client, main_cfg, item["context"], item["query"], config
                )
                dur_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "qa_index": item.get("qa_index"),
                "question": item["query"],
                "answer": ans,
                "category": qa.get("category"),
                "category_name": CATEGORY_NAMES.get(qa.get("category"), str(qa.get("category"))),
                "golden_answer": qa.get("answer"),
                "search_context": item["context"],
                "response_duration_ms": round(dur_ms, 2),
                "search_duration_ms": item.get("duration_ms", 0.0),
                "token_usage": tok,
            }

        responses = await asyncio.gather(*(handle_one(it) for it in items))
        all_responses[group_id] = responses
        wall_s = time.perf_counter() - t_conv

        per_cat_tokens: Dict[str, Dict[str, int]] = defaultdict(lambda: {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "count": 0})
        total_tok = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "call_count": len(responses)}
        for r in responses:
            tu = r["token_usage"]
            cn = r["category_name"]
            for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
                total_tok[k] += tu.get(k, 0)
                per_cat_tokens[cn][k] += tu.get(k, 0)
            per_cat_tokens[cn]["count"] += 1

        metrics["stage5_response_generation"][str(cid)] = {
            "num_responses": len(responses),
            "wall_time_s": round(wall_s, 2),
            "avg_response_ms": round(float(np.mean([r["response_duration_ms"] for r in responses])), 1) if responses else 0.0,
            "tokens": total_tok,
            "tokens_by_category": dict(per_cat_tokens),
        }
        console.print(
            f"  [green][DONE][/green] Conv {cid}: {len(responses)} answers in {wall_s:.1f}s | "
            f"tokens={total_tok['total_tokens']:,} (prompt={total_tok['prompt_tokens']:,}, comp={total_tok['completion_tokens']:,})"
        )

    save_json(resp_path, all_responses)


async def run_stage6(
    conv_ids: List[int],
    config: ExperimentConfig,
    judge_cfg: dict,
    metrics: dict,
    num_runs: int = 3,
    force: bool = False,
):
    console.print("\n[bold cyan]========== Stage 6: LLM-as-a-Judge Evaluation (3 Rounds) ==========[/bold cyan]")
    save_dir = config.experiment_dir()
    resp_path = save_dir / "responses.json"
    judged_path = save_dir / "judged.json"

    if judged_path.exists() and not force:
        console.print(f"  [cyan][CACHE][/cyan] Using existing judgments at {judged_path}")
        return

    all_responses = load_json_if_exists(resp_path, {})
    judge_client = AsyncOpenAI(api_key=judge_cfg["api_key"], base_url=judge_cfg["base_url"])
    judge_model = judge_cfg["model"]
    sem = asyncio.Semaphore(12)

    all_grades: Dict[str, List[Dict[str, Any]]] = {}
    metrics.setdefault("stage6_evaluation", {})

    for cid in conv_ids:
        group_id = f"locomo_exp_user_{cid}"
        resps = [r for r in all_responses.get(group_id, []) if r.get("golden_answer") is not None]
        console.print(f"  [yellow][RUN][/yellow] Conv {cid}: grading {len(resps)} responses x {num_runs} rounds with {judge_model}...")
        t_conv = time.perf_counter()
        judge_tokens = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "call_count": 0}

        async def grade_one(r: Dict[str, Any]):
            async def one_round():
                async with sem:
                    return await judge_answer_with_tokens(
                        judge_client, judge_model, r["question"], str(r["golden_answer"]), r["answer"]
                    )
            round_outs = await asyncio.gather(*(one_round() for _ in range(num_runs)))
            judgments = {}
            for idx_r, (is_ok, u) in enumerate(round_outs, 1):
                judgments[f"judgment_{idx_r}"] = is_ok
                for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
                    judge_tokens[k] += u.get(k, 0)
                judge_tokens["call_count"] += 1
            true_cnt = sum(1 for v in judgments.values() if v)
            return {
                "qa_index": r.get("qa_index"),
                "question": r["question"],
                "answer": r["answer"],
                "golden_answer": r["golden_answer"],
                "category": r["category"],
                "category_name": r["category_name"],
                "llm_judgments": judgments,
                "is_correct_majority": true_cnt >= (num_runs / 2),
                "response_duration_ms": r.get("response_duration_ms", 0.0),
                "search_duration_ms": r.get("search_duration_ms", 0.0),
                "total_duration_ms": round(r.get("response_duration_ms", 0.0) + r.get("search_duration_ms", 0.0), 2),
            }

        graded = await asyncio.gather(*(grade_one(r) for r in resps))
        all_grades[group_id] = graded
        wall_s = time.perf_counter() - t_conv

        metrics["stage6_evaluation"][str(cid)] = {
            "num_graded": len(graded),
            "num_runs": num_runs,
            "wall_time_s": round(wall_s, 2),
            "judge_tokens": judge_tokens,
        }
        console.print(f"  [green][DONE][/green] Conv {cid}: graded {len(graded)} answers in {wall_s:.1f}s | judge_tokens={judge_tokens['total_tokens']:,}")

    save_json(judged_path, all_grades)


def build_final_summary(conv_ids: List[int], config: ExperimentConfig, metrics: dict) -> dict:
    save_dir = config.experiment_dir()
    judged = load_json_if_exists(save_dir / "judged.json", {})
    detailed_logs = load_json_if_exists(save_dir / "detailed_retrieval_logs.json", {})

    # Category accuracy (majority vote + per-round)
    cat_stats = {cat: {"correct": 0, "total": 0} for cat in [1, 2, 3, 4]}
    per_conv_cat = {}
    round_correct = [0, 0, 0]
    round_total = [0, 0, 0]

    for cid in conv_ids:
        gid = f"locomo_exp_user_{cid}"
        items = judged.get(gid, [])
        c_map = {cat: {"correct": 0, "total": 0} for cat in [1, 2, 3, 4]}
        for it in items:
            cat = it["category"]
            ok = it["is_correct_majority"]
            if cat in cat_stats:
                cat_stats[cat]["total"] += 1
                c_map[cat]["total"] += 1
                if ok:
                    cat_stats[cat]["correct"] += 1
                    c_map[cat]["correct"] += 1
            for r_idx in range(3):
                key = f"judgment_{r_idx+1}"
                if key in it.get("llm_judgments", {}):
                    round_total[r_idx] += 1
                    if it["llm_judgments"][key]:
                        round_correct[r_idx] += 1
        per_conv_cat[str(cid)] = c_map

    overall_correct = sum(v["correct"] for v in cat_stats.values())
    overall_total = sum(v["total"] for v in cat_stats.values())
    round_accs = [
        round(round_correct[i] / round_total[i] * 100.0, 2) if round_total[i] else 0.0
        for i in range(3)
    ]

    # Token & time summary (Write vs Read vs Judge)
    def sum_tok(stage_dict: dict, subkey: str = "tokens") -> dict:
        out = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "call_count": 0}
        for cid in conv_ids:
            t = stage_dict.get(str(cid), {}).get(subkey, {})
            for k in out:
                out[k] += t.get(k, 0)
        return out

    s1_tok = sum_tok(metrics.get("stage1_episode_extraction", {}), "tokens")
    s2_top_tok = sum_tok(metrics.get("stage2_hypergraph_extraction", {}), "topic_tokens")
    s2_fac_tok = sum_tok(metrics.get("stage2_hypergraph_extraction", {}), "fact_tokens")
    s5_tok = sum_tok(metrics.get("stage5_response_generation", {}), "tokens")
    s6_tok = sum_tok(metrics.get("stage6_evaluation", {}), "judge_tokens")

    write_tok = {
        k: s1_tok[k] + s2_top_tok[k] + s2_fac_tok[k]
        for k in ("prompt_tokens", "completion_tokens", "total_tokens", "call_count")
    }

    # Retrieval stats by category (Multi-Hop, Temporal, etc.)
    ret_by_cat: Dict[str, Dict[str, Any]] = {}
    by_cat_buckets = defaultdict(list)
    for cid in conv_ids:
        for entry in detailed_logs.get(f"locomo_exp_user_{cid}", []):
            by_cat_buckets[entry["category_name"]].append(entry)
    for cname, entries in by_cat_buckets.items():
        ret_by_cat[cname] = {
            "count": len(entries),
            "avg_retrieval_ms": round(float(np.mean([e["total_retrieval_duration_ms"] for e in entries])), 2),
            "avg_topics": round(float(np.mean([e["layer1_topic"]["selected_count"] for e in entries])), 2),
            "avg_episodes": round(float(np.mean([e["layer2_episode"]["selected_count"] for e in entries])), 2),
            "avg_facts": round(float(np.mean([e["layer3_fact"]["selected_count"] for e in entries])), 2),
            "avg_context_words": round(float(np.mean([e["context_word_count"] for e in entries])), 1),
        }

    summary = {
        "experiment_name": config.experiment_name,
        "conversations": conv_ids,
        "hyperparameters": {
            "kT": config.retrieval_config["topic_top_k"],
            "kE": config.retrieval_config["episode_top_k"],
            "kF": config.retrieval_config["fact_top_k"],
            "alpha": config.node_emb_update_weight,
            "aggregate_type": config.hyperedge_emb_aggregate_type,
            "rrf_k": RRF_K,
            "output_type": config.hypergraph_retrieval_output_type,
            "use_reranker": config.use_reranker,
            "embedding_mode": os.environ.get("HYPERMEM_EMBEDDING_MODE", "local"),
            "embedding_model": os.environ.get("HYPERMEM_LOCAL_EMBEDDING_MODEL", config.embedding_config["model_name"]),
            "llm_model": os.environ.get("HYPERMEM_LLM_MODEL", config.llm_config[config.llm_service]["model"]),
            "judge_model": os.environ.get("HYPERMEM_JUDGE_MODEL", config.judge_llm_config["model"]),
        },
        "accuracy_by_category": {
            CATEGORY_NAMES[cat]: {
                "correct": cat_stats[cat]["correct"],
                "total": cat_stats[cat]["total"],
                "accuracy_pct": round(cat_stats[cat]["correct"] / cat_stats[cat]["total"] * 100.0, 2)
                if cat_stats[cat]["total"] else 0.0,
            }
            for cat in [1, 2, 3, 4]
        },
        "priority_multihop_temporal": {
            "correct": cat_stats[1]["correct"] + cat_stats[2]["correct"],
            "total": cat_stats[1]["total"] + cat_stats[2]["total"],
            "accuracy_pct": round(
                (cat_stats[1]["correct"] + cat_stats[2]["correct"])
                / (cat_stats[1]["total"] + cat_stats[2]["total"])
                * 100.0,
                2,
            )
            if (cat_stats[1]["total"] + cat_stats[2]["total"]) else 0.0,
        },
        "overall": {
            "correct": overall_correct,
            "total": overall_total,
            "accuracy_majority_pct": round(overall_correct / overall_total * 100.0, 2) if overall_total else 0.0,
            "per_round_accuracy_pct": round_accs,
            "mean_round_accuracy_pct": round(float(np.mean(round_accs)), 2),
            "std_round_accuracy_pct": round(float(np.std(round_accs)), 2),
        },
        "per_conv_category_accuracy": per_conv_cat,
        "token_costs": {
            "write_stage1_episode": s1_tok,
            "write_stage2_topic": s2_top_tok,
            "write_stage2_fact": s2_fac_tok,
            "write_total": write_tok,
            "read_stage5_response": s5_tok,
            "eval_stage6_judge": s6_tok,
            "grand_total_write_plus_read": {
                k: write_tok[k] + s5_tok[k]
                for k in ("prompt_tokens", "completion_tokens", "total_tokens", "call_count")
            },
        },
        "retrieval_stats_by_category": ret_by_cat,
        "stage_metrics": metrics,
    }

    save_json(save_dir / "baseline_summary.json", summary)

    # Pretty console summary
    tbl = Table(title=f"HyperMem Baseline Accuracy (Convs {conv_ids})")
    tbl.add_column("Category", style="cyan")
    tbl.add_column("Correct", justify="right")
    tbl.add_column("Total", justify="right")
    tbl.add_column("Accuracy (%)", justify="right", style="bold green")
    for cat in [1, 2, 4, 3]:
        name = CATEGORY_NAMES[cat]
        st = summary["accuracy_by_category"][name]
        marker = " *" if cat in (1, 2) else ""
        tbl.add_row(f"{name}{marker}", str(st["correct"]), str(st["total"]), f"{st['accuracy_pct']:.2f}%")
    pmt = summary["priority_multihop_temporal"]
    tbl.add_row("[bold yellow]Multi-Hop + Temporal[/bold yellow]", str(pmt["correct"]), str(pmt["total"]), f"[bold yellow]{pmt['accuracy_pct']:.2f}%[/bold yellow]")
    ov = summary["overall"]
    tbl.add_row("[bold]Overall (Majority)[/bold]", str(ov["correct"]), str(ov["total"]), f"[bold]{ov['accuracy_majority_pct']:.2f}%[/bold]")
    console.print(tbl)

    return summary


async def main():
    parser = argparse.ArgumentParser(description="Run HyperMem Baseline on a LoCoMo subset")
    parser.add_argument("--convs", type=int, nargs="+", default=[6, 7], help="Conversation indices (default: 6 7)")
    parser.add_argument("--categories", type=int, nargs="+", default=[1, 2, 3, 4], help="QA categories to evaluate (default: 1 2 3 4)")
    parser.add_argument("--stages", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6], help="Stages to run")
    parser.add_argument("--force", action="store_true", help="Recompute even if cached files exist")
    parser.add_argument("--check-only", action="store_true", help="Only verify LLM, Judge, and Embedding connectivity")
    args = parser.parse_args()

    config = ExperimentConfig()
    if args.check_only:
        ok = await run_check_only(config)
        sys.exit(0 if ok else 1)

    main_cfg, judge_cfg = get_llm_settings(config)
    if not main_cfg.get("api_key"):
        console.print("[red][ERROR] Missing OPENROUTER_API_KEY in HyperMem/.env[/red]")
        sys.exit(1)

    save_dir = config.experiment_dir()
    save_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = save_dir / "stage_metrics.json"
    metrics = load_json_if_exists(metrics_path, {})

    t_pipeline = time.perf_counter()

    if 1 in args.stages:
        await run_stage1(args.convs, config, main_cfg, metrics, force=args.force)
        save_json(metrics_path, metrics)

    if 2 in args.stages:
        await run_stage2(args.convs, config, main_cfg, metrics, force=args.force)
        save_json(metrics_path, metrics)

    embedding_provider = None
    if 3 in args.stages or 4 in args.stages:
        embedding_provider = create_embedding_provider(config)

    if 3 in args.stages:
        run_stage3(args.convs, config, embedding_provider, metrics, force=args.force)
        save_json(metrics_path, metrics)

    if 4 in args.stages:
        run_stage4(args.convs, args.categories, config, embedding_provider, metrics, force=args.force)
        save_json(metrics_path, metrics)

    if 5 in args.stages:
        await run_stage5(args.convs, config, main_cfg, metrics, force=args.force)
        save_json(metrics_path, metrics)

    if 6 in args.stages:
        await run_stage6(args.convs, config, judge_cfg, metrics, num_runs=3, force=args.force)
        save_json(metrics_path, metrics)

    metrics["total_pipeline_wall_time_s"] = round(time.perf_counter() - t_pipeline, 2)
    save_json(metrics_path, metrics)

    if 6 in args.stages or (save_dir / "judged.json").exists():
        build_final_summary(args.convs, config, metrics)

    console.print(f"\n[bold green]Baseline subset pipeline finished in {metrics['total_pipeline_wall_time_s']:.1f}s![/bold green]")
    console.print(f"Outputs saved in: {save_dir}")


if __name__ == "__main__":
    asyncio.run(main())
