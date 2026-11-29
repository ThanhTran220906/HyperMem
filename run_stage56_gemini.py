#!/usr/bin/env python3
"""
Stage 5 (CoT Answer Generation) & Stage 6 (LLM-as-a-Judge) Runner via Google Gemini REST API.

Uses the exact HyperMem ANSWER_PROMPT_NEMORI_COT prompt and Stage 4 retrieved contexts
from `search_results.json`, with incremental checkpointing and automatic 429 backoff.

Usage:
  python run_stage56_gemini.py --convs 6 7 --categories 1 2
"""

import argparse
import asyncio
import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import aiohttp
import numpy as np
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env", override=False)
sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("HYPERMEM_EXPERIMENT_NAME", "HyperMem-baseline-subset")
os.environ.setdefault("HYPERMEM_USE_RERANKER", "false")
os.environ.setdefault("HYPERMEM_INITIAL_CANDIDATES", "100")
os.environ.setdefault("HYPERMEM_TOPIC_TOP_K", "15")
os.environ.setdefault("HYPERMEM_EPISODE_TOP_K", "25")
os.environ.setdefault("HYPERMEM_FACT_TOP_K", "30")

from hypermem.config import ExperimentConfig
from hypermem.prompts.answer_prompts import ANSWER_PROMPT_NEMORI_COT

console = Console()

CATEGORY_NAMES = {
    1: "Multi-Hop",
    2: "Temporal",
    3: "Open Domain",
    4: "Single-Hop",
}

GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta/models"


async def gemini_generate(
    session: aiohttp.ClientSession,
    api_key: str,
    model: str,
    prompt: str,
    temperature: float = 0.0,
    max_output_tokens: int = 4096,
    max_retries: int = 6,
) -> Tuple[str, Dict[str, int], float]:
    url = f"{GEMINI_BASE}/{model}:generateContent"
    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": max_output_tokens,
        },
    }
    last_err = None
    for attempt in range(max_retries):
        t0 = time.perf_counter()
        try:
            async with session.post(url, params={"key": api_key}, json=payload) as resp:
                body = await resp.text()
                dur_ms = (time.perf_counter() - t0) * 1000.0
                if resp.status == 429:
                    wait_s = min(5 * (2 ** attempt), 65)
                    console.print(f"  [yellow][429][/yellow] {model} rate-limited (attempt {attempt+1}/{max_retries}), sleeping {wait_s}s...")
                    await asyncio.sleep(wait_s)
                    last_err = RuntimeError(f"HTTP 429: {body[:200]}")
                    continue
                if resp.status != 200:
                    last_err = RuntimeError(f"HTTP {resp.status}: {body[:250]}")
                    await asyncio.sleep(min(2 ** attempt, 10))
                    continue

                data = json.loads(body)
                cands = data.get("candidates", [])
                if not cands:
                    last_err = RuntimeError(f"No candidates in response: {body[:200]}")
                    await asyncio.sleep(2)
                    continue

                parts = cands[0].get("content", {}).get("parts", [])
                text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
                if not text:
                    text = "".join(p.get("text", "") for p in parts)

                um = data.get("usageMetadata", {})
                usage = {
                    "prompt_tokens": int(um.get("promptTokenCount", 0)),
                    "completion_tokens": int(um.get("candidatesTokenCount", 0)),
                    "thoughts_tokens": int(um.get("thoughtsTokenCount", 0)),
                    "total_tokens": int(um.get("totalTokenCount", 0)),
                }
                return text, usage, dur_ms
        except Exception as e:
            last_err = e
            await asyncio.sleep(min(2 ** attempt, 10))

    raise RuntimeError(f"Gemini call failed after {max_retries} attempts: {last_err}")


def extract_final_answer(raw_text: str) -> str:
    if "FINAL ANSWER:" in raw_text:
        return raw_text.split("FINAL ANSWER:")[-1].strip()
    return raw_text.strip()


async def run_stage5_gemini(
    save_dir: Path,
    conv_ids: List[int],
    categories: List[int],
    api_key: str,
    model: str,
    concurrency: int = 2,
) -> Dict[str, List[Dict[str, Any]]]:
    search_data = json.load(open(save_dir / "search_results.json", encoding="utf-8"))
    resp_path = save_dir / "responses_gemini.json"
    responses_by_group: Dict[str, List[Dict[str, Any]]] = (
        json.load(open(resp_path, encoding="utf-8")) if resp_path.exists() else {}
    )

    # Index already completed items by (group_id, qa_index)
    done_map: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for gid, items in responses_by_group.items():
        for it in items:
            if it.get("answer"):
                done_map[(gid, it["qa_index"])] = it

    pending = []
    for cid in conv_ids:
        gid = f"locomo_exp_user_{cid}"
        for sr in search_data.get(gid, []):
            qa = sr["original_qa"]
            if qa.get("category") not in categories:
                continue
            key = (gid, sr["qa_index"])
            if key not in done_map:
                pending.append((gid, sr))

    total_target = len(done_map) + len(pending)
    console.print(
        f"\n[bold cyan]=== Stage 5 (Gemini CoT): {model} ===[/bold cyan]\n"
        f"  Target QAs: {total_target} (cached={len(done_map)}, pending={len(pending)}, concurrency={concurrency})"
    )

    if not pending:
        return responses_by_group

    sem = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()
    completed_now = 0
    t_stage = time.perf_counter()

    timeout = aiohttp.ClientTimeout(total=180)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async def worker(gid: str, sr: Dict[str, Any]):
            nonlocal completed_now
            qa = sr["original_qa"]
            prompt = ANSWER_PROMPT_NEMORI_COT.format(
                context=sr["context"],
                question=sr["query"],
            )
            async with sem:
                raw_text = ""
                usage = {"prompt_tokens": 0, "completion_tokens": 0, "thoughts_tokens": 0, "total_tokens": 0}
                dur_ms = 0.0
                for try_i in range(3):
                    raw_text, usage, dur_ms = await gemini_generate(
                        session, api_key, model, prompt, temperature=0.0, max_output_tokens=4096
                    )
                    if "FINAL ANSWER:" in raw_text or try_i == 2:
                        break
                ans = extract_final_answer(raw_text)
                # Gentle pacing to stay well within Free Tier RPM/TPM (~12k tok/req)
                await asyncio.sleep(4.0)

            record = {
                "qa_index": sr["qa_index"],
                "question": sr["query"],
                "answer": ans,
                "raw_cot": raw_text,
                "model": model,
                "category": qa.get("category"),
                "category_name": CATEGORY_NAMES.get(qa.get("category"), str(qa.get("category"))),
                "golden_answer": qa.get("answer"),
                "evidence": qa.get("evidence", []),
                "response_duration_ms": round(dur_ms, 2),
                "search_duration_ms": sr.get("duration_ms", 0.0),
                "token_usage": usage,
            }

            async with lock:
                done_map[(gid, sr["qa_index"])] = record
                completed_now += 1
                if completed_now % 5 == 0 or completed_now == len(pending):
                    # Persist checkpoint
                    out: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
                    for (g, _qidx), rec in sorted(done_map.items(), key=lambda x: (x[0][0], x[0][1])):
                        out[g].append(rec)
                    with open(resp_path, "w", encoding="utf-8") as f:
                        json.dump(dict(out), f, ensure_ascii=False, indent=2)
                    elapsed = time.perf_counter() - t_stage
                    console.print(
                        f"  [green][Stage 5][/green] {completed_now}/{len(pending)} done "
                        f"({elapsed:.1f}s elapsed | last={dur_ms:.0f}ms | tok={usage['total_tokens']:,})"
                    )

        await asyncio.gather(*(worker(gid, sr) for gid, sr in pending))

    out_final: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for (g, _qidx), rec in sorted(done_map.items(), key=lambda x: (x[0][0], x[0][1])):
        out_final[g].append(rec)
    with open(resp_path, "w", encoding="utf-8") as f:
        json.dump(dict(out_final), f, ensure_ascii=False, indent=2)
    return dict(out_final)


def build_judge_prompt(question: str, gold_answer: str, response: str) -> str:
    return f"""You are an expert grader that determines if answers to questions match a gold standard answer.

Your task is to label an answer to a question as 'CORRECT' or 'WRONG'. You will be given:
(1) a question (posed by one user to another user),
(2) a 'gold' (ground truth) answer,
(3) a generated answer.

The gold answer is usually concise. The generated answer may be longer, so be generous as long as it touches on the same key facts/topic as the gold answer.
For time-related questions, accept equivalent dates or relative time references that refer to the same date/period (e.g., "May 7th" vs "7 May").
For multi-hop questions, the generated answer must capture the essential parts of the gold answer (if it misses key items or gives wrong facts, label WRONG).

Question: {question}
Gold answer: {gold_answer}
Generated answer: {response}

Return ONLY a valid JSON object with two keys:
{{"reasoning": "one concise sentence explaining why", "label": "CORRECT" or "WRONG"}}"""


async def run_stage6_gemini(
    save_dir: Path,
    conv_ids: List[int],
    categories: List[int],
    api_key: str,
    judge_model: str,
    concurrency: int = 3,
) -> Dict[str, List[Dict[str, Any]]]:
    resp_path = save_dir / "responses_gemini.json"
    judged_path = save_dir / "judged_gemini.json"
    responses_by_group = json.load(open(resp_path, encoding="utf-8"))
    judged_by_group: Dict[str, List[Dict[str, Any]]] = (
        json.load(open(judged_path, encoding="utf-8")) if judged_path.exists() else {}
    )

    done_map: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for gid, items in judged_by_group.items():
        for it in items:
            done_map[(gid, it["qa_index"])] = it

    pending = []
    for cid in conv_ids:
        gid = f"locomo_exp_user_{cid}"
        for r in responses_by_group.get(gid, []):
            if r.get("category") not in categories or r.get("golden_answer") is None:
                continue
            if (gid, r["qa_index"]) not in done_map:
                pending.append((gid, r))

    console.print(
        f"\n[bold cyan]=== Stage 6 (Gemini Judge): {judge_model} ===[/bold cyan]\n"
        f"  Target QAs: {len(done_map) + len(pending)} (cached={len(done_map)}, pending={len(pending)})"
    )

    if pending:
        sem = asyncio.Semaphore(concurrency)
        lock = asyncio.Lock()
        completed_now = 0
        timeout = aiohttp.ClientTimeout(total=120)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async def grade_worker(gid: str, r: Dict[str, Any]):
                nonlocal completed_now
                prompt = build_judge_prompt(r["question"], str(r["golden_answer"]), r["answer"])
                async with sem:
                    raw, usage, dur_ms = await gemini_generate(
                        session, api_key, judge_model, prompt, temperature=0.0, max_output_tokens=512
                    )
                    await asyncio.sleep(2.5)

                label = "WRONG"
                reasoning = ""
                try:
                    m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
                    parsed = json.loads(m.group() if m else raw)
                    label = str(parsed.get("label", "WRONG")).strip().upper()
                    reasoning = str(parsed.get("reasoning", "")).strip()
                except Exception:
                    if "CORRECT" in raw.upper() and "WRONG" not in raw.upper():
                        label = "CORRECT"
                    reasoning = raw[:200]

                rec = {
                    **{k: r[k] for k in ("qa_index", "question", "answer", "golden_answer", "category", "category_name", "evidence", "response_duration_ms", "search_duration_ms", "token_usage", "model")},
                    "judge_model": judge_model,
                    "judge_label": label,
                    "is_correct": label == "CORRECT",
                    "judge_reasoning": reasoning,
                    "judge_token_usage": usage,
                    "judge_duration_ms": round(dur_ms, 2),
                }
                async with lock:
                    done_map[(gid, r["qa_index"])] = rec
                    completed_now += 1
                    if completed_now % 10 == 0 or completed_now == len(pending):
                        out: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
                        for (g, _qidx), it in sorted(done_map.items(), key=lambda x: (x[0][0], x[0][1])):
                            out[g].append(it)
                        with open(judged_path, "w", encoding="utf-8") as f:
                            json.dump(dict(out), f, ensure_ascii=False, indent=2)
                        console.print(f"  [green][Stage 6][/green] {completed_now}/{len(pending)} graded")

            await asyncio.gather(*(grade_worker(gid, r) for gid, r in pending))

    out_final: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for (g, _qidx), it in sorted(done_map.items(), key=lambda x: (x[0][0], x[0][1])):
        out_final[g].append(it)
    with open(judged_path, "w", encoding="utf-8") as f:
        json.dump(dict(out_final), f, ensure_ascii=False, indent=2)
    return dict(out_final)


def print_summary(save_dir: Path, judged: Dict[str, List[Dict[str, Any]]]):
    by_cat = defaultdict(lambda: {"correct": 0, "total": 0, "prompt_tok": 0, "comp_tok": 0, "thought_tok": 0, "total_tok": 0, "resp_ms": [], "ret_ms": []})
    for gid, items in judged.items():
        for it in items:
            cn = it["category_name"]
            for key in (cn, "Overall"):
                b = by_cat[key]
                b["total"] += 1
                if it["is_correct"]:
                    b["correct"] += 1
                tu = it.get("token_usage", {})
                b["prompt_tok"] += tu.get("prompt_tokens", 0)
                b["comp_tok"] += tu.get("completion_tokens", 0)
                b["thought_tok"] += tu.get("thoughts_tokens", 0)
                b["total_tok"] += tu.get("total_tokens", 0)
                b["resp_ms"].append(it.get("response_duration_ms", 0.0))
                b["ret_ms"].append(it.get("search_duration_ms", 0.0))

    tbl = Table(title="Stage 5 & 6 Baseline Results (Gemini)")
    tbl.add_column("Category", style="cyan")
    tbl.add_column("Correct/Total", justify="right")
    tbl.add_column("Accuracy", justify="right", style="bold green")
    tbl.add_column("Read Tokens", justify="right")
    tbl.add_column("Avg Resp ms", justify="right")
    for k in ["Multi-Hop", "Temporal", "Single-Hop", "Open Domain", "Overall"]:
        if by_cat[k]["total"] == 0:
            continue
        b = by_cat[k]
        acc = b["correct"] / b["total"] * 100.0
        tbl.add_row(
            k,
            f"{b['correct']}/{b['total']}",
            f"{acc:.2f}%",
            f"{b['total_tok']:,}",
            f"{np.mean(b['resp_ms']):.0f}",
        )
    console.print(tbl)

    summary_out = {
        k: {
            "correct": b["correct"],
            "wrong": b["total"] - b["correct"],
            "total": b["total"],
            "accuracy_pct": round(b["correct"] / b["total"] * 100.0, 2) if b["total"] else 0.0,
            "read_prompt_tokens": b["prompt_tok"],
            "read_completion_tokens": b["comp_tok"],
            "read_thoughts_tokens": b["thought_tok"],
            "read_total_tokens": b["total_tok"],
            "avg_response_ms": round(float(np.mean(b["resp_ms"])), 1) if b["resp_ms"] else 0.0,
            "avg_retrieval_ms": round(float(np.mean(b["ret_ms"])), 1) if b["ret_ms"] else 0.0,
        }
        for k, b in by_cat.items()
        if b["total"] > 0
    }
    with open(save_dir / "stage56_gemini_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_out, f, ensure_ascii=False, indent=2)


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--convs", type=int, nargs="+", default=[6, 7])
    parser.add_argument("--categories", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--model", type=str, default="gemini-3-flash-preview")
    parser.add_argument("--judge-model", type=str, default="gemini-3.1-flash-lite")
    parser.add_argument("--concurrency", type=int, default=2)
    args = parser.parse_args()

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        console.print("[red]Missing GEMINI_API_KEY in HyperMem/.env[/red]")
        sys.exit(1)

    cfg = ExperimentConfig()
    save_dir = cfg.experiment_dir()

    await run_stage5_gemini(save_dir, args.convs, args.categories, api_key, args.model, args.concurrency)
    judged = await run_stage6_gemini(save_dir, args.convs, args.categories, api_key, args.judge_model, concurrency=1)
    print_summary(save_dir, judged)


if __name__ == "__main__":
    asyncio.run(main())
