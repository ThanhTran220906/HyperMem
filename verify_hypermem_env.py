"""
End-to-end smoke test for HyperMem environment & 4 core mechanisms:
1. Episode boundary detection (`should_end` + `smart_mask_flag` sliding buffer)
2. Topic aggregation (`TopicExtractor` + `HypergraphExtractor`)
3. Embedding propagation (`h'_v = h_v + alpha * Agg(h_e)`) + BM25 indexing
4. Top-k hierarchical retrieval (`kT=15, kE=25, kF=30`, RRF k=60)

Runs completely offline using deterministic mock LLM & Embedding providers
to verify all imports, NLTK resources, PyTorch, NumPy, Pydantic, and core logic.
"""

import asyncio
import json
import os
import pickle
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import List

import numpy as np
import torch

# Configure paper top-k before importing ExperimentConfig
os.environ["HYPERMEM_EXPERIMENT_NAME"] = "smoke-test"
os.environ["HYPERMEM_USE_RERANKER"] = "false"
os.environ["HYPERMEM_INITIAL_CANDIDATES"] = "100"
os.environ["HYPERMEM_TOPIC_TOP_K"] = "15"
os.environ["HYPERMEM_EPISODE_TOP_K"] = "25"
os.environ["HYPERMEM_FACT_TOP_K"] = "30"

REPO_ROOT = Path(__file__).resolve().parent / "HyperMem"
sys.path.insert(0, str(REPO_ROOT))

from hypermem.config import ExperimentConfig
from hypermem.extractors.conv_episode_extractor import ConvEpisodeExtractor
from hypermem.extractors.episode_extractor import RawData
from hypermem.extractors.fact_extractor import FactExtractor
from hypermem.extractors.hypergraph_extractor import HypergraphExtractor
from hypermem.extractors.topic_extractor import TopicExtractor, TopicExtractRequest
from hypermem.llm.embedding_provider import EmbeddingProvider
from hypermem.main.stage1_memory_extraction import episode_extraction_from_conversation
from hypermem.main.stage3_hypergraph_index import (
    build_bm25_index_for_single_conv,
    build_embedding_index_for_single_conv,
    ensure_nltk_data,
)
from hypermem.main.stage4_hypergraph_retrieval import (
    format_hierarchical_results,
    hierarchical_retrieval,
)


class MockLLMProvider:
    """Deterministic mock LLM covering Stage 1 & Stage 2 prompts."""

    def __init__(self):
        self.boundary_calls = 0

    async def generate(self, prompt: str, temperature=None, extra_body=None, response_format=None) -> str:
        # 1. Episode boundary detection
        if "episodic memory boundary detection expert" in prompt:
            self.boundary_calls += 1
            new_msg = prompt.split("Newly added messages:")[-1].lower()
            if "shoes" in new_msg or "guitar" in new_msg:
                return json.dumps({
                    "reasoning": "New event or topic detected.",
                    "should_end": True,
                    "confidence": 0.95,
                    "topic_summary": "Alice marathon / guitar discussion",
                })
            return json.dumps({
                "reasoning": "Continuing the same conversation thread.",
                "should_end": False,
                "confidence": 0.90,
                "topic_summary": "",
            })

        # 2. Episode memory generation
        if "episodic memory generation expert" in prompt:
            if "guitar" in prompt.lower():
                return json.dumps({
                    "title": "Alice Starts Learning Guitar",
                    "summary": "Alice bought an acoustic guitar and practiced chords.",
                    "content": "Alice shared that she bought an acoustic guitar and started practicing basic chords.",
                })
            if "shoes" in prompt.lower():
                return json.dumps({
                    "title": "Alice Buys Running Shoes for Marathon",
                    "summary": "Alice bought new Nike running shoes for the April marathon.",
                    "content": "Alice bought new Nike running shoes to prepare for the April marathon race.",
                })
            return json.dumps({
                "title": "Alice Trains for April Marathon",
                "summary": "Alice ran 10km in Central Park preparing for the April marathon.",
                "content": "Alice told Bob she ran 10km in Central Park to prepare for the April marathon.",
            })

        # 3. Topic match (batched)
        if "whether a memory episode belongs to an existing topic" in prompt:
            ep_section = prompt.split("EPISODE:")[-1].split("TOPICS")[0].lower()
            if "shoes" in ep_section or "marathon" in ep_section:
                return json.dumps({"results": [{"topic_id": "topic_1", "match": True}]})
            return json.dumps({"results": [{"topic_id": "topic_1", "match": False}]})

        # 3b. Topic update
        if "updating topics while maintaining their specific identity" in prompt:
            return json.dumps({
                "title": "Alice April Marathon Training",
                "summary": "Alice is training in Central Park for the April marathon and bought new Nike running shoes.",
                "keywords": ["Alice", "marathon", "running", "Central Park", "April", "shoes", "Nike"],
            })

        # 4. New topic creation
        if "Extract a topic representing ONE SPECIFIC situation" in prompt:
            if "guitar" in prompt.lower():
                return json.dumps({
                    "title": "Alice Learning Acoustic Guitar",
                    "summary": "Alice bought a guitar and began practicing chords.",
                    "keywords": ["Alice", "guitar", "chords", "music"],
                })
            return json.dumps({
                "title": "Alice April Marathon Training",
                "summary": "Alice is training in Central Park for the April marathon.",
                "keywords": ["Alice", "marathon", "running", "Central Park", "April"],
            })

        # 5. Episode role & weight assignment
        if "Assign a role and importance weight to each episode" in prompt:
            if "--- Episode 2 ---" in prompt:
                return json.dumps({
                    "episode_roles": [
                        {"episode_id": "episode_1", "role": "initiating", "weight": 0.9, "rationale": "Starts training"},
                        {"episode_id": "episode_2", "role": "developing", "weight": 0.7, "rationale": "Bought gear"},
                    ],
                    "coherence_score": 0.92,
                    "reasoning": "Two sequential episodes in marathon training.",
                })
            return json.dumps({
                "episode_roles": [
                    {"episode_id": "episode_1", "role": "initiating", "weight": 0.9, "rationale": "Starts the thread"}
                ],
                "coherence_score": 0.95,
                "reasoning": "Single initiating episode.",
            })

        # 6. Fact extraction
        if "extracting queryable facts from memory topics" in prompt:
            if "guitar" in prompt.lower():
                return json.dumps({
                    "facts": [{
                        "fact_id": "fact_1",
                        "content": "Alice bought an acoustic guitar and started practicing chords.",
                        "episode_ids": ["episode_1"],
                        "confidence": 0.95,
                        "temporal": "May 2025",
                        "spatial": "Home",
                        "keywords": ["Alice", "guitar", "chords"],
                        "query_patterns": ["What instrument is Alice learning?"],
                    }],
                    "reasoning": "Extracted guitar fact.",
                })
            return json.dumps({
                "facts": [
                    {
                        "fact_id": "fact_1",
                        "content": "Alice ran 10km in Central Park to train for the April marathon.",
                        "episode_ids": ["episode_1"],
                        "confidence": 0.95,
                        "temporal": "March 2025",
                        "spatial": "Central Park",
                        "keywords": ["Alice", "marathon", "10km", "Central Park"],
                        "query_patterns": ["Where does Alice train for the marathon?"],
                    },
                    {
                        "fact_id": "fact_2",
                        "content": "Alice bought new Nike running shoes for the April marathon.",
                        "episode_ids": ["episode_2"],
                        "confidence": 0.92,
                        "temporal": "March 2025",
                        "spatial": "Sports Store",
                        "keywords": ["Alice", "Nike", "shoes", "marathon"],
                        "query_patterns": ["What shoes did Alice buy for the marathon?"],
                    },
                ],
                "reasoning": "Extracted marathon facts.",
            })

        # 7. Fact role assignment
        if "fact_roles" in prompt:
            if "--- Fact 2 ---" in prompt:
                return json.dumps({
                    "fact_roles": [
                        {"fact_id": "fact_1", "role": "core", "weight": 0.95},
                        {"fact_id": "fact_2", "role": "detail", "weight": 0.75},
                    ],
                    "extraction_confidence": 0.95,
                    "reasoning": "Core + detail facts.",
                })
            return json.dumps({
                "fact_roles": [{"fact_id": "fact_1", "role": "core", "weight": 0.95}],
                "extraction_confidence": 0.95,
                "reasoning": "Core fact.",
            })

        raise RuntimeError(f"Unhandled mock prompt prefix: {prompt[:200]}")


class MockEmbeddingProvider(EmbeddingProvider):
    """Deterministic keyword-hashed 8D embedding provider for offline verification."""

    def __init__(self):
        super().__init__(base_url="http://mock/v1/embeddings", model_name="Qwen3-Embedding-4B")

    def embed(self, texts: List[str]) -> List[List[float]]:
        vocab = ["marathon", "park", "running", "april", "guitar", "chords", "music", "alice"]
        vectors = []
        for t in texts:
            tl = t.lower()
            vec = [1.0 if w in tl else 0.05 for w in vocab]
            vectors.append(vec)
        return vectors


async def run_smoke_test():
    print("=" * 70)
    print("HyperMem Environment & Core Pipeline Smoke Test")
    print("=" * 70)

    # Check config & top-k overrides
    cfg = ExperimentConfig()
    assert cfg.retrieval_config["topic_top_k"] == 15
    assert cfg.retrieval_config["episode_top_k"] == 25
    assert cfg.retrieval_config["fact_top_k"] == 30
    assert cfg.node_emb_update_weight == 0.5
    assert cfg.hyperedge_emb_aggregate_type == "sum"
    print(f"[OK] Config verified: experiment_name={cfg.experiment_name}")
    print(f"     kT={cfg.retrieval_config['topic_top_k']}, kE={cfg.retrieval_config['episode_top_k']}, kF={cfg.retrieval_config['fact_top_k']}, alpha={cfg.node_emb_update_weight}, agg={cfg.hyperedge_emb_aggregate_type}")

    mock_llm = MockLLMProvider()
    mock_emb = MockEmbeddingProvider()

    # ----- Core Point 1: Episode Boundary Detection (should_end) -----
    messages = [
        {"speaker_id": "alice_0", "speaker_name": "Alice", "content": "Hey Bob, I started training for the April marathon!", "timestamp": "2025-03-01T10:00:00"},
        {"speaker_id": "bob_0", "speaker_name": "Bob", "content": "Nice! How far did you run today?", "timestamp": "2025-03-01T10:01:00"},
        {"speaker_id": "alice_0", "speaker_name": "Alice", "content": "I ran 10km in Central Park this morning.", "timestamp": "2025-03-01T10:02:00"},
        {"speaker_id": "alice_0", "speaker_name": "Alice", "content": "Today I bought new Nike running shoes for the marathon.", "timestamp": "2025-03-10T14:00:00"},
        {"speaker_id": "bob_0", "speaker_name": "Bob", "content": "Great choice of running shoes!", "timestamp": "2025-03-10T14:01:00"},
        {"speaker_id": "alice_0", "speaker_name": "Alice", "content": "By the way, yesterday I bought an acoustic guitar and started learning chords!", "timestamp": "2025-05-01T18:00:00"},
        {"speaker_id": "bob_0", "speaker_name": "Bob", "content": "That's awesome, guitar is so much fun.", "timestamp": "2025-05-01T18:01:00"},
    ]
    raw_data_list = [RawData(content=m, data_id=f"msg_{i}") for i, m in enumerate(messages)]
    episodes = await episode_extraction_from_conversation(
        raw_data_list=raw_data_list,
        llm_provider=mock_llm,
        conv_id="0",
    )
    assert len(episodes) == 3, f"Expected 3 episodes, got {len(episodes)}"
    for ep in episodes:
        if isinstance(ep.timestamp, (int, float)):
            ep.timestamp = datetime.fromtimestamp(ep.timestamp)
    print(f"[OK] Core 1 (Episode boundary should_end): split {len(messages)} msgs -> {len(episodes)} episodes")

    # ----- Core Point 2: Topic Aggregation & Hypergraph Building -----
    topic_extractor = TopicExtractor(llm_provider=mock_llm, topic_match_batch_size=10)
    t0 = await topic_extractor._extract_new_topic([episodes[0]])
    he0 = await topic_extractor._build_episode_hyperedge(t0, [episodes[0]])
    topic_map = {t0.topic_id: t0}
    he_map = {t0.topic_id: he0}

    for idx in range(1, len(episodes)):
        req = TopicExtractRequest(
            history_episode_list=episodes[:idx],
            new_episode=episodes[idx],
            existing_topics=list(topic_map.values()),
        )
        t_res, he_res_list = await topic_extractor.extract_topic(req)
        for t in t_res.topics:
            topic_map[t.topic_id] = t
        for hr in he_res_list:
            he_map[hr.topic_id] = hr

    assert len(topic_map) == 2, f"Expected 2 topics (ep0+ep1 merged, ep2 new), got {len(topic_map)}"

    from hypermem.extractors.topic_extractor import TopicExtractResult
    merged_topic_result = TopicExtractResult(topics=list(topic_map.values()), action="merged")

    fact_extractor = FactExtractor(llm_provider=mock_llm)
    ep_map = {ep.event_id: ep for ep in episodes}
    fact_results, fact_he_results = [], []
    for topic in merged_topic_result.topics:
        fr, fhr = await fact_extractor.extract_facts(topic, [ep_map[eid] for eid in topic.episode_ids])
        fact_results.append(fr)
        fact_he_results.extend(fhr)

    hg = HypergraphExtractor().build_hypergraph(
        episodes=episodes,
        fact_results=fact_results,
        fact_hyperedge_results=fact_he_results,
        topic_extract_result=merged_topic_result,
        episode_hyperedge_results=list(he_map.values()),
    )
    link_errors = hg.validate_bidirectional_links()
    assert not link_errors, f"Bidirectional link errors: {link_errors}"
    print(f"[OK] Core 2 (Topic aggregation & Hypergraph): stats={hg.get_stats()}, link_errors=0")

    # ----- Core Point 3: BM25 & Embedding Propagation h'_v = h_v + alpha * Agg(h_e) -----
    ensure_nltk_data()
    from nltk.corpus import stopwords
    from nltk.stem import PorterStemmer

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        hg_dir = tmp / "hypergraphs"
        bm25_dir = tmp / "bm25_index"
        vec_dir = tmp / "vectors"
        hg_dir.mkdir()
        bm25_dir.mkdir()
        vec_dir.mkdir()

        hg_file = hg_dir / "hypergraph_conv_0.json"
        with open(hg_file, "w", encoding="utf-8") as f:
            json.dump(hg.to_dict(), f, ensure_ascii=False, indent=2)

        ok_bm25, status_bm25 = build_bm25_index_for_single_conv(
            conv_id=0,
            data_dir=hg_dir,
            bm25_save_dir=bm25_dir,
            stemmer=PorterStemmer(),
            stop_words=set(stopwords.words("english")),
            skip_existing=False,
        )
        assert ok_bm25 and status_bm25 == "completed"

        ok_emb, status_emb = build_embedding_index_for_single_conv(
            conv_id=0,
            data_dir=hg_dir,
            emb_save_dir=vec_dir,
            embedding_provider=mock_emb,
            alpha=cfg.node_emb_update_weight,
            aggregate_type=cfg.hyperedge_emb_aggregate_type,
            skip_existing=False,
        )
        assert ok_emb and status_emb == "completed"

        with open(vec_dir / "hypergraph_embedding_index_enhanced_conv_0.pkl", "rb") as f:
            enhanced = pickle.load(f)
        meta = enhanced["metadata"]
        assert meta["alpha"] == 0.5 and meta["aggregate_type"] == "sum"
        assert meta["num_nodes"] == 8  # 3 episodes + 3 facts + 2 topics
        assert meta["num_updated_nodes"] == 6  # 3 episodes + 3 facts (2 topics unchanged)
        print(f"[OK] Core 3 (Embedding propagation): metadata={meta}")

        # ----- Core Point 4: Top-k Hierarchical Retrieval (kT=15, kE=25, kF=30) -----
        with open(bm25_dir / "hypergraph_bm25_index_conv_0.pkl", "rb") as f:
            bm25_data = pickle.load(f)
        with open(vec_dir / "hypergraph_embedding_index_conv_0.pkl", "rb") as f:
            emb_index = pickle.load(f)

        query = "Where does Alice train in Central Park for the April marathon?"
        ret = hierarchical_retrieval(
            query=query,
            hypergraph=hg.to_dict(),
            bm25=bm25_data["bm25"],
            docs=bm25_data["docs"],
            emb_index=emb_index,
            embedding_provider=mock_emb,
            reranker_provider=None,
            config=cfg,
        )
        top_fact = ret["facts"][0][0]["content"]
        assert "Central Park" in top_fact, f"Unexpected top fact: {top_fact}"
        ctx = format_hierarchical_results(ret, "Alice", "Bob", input_type=cfg.hypergraph_retrieval_output_type)
        assert "## Relevant Memory Cells:" in ctx and "## Relevant Facts:" in ctx
        assert "## Relevant Topics:" not in ctx  # output_type="011" omits topics
        print(f"[OK] Core 4 (Top-k RRF retrieval): top_fact='{top_fact}'")

    print("=" * 70)
    print("ALL 4 CORE MECHANISMS & ENVIRONMENT CHECKS PASSED!")
    print("=" * 70)


if __name__ == "__main__":
    asyncio.run(run_smoke_test())
