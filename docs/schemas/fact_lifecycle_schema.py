"""
Bitemporal Fact Lifecycle & Typed Cross-Episode Edge Schema for HyperMem (Group 2 Proposal).

Backward-compatible extension of `hypermem/structure.py`:
- Preserves all existing `FactNode` fields (`id`, `content`, `episode_ids`, `topic_id`, `temporal`, etc.)
- Adds Zep/Graphiti-inspired bitemporal lifecycle (`valid_from`, `valid_until`, `invalid_at`,
  `ingested_at`, `expired_at`, `source_utterance_time`) and explicit `FactStatus`
- Adds canonical entity/slot keys (`subject_entity`, `attribute_slot`, `entity_aliases`)
- Adds directed typed cross-episode edges (`FactRelationEdge`) supporting:
  `supersedes`, `corrects`, `causes`, `fulfills`, `cancels`, `elaborates`, `corefers`,
  `temporal_overlap`, `precedes`
- Adds deterministic bitemporal query helpers & 1-hop typed-edge graph expansion.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple

from pydantic import BaseModel, Field, model_validator


# ==================== Enums ====================


class FactStatus(str, Enum):
    """Explicit lifecycle state of a FactNode."""
    PLANNED = "planned"          # Future intention/plan (e.g., "leaving for Toronto on July 11")
    ACTIVE = "active"            # Currently valid ongoing state or established fact
    COMPLETED = "completed"      # Past bounded event / fulfilled plan
    SUPERSEDED = "superseded"    # Replaced by a newer state via a `supersedes` edge (soft-invalidated)
    RETRACTED = "retracted"      # Corrected/cancelled via a `corrects` or `cancels` edge
    UNCERTAIN = "uncertain"      # Ambiguous or unverified claim


class TemporalGranularity(str, Enum):
    """Precision of real-world validity bounds."""
    EXACT_TIMESTAMP = "exact_timestamp"
    DAY = "day"
    WEEK = "week"
    MONTH = "month"
    YEAR = "year"
    INTERVAL = "interval"
    UNSPECIFIED = "unspecified"


class FactRelationType(str, Enum):
    """Directed typed edges connecting FactNodes across Episodes/Topics."""
    # Lifecycle & Conflict Resolution (Zep/Graphiti-style)
    SUPERSEDES = "supersedes"              # New state replaces old state -> sets invalid_at & expired_at on target
    CORRECTS = "corrects"                  # New fact fixes factual/temporal error -> sets target status=RETRACTED
    CANCELS = "cancels"                    # Planned event was cancelled -> sets target status=RETRACTED
    FULFILLS = "fulfills"                  # Planned event happened -> links plan -> outcome, sets target status=COMPLETED

    # Cross-Episode Reasoning & Multi-Hop Bridging
    CAUSES = "causes"                      # Causal chain across episodes (A led to B)
    ELABORATES = "elaborates"              # Adds missing detail (location/date/attribute) to an earlier fact
    COREFERS = "corefers"                  # Explicitly merges two surface names for the same entity/project
    TEMPORAL_OVERLAP = "temporal_overlap"  # Interval fact A temporally contains/overlaps event B
    PRECEDES = "precedes"                  # Explicit chronological ordering (A before B)


class ReconciliationAction(str, Enum):
    """Write-time decision returned by the Conflict Reconciliation Engine (Mem0 + Graphiti hybrid)."""
    ADD = "add"                        # Brand new fact, no conflict
    MERGE_DUPLICATE = "merge_duplicate"# Semantically identical fact (NOOP / merge episode_ids & boost confidence)
    SUPERSEDE = "supersede"            # Insert new fact + create SUPERSEDES edge + soft-invalidate old fact
    RETRACT_AND_ADD = "retract_and_add"# Insert new fact + create CORRECTS/CANCELS edge + retract old fact
    LINK_TYPED = "link_typed"          # Insert new fact + create non-conflicting edge (CAUSES/ELABORATES/COREFERS/FULFILLS/TEMPORAL_OVERLAP)


# ==================== Bitemporal Sub-Model ====================


class BitemporalSpan(BaseModel):
    """
    Two-axis temporal metadata modeled after Zep/Graphiti `EntityEdge`:
      - Real-World Time (T): valid_from, valid_until, invalid_at
      - System / Provenance Time (T'): source_utterance_time, ingested_at, expired_at
    """
    # Real-World Time (Valid Time Axis T)
    valid_from: Optional[datetime] = Field(
        default=None,
        description="When the fact became true or the event started in the real world (t_valid)."
    )
    valid_until: Optional[datetime] = Field(
        default=None,
        description="Expected/actual natural end of a bounded event (e.g., trip end date July 20)."
    )
    invalid_at: Optional[datetime] = Field(
        default=None,
        description="When an ongoing state ceased to be true due to a superseding event (t_invalid)."
    )
    is_ongoing: bool = Field(
        default=False,
        description="True for open-ended states/preferences until invalidated (e.g., job, residence, hobby)."
    )
    granularity: TemporalGranularity = Field(
        default=TemporalGranularity.UNSPECIFIED,
        description="Precision of valid_from/valid_until to prevent over-specifying 'last week' into a wrong single day."
    )
    raw_temporal_expr: Optional[str] = Field(
        default=None,
        description="Original relative expression from dialogue (e.g., 'last week', 'for a few weeks', 'weekend')."
    )

    # System / Provenance Time (Transaction Time Axis T')
    source_utterance_time: Optional[datetime] = Field(
        default=None,
        description="Dialogue session timestamp when the speaker stated this fact (anchors relative time)."
    )
    ingested_at: datetime = Field(
        default_factory=datetime.utcnow,
        description="System timestamp when HyperMem created this FactNode (t'_created)."
    )
    expired_at: Optional[datetime] = Field(
        default=None,
        description="System timestamp when HyperMem detected a contradiction/supersession and retired this fact (t'_expired)."
    )

    @model_validator(mode="after")
    def _check_bounds(self) -> "BitemporalSpan":
        if self.valid_from and self.valid_until and self.valid_until < self.valid_from:
            raise ValueError(f"valid_until ({self.valid_until}) cannot precede valid_from ({self.valid_from})")
        if self.valid_from and self.invalid_at and self.invalid_at < self.valid_from:
            raise ValueError(f"invalid_at ({self.invalid_at}) cannot precede valid_from ({self.valid_from})")
        return self

    def effective_end(self) -> Optional[datetime]:
        """Earliest real-world end bound (invalid_at overrides valid_until if earlier)."""
        bounds = [b for b in (self.valid_until, self.invalid_at) if b is not None]
        return min(bounds) if bounds else None

    def is_valid_at(self, query_time: datetime) -> bool:
        """Check whether this fact holds at a specific real-world point-in-time `query_time`."""
        if self.valid_from and query_time < self.valid_from:
            return False
        end = self.effective_end()
        if end and query_time > end:
            return False
        return True

    def is_currently_active(self) -> bool:
        """True if not soft-expired on system axis and not invalidated on real-world axis."""
        return self.expired_at is None and self.invalid_at is None


# ==================== Extended FactNode ====================


class BitemporalFactNode(BaseModel):
    """
    Backward-compatible extension of `hypermem.structure.FactNode` with bitemporal
    lifecycle, canonical entity/slot keys, and version lineage.
    """
    # --- Existing HyperMem FactNode fields (preserved verbatim) ---
    id: str = Field(..., description="Unique fact identifier (fact_id)")
    content: str = Field(..., description="Self-contained fact statement")
    episode_ids: List[str] = Field(default_factory=list, description="Source Episode IDs")
    topic_id: str = Field(default="", description="Primary Topic ID")
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    temporal: Optional[str] = Field(default=None, description="Legacy human-readable temporal string")
    spatial: Optional[str] = Field(default=None, description="Location string")
    keywords: List[str] = Field(default_factory=list)
    query_patterns: List[str] = Field(default_factory=list)
    timestamp: Optional[datetime] = Field(default=None, description="Legacy timestamp (now aligned to source_utterance_time)")
    hyperedge: Dict[str, str] = Field(default_factory=dict, description="FactHyperedge ID -> FactRole")

    # --- Group 2 Extensions: Lifecycle & Entity Slot ---
    status: FactStatus = Field(default=FactStatus.ACTIVE, description="Current lifecycle status")
    bitemporal: BitemporalSpan = Field(default_factory=BitemporalSpan, description="Bitemporal validity & provenance")

    # Entity-Slot Key for precision conflict scoping (prevents conflating distinct objects like old IT job vs new dream job)
    subject_entity: Optional[str] = Field(
        default=None,
        description="Canonical subject entity (e.g., 'John', 'Jolene', 'James')"
    )
    attribute_slot: Optional[str] = Field(
        default=None,
        description="Scoped semantic slot (e.g., 'employment:it_job_3yr', 'employment:dream_job_2022', 'location:2022-07-trip', 'project:engineering_solar_robotics')"
    )
    entity_aliases: List[str] = Field(
        default_factory=list,
        description="Alternative surface names linked via COREFERS (e.g., ['robotics project', 'solar powered vehicle engineering project'])"
    )
    source_dia_ids: List[str] = Field(
        default_factory=list,
        description="Exact ground-truth dialogue turn IDs (e.g., ['D13:5']) for auditability"
    )
    version: int = Field(default=1, ge=1, description="Monotonic version number within its entity-slot lineage")
    superseded_by: Optional[str] = Field(default=None, description="Fast pointer to superseding FactNode ID")

    def format_for_prompt(self, outgoing_edges: Optional[List["FactRelationEdge"]] = None) -> str:
        """Render fact with explicit lifecycle & relation annotations for Stage 5 LLM context."""
        tags = [f"STATUS={self.status.value.upper()}"]
        if self.bitemporal.valid_from:
            vf = self.bitemporal.valid_from.strftime("%Y-%m-%d")
            end = self.bitemporal.effective_end()
            vu = end.strftime("%Y-%m-%d") if end else ("ongoing" if self.bitemporal.is_ongoing else vf)
            tags.append(f"VALID={vf}..{vu}")
        if self.bitemporal.source_utterance_time:
            tags.append(f"STATED={self.bitemporal.source_utterance_time.strftime('%Y-%m-%d')}")
        if self.superseded_by:
            tags.append(f"SUPERSEDED_BY={self.superseded_by}")

        header = f"[{ ' | '.join(tags) }]"
        lines = [f"{header} {self.content}"]
        if self.spatial:
            lines.append(f"  Location: {self.spatial}")
        if outgoing_edges:
            rel_strs = [f"{e.relation_type.value} -> {e.target_fact_id} ({e.rationale})" for e in outgoing_edges]
            lines.append(f"  Relations: {'; '.join(rel_strs)}")
        return "\n".join(lines)


# ==================== Typed Cross-Episode Directed Edge ====================


class FactRelationEdge(BaseModel):
    """
    Directed, typed relation between two FactNodes (same-episode or cross-episode/cross-topic).
    Stored alongside `fact_hyperedges` in `Hypergraph` (new field: `fact_relations`).
    """
    id: str = Field(..., description="Unique edge ID (e.g., 'frel_...')")
    source_fact_id: str = Field(..., description="Newer / causing / elaborating FactNode ID")
    target_fact_id: str = Field(..., description="Older / affected / referenced FactNode ID")
    relation_type: FactRelationType = Field(..., description="Semantic edge type")

    # Cross-episode provenance
    source_episode_id: str = Field(default="", description="Episode containing source_fact_id")
    target_episode_id: str = Field(default="", description="Episode containing target_fact_id")
    is_cross_episode: bool = Field(default=True, description="True if source and target come from different episodes")

    # Metadata & confidence
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    rationale: str = Field(default="", description="One-sentence justification produced by the reconciliation judge")
    created_at: datetime = Field(default_factory=datetime.utcnow)
    valid_at: Optional[datetime] = Field(
        default=None,
        description="Real-world transition timestamp (e.g., date when supersession/cancellation occurred)"
    )

    @model_validator(mode="after")
    def _no_self_loop(self) -> "FactRelationEdge":
        if self.source_fact_id == self.target_fact_id:
            raise ValueError("FactRelationEdge cannot connect a fact to itself")
        return self


# ==================== Lightweight Lifecycle & Graph Manager ====================


class FactLifecycleGraph(BaseModel):
    """Container & operational engine for bitemporal facts and typed cross-episode edges."""
    facts: Dict[str, BitemporalFactNode] = Field(default_factory=dict)
    fact_relations: Dict[str, FactRelationEdge] = Field(default_factory=dict)

    def add_fact(self, fact: BitemporalFactNode) -> None:
        self.facts[fact.id] = fact

    def apply_typed_relation(self, edge: FactRelationEdge) -> None:
        """
        Insert a typed edge and enforce automatic bitemporal lifecycle side-effects:
        - SUPERSEDES -> target.status = SUPERSEDED, target.bitemporal.invalid_at & expired_at set
        - CORRECTS / CANCELS -> target.status = RETRACTED, target.bitemporal.expired_at set
        - FULFILLS -> target.status = COMPLETED
        - COREFERS -> merge aliases between source & target
        """
        if edge.source_fact_id not in self.facts or edge.target_fact_id not in self.facts:
            raise KeyError("Both source_fact_id and target_fact_id must exist in FactLifecycleGraph.facts")

        src = self.facts[edge.source_fact_id]
        tgt = self.facts[edge.target_fact_id]
        self.fact_relations[edge.id] = edge

        if edge.relation_type == FactRelationType.SUPERSEDES:
            tgt.status = FactStatus.SUPERSEDED
            tgt.superseded_by = src.id
            tgt.bitemporal.expired_at = edge.created_at
            if edge.valid_at is not None:
                tgt.bitemporal.invalid_at = edge.valid_at
            elif src.bitemporal.valid_from is not None:
                tgt.bitemporal.invalid_at = src.bitemporal.valid_from
            src.version = max(src.version, tgt.version + 1)

        elif edge.relation_type in (FactRelationType.CORRECTS, FactRelationType.CANCELS):
            tgt.status = FactStatus.RETRACTED
            tgt.superseded_by = src.id
            tgt.bitemporal.expired_at = edge.created_at

        elif edge.relation_type == FactRelationType.FULFILLS:
            tgt.status = FactStatus.COMPLETED

        elif edge.relation_type == FactRelationType.COREFERS:
            merged_aliases = sorted(set(src.entity_aliases) | set(tgt.entity_aliases))
            src.entity_aliases = merged_aliases
            tgt.entity_aliases = merged_aliases

    def query_facts(
        self,
        seed_fact_ids: List[str],
        mode: str = "current",
        as_of: Optional[datetime] = None,
        expand_1hop: bool = True,
        allowed_expand_types: Optional[Set[FactRelationType]] = None,
    ) -> List[BitemporalFactNode]:
        """
        Read-time bitemporal filter & 1-hop typed-edge expansion:
        - mode='current': filters out SUPERSEDED/RETRACTED facts unless needed as audit context
        - mode='point_in_time': keeps facts valid at `as_of` (real-world axis T)
        - mode='evolution': retains full version chain along SUPERSEDES/CAUSES/ELABORATES/COREFERS/TEMPORAL_OVERLAP
        """
        selected: Set[str] = set(fid for fid in seed_fact_ids if fid in self.facts)

        if expand_1hop:
            expand_types = allowed_expand_types or {
                FactRelationType.COREFERS,
                FactRelationType.ELABORATES,
                FactRelationType.TEMPORAL_OVERLAP,
                FactRelationType.CAUSES,
                FactRelationType.FULFILLS,
            }
            if mode == "evolution":
                expand_types = expand_types | {FactRelationType.SUPERSEDES, FactRelationType.PRECEDES}

            for edge in self.fact_relations.values():
                if edge.relation_type not in expand_types:
                    continue
                if edge.source_fact_id in selected:
                    selected.add(edge.target_fact_id)
                elif edge.target_fact_id in selected:
                    selected.add(edge.source_fact_id)

        out: List[BitemporalFactNode] = []
        for fid in selected:
            f = self.facts[fid]
            if mode == "current":
                if f.status in (FactStatus.SUPERSEDED, FactStatus.RETRACTED):
                    continue
            elif mode == "point_in_time" and as_of is not None:
                if f.status == FactStatus.RETRACTED:
                    continue
                if not f.bitemporal.is_valid_at(as_of):
                    continue
            out.append(f)
        return out


# ==================== Self-Test on Real Baseline Error Cases ====================


def _verify_against_baseline_cases() -> None:
    g = FactLifecycleGraph()

    # 1. Conv6 Q#32 (Point-in-time conflict: Toronto July 11-20 vs Nuuk, Greenland July 21)
    f_toronto = BitemporalFactNode(
        id="fact_toronto",
        content="James departed for Toronto, Canada on July 11, 2022 and planned to return July 20, 2022.",
        episode_ids=["ep_16"],
        topic_id="topic_5f",
        spatial="Toronto, Canada",
        subject_entity="James",
        attribute_slot="location:trip_canada_2022_07",
        status=FactStatus.COMPLETED,
        bitemporal=BitemporalSpan(
            valid_from=datetime(2022, 7, 11),
            valid_until=datetime(2022, 7, 20),
            granularity=TemporalGranularity.INTERVAL,
            source_utterance_time=datetime(2022, 7, 9),
        ),
        source_dia_ids=["D16:9", "D16:13"],
    )
    f_greenland = BitemporalFactNode(
        id="fact_greenland",
        content="James visited Nuuk, Greenland with his sister on July 21, 2022.",
        episode_ids=["ep_17"],
        topic_id="topic_5f",
        spatial="Nuuk, Greenland",
        subject_entity="James",
        attribute_slot="location:trip_greenland_2022_07",
        status=FactStatus.COMPLETED,
        bitemporal=BitemporalSpan(
            valid_from=datetime(2022, 7, 21),
            valid_until=datetime(2022, 7, 22),
            granularity=TemporalGranularity.DAY,
            source_utterance_time=datetime(2022, 7, 22),
        ),
    )
    g.add_fact(f_toronto)
    g.add_fact(f_greenland)
    pit = g.query_facts(["fact_toronto", "fact_greenland"], mode="point_in_time", as_of=datetime(2022, 7, 12))
    assert [f.id for f in pit] == ["fact_toronto"], f"Point-in-time failed: {[f.id for f in pit]}"

    # 2. Conv6 Q#23 (Distinct entity-slot scoping + Supersedes lifecycle)
    f_old_it = BitemporalFactNode(
        id="fact_old_it_job",
        content="John worked at his IT job for three years.",
        episode_ids=["ep_1"],
        subject_entity="John",
        attribute_slot="employment:it_job_3yr",
        status=FactStatus.ACTIVE,
        bitemporal=BitemporalSpan(valid_from=datetime(2019, 8, 1), is_ongoing=True),
    )
    f_dream_job = BitemporalFactNode(
        id="fact_dream_job",
        content="John obtained his dream job and plans to start in July 2022.",
        episode_ids=["ep_13"],
        subject_entity="John",
        attribute_slot="employment:dream_job_2022",
        status=FactStatus.PLANNED,
        bitemporal=BitemporalSpan(
            valid_from=datetime(2022, 7, 1),
            granularity=TemporalGranularity.MONTH,
            source_utterance_time=datetime(2022, 6, 13),
        ),
        source_dia_ids=["D13:5"],
    )
    f_left_it = BitemporalFactNode(
        id="fact_left_it",
        content="On August 6, 2022, John left his 3-year IT job to organize computer game tournaments.",
        episode_ids=["ep_20"],
        subject_entity="John",
        attribute_slot="employment:it_job_3yr",
        status=FactStatus.ACTIVE,
        bitemporal=BitemporalSpan(valid_from=datetime(2022, 8, 6), is_ongoing=True, source_utterance_time=datetime(2022, 8, 6)),
    )
    for f in (f_old_it, f_dream_job, f_left_it):
        g.add_fact(f)
    g.apply_typed_relation(FactRelationEdge(
        id="frel_1",
        source_fact_id="fact_left_it",
        target_fact_id="fact_old_it_job",
        relation_type=FactRelationType.SUPERSEDES,
        source_episode_id="ep_20",
        target_episode_id="ep_1",
        valid_at=datetime(2022, 8, 6),
        rationale="Leaving the 3-year IT job supersedes only `employment:it_job_3yr`, not `employment:dream_job_2022`.",
    ))
    assert g.facts["fact_old_it_job"].status == FactStatus.SUPERSEDED
    assert g.facts["fact_old_it_job"].bitemporal.invalid_at == datetime(2022, 8, 6)
    assert g.facts["fact_dream_job"].status == FactStatus.PLANNED  # Untouched!

    # 3. Conv7 Q#45 & Q#77 (Cross-episode COREFERS & TEMPORAL_OVERLAP 1-hop bridging)
    f_robotics = BitemporalFactNode(
        id="fact_robotics",
        content="Jolene was working on a tough robotics engineering project in February 2023.",
        episode_ids=["ep_3"],
        subject_entity="Jolene",
        attribute_slot="project:engineering_2023",
        entity_aliases=["robotics project"],
    )
    f_solar_done = BitemporalFactNode(
        id="fact_solar_done",
        content="Jolene finished the tough solar-powered vehicle engineering project in May 2023.",
        episode_ids=["ep_13"],
        subject_entity="Jolene",
        attribute_slot="project:engineering_2023",
        entity_aliases=["solar powered vehicle engineering project"],
        status=FactStatus.COMPLETED,
    )
    f_phuket = BitemporalFactNode(
        id="fact_phuket_retreat",
        content="Jolene and her partner traveled to Phuket for a few weeks starting September 2, 2023.",
        episode_ids=["ep_27"],
        spatial="Phuket",
        bitemporal=BitemporalSpan(valid_from=datetime(2023, 9, 2), valid_until=datetime(2023, 9, 23), granularity=TemporalGranularity.INTERVAL),
    )
    f_diving = BitemporalFactNode(
        id="fact_diving",
        content="Jolene tried a scuba diving lesson and found a cool dive spot on September 15, 2023.",
        episode_ids=["ep_29"],
        bitemporal=BitemporalSpan(valid_from=datetime(2023, 9, 15), valid_until=datetime(2023, 9, 15), granularity=TemporalGranularity.DAY),
    )
    for f in (f_robotics, f_solar_done, f_phuket, f_diving):
        g.add_fact(f)
    g.apply_typed_relation(FactRelationEdge(
        id="frel_coref",
        source_fact_id="fact_solar_done",
        target_fact_id="fact_robotics",
        relation_type=FactRelationType.COREFERS,
        source_episode_id="ep_13",
        target_episode_id="ep_3",
        rationale="Same tough engineering project referenced across Feb and June sessions.",
    ))
    g.apply_typed_relation(FactRelationEdge(
        id="frel_overlap",
        source_fact_id="fact_phuket_retreat",
        target_fact_id="fact_diving",
        relation_type=FactRelationType.TEMPORAL_OVERLAP,
        source_episode_id="ep_27",
        target_episode_id="ep_29",
        rationale="Sept 15 diving lesson falls inside the 'few weeks in Phuket' interval (Sept 2-23).",
    ))
    bridged = g.query_facts(["fact_diving"], mode="current", expand_1hop=True)
    assert "fact_phuket_retreat" in {f.id for f in bridged}
    assert len(g.facts["fact_robotics"].entity_aliases) == 2

    print("[OK] All 3 Baseline conflict/bridging scenarios verified cleanly against BitemporalFactNode & FactRelationEdge!")


if __name__ == "__main__":
    _verify_against_baseline_cases()
