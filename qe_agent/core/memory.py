"""
QEMemoryStore — persistent storage for QE workflows.

Two backends:
  1. PostgreSQL (via SQLAlchemy) — structured test plans, results, solutions.
  2. Milvus (via pymilvus)       — vector store for test patterns and historical defects.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Optional

from qe_agent.config.settings import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()


# ── PostgreSQL memory ─────────────────────────────────────────────────────────

class PostgresMemory:
    """
    Stores SubtaskSolutions and workflow runs in PostgreSQL.
    Uses synchronous SQLAlchemy for simplicity (can be upgraded to async).
    """

    def __init__(self) -> None:
        from sqlalchemy import create_engine
        from sqlalchemy.orm import sessionmaker
        from qe_agent.db.models import Base

        self._engine = create_engine(settings.sync_database_url)
        Base.metadata.create_all(self._engine)
        self._Session = sessionmaker(bind=self._engine)

    def save_solution(self, ticket_id: str, solution_key: str, solution: Any) -> None:
        """Persist a SubtaskSolution to the database."""
        from qe_agent.db.models import SubtaskSolutionRecord

        with self._Session() as session:
            record = SubtaskSolutionRecord(
                ticket_id=ticket_id,
                subtask_name=solution.subtask_name,
                solution_key=solution_key,
                artifact=solution.artifact,
                summary=solution.summary,
                key_decisions=json.dumps(solution.key_decisions),
                clarifications=json.dumps(solution.clarifications_requested),
                dialogue_turns=solution.dialogue_turns,
                dialogue_history=json.dumps(solution.dialogue_history),
                consensus_reached=solution.consensus_reached,
            )
            session.add(record)
            session.commit()
            logger.debug("Saved solution %s for ticket %s", solution_key, ticket_id)

    def save_execution_results(self, ticket_id: str, results: dict) -> None:
        """Persist execution results."""
        from qe_agent.db.models import ExecutionResultRecord

        with self._Session() as session:
            record = ExecutionResultRecord(
                ticket_id=ticket_id,
                run_id=results.get("run_id", ""),
                total=results.get("total", 0),
                passed=results.get("passed", 0),
                failed=results.get("failed", 0),
                skipped=results.get("skipped", 0),
                failed_tests=json.dumps(results.get("failed_tests", [])),
            )
            session.add(record)
            session.commit()

    def load_solutions(self, ticket_id: str) -> dict[str, Any]:
        """Load all solutions for a ticket (for resuming interrupted runs)."""
        from qe_agent.db.models import SubtaskSolutionRecord

        with self._Session() as session:
            records = (
                session.query(SubtaskSolutionRecord)
                .filter_by(ticket_id=ticket_id)
                .all()
            )
            return {r.solution_key: r for r in records}


# ── Milvus vector memory ──────────────────────────────────────────────────────

class MilvusMemory:
    """
    Stores and retrieves test patterns and historical defects from Milvus.
    Used by milvus_pattern_search tool during Phase 2 generation.
    """

    EMBEDDING_DIM = 1536  # OpenAI text-embedding-3-small / Anthropic voyager-3

    def __init__(self) -> None:
        self._connected = False
        self._client = None

    def _connect(self) -> None:
        if self._connected:
            return
        try:
            from pymilvus import connections
            connections.connect(
                alias="default",
                host=settings.milvus_host,
                port=settings.milvus_port,
            )
            self._connected = True
            logger.info("Connected to Milvus at %s:%s", settings.milvus_host, settings.milvus_port)
        except Exception as exc:
            logger.warning("Milvus connection failed: %s. Pattern search will be disabled.", exc)

    def search_test_patterns(
        self,
        query_embedding: list[float],
        tech_stack: str,
        top_k: int = 5,
    ) -> list[dict]:
        """
        Search for similar test patterns from historical test suites.

        Returns:
            List of matching pattern dicts with 'code', 'description', 'score'.
        """
        self._connect()
        if not self._connected:
            return []

        try:
            from pymilvus import Collection

            collection = Collection(settings.milvus_collection_test_patterns)
            collection.load()

            results = collection.search(
                data=[query_embedding],
                anns_field="embedding",
                param={"metric_type": "COSINE", "params": {"ef": 64}},
                limit=top_k,
                expr=f'tech_stack == "{tech_stack}"',
                output_fields=["code", "description", "tech_stack", "source"],
            )

            patterns = []
            for hit in results[0]:
                patterns.append({
                    "code": hit.entity.get("code"),
                    "description": hit.entity.get("description"),
                    "tech_stack": hit.entity.get("tech_stack"),
                    "source": hit.entity.get("source"),
                    "score": hit.score,
                })
            return patterns

        except Exception as exc:
            logger.error("Milvus pattern search failed: %s", exc)
            return []

    def search_historical_defects(
        self,
        query_embedding: list[float],
        top_k: int = 5,
    ) -> list[dict]:
        """Retrieve similar historical defects to aid failure analysis."""
        self._connect()
        if not self._connected:
            return []

        try:
            from pymilvus import Collection

            collection = Collection(settings.milvus_collection_defects)
            collection.load()

            results = collection.search(
                data=[query_embedding],
                anns_field="embedding",
                param={"metric_type": "COSINE", "params": {"ef": 64}},
                limit=top_k,
                output_fields=["summary", "root_cause", "resolution", "jira_id"],
            )

            defects = []
            for hit in results[0]:
                defects.append({
                    "summary": hit.entity.get("summary"),
                    "root_cause": hit.entity.get("root_cause"),
                    "resolution": hit.entity.get("resolution"),
                    "jira_id": hit.entity.get("jira_id"),
                    "score": hit.score,
                })
            return defects

        except Exception as exc:
            logger.error("Milvus defect search failed: %s", exc)
            return []

    def upsert_test_pattern(self, pattern: dict) -> None:
        """Store a newly generated test pattern for future retrieval."""
        # Implementation: embed pattern['code'], insert into Milvus collection
        pass


# ── Combined store ────────────────────────────────────────────────────────────

class QEMemoryStore:
    """Facade combining PostgreSQL and Milvus memory backends."""

    def __init__(self) -> None:
        self.postgres = PostgresMemory()
        self.milvus = MilvusMemory()

    def save_solution(self, ticket_id: str, solution_key: str, solution: Any) -> None:
        self.postgres.save_solution(ticket_id, solution_key, solution)

    def save_execution_results(self, ticket_id: str, results: dict) -> None:
        self.postgres.save_execution_results(ticket_id, results)

    def search_patterns(self, query: str, tech_stack: str) -> list[dict]:
        """Embed query and search Milvus for similar patterns."""
        embedding = self._embed(query)
        return self.milvus.search_test_patterns(embedding, tech_stack)

    def search_defects(self, query: str) -> list[dict]:
        embedding = self._embed(query)
        return self.milvus.search_historical_defects(embedding)

    def _embed(self, text: str) -> list[float]:
        """Produce a vector embedding for the given text. Falls back to zeros on error."""
        try:
            from langchain_openai import OpenAIEmbeddings
            embedder = OpenAIEmbeddings(model="text-embedding-3-small")
            return embedder.embed_query(text)
        except Exception as exc:
            logger.warning("Embedding failed: %s. Returning zero vector.", exc)
            return [0.0] * MilvusMemory.EMBEDDING_DIM
