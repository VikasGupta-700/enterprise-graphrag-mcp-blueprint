"""Tests for Enterprise GraphRAG + MCP Blueprint."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from graphrag.eval_metrics import mean_reciprocal_rank, precision_at_k, recall_at_k  # noqa: E402
from graphrag.hybrid_retriever import DocumentChunk, MultiTenantHybridRetriever  # noqa: E402
from graphrag.knowledge_graph import EnterpriseKnowledgeGraph  # noqa: E402
from graphrag.mcp_server import GovernedMCPServer  # noqa: E402
from graphrag.telemetry import export_traces_jsonl  # noqa: E402


def _build_fixture() -> GovernedMCPServer:
    retriever = MultiTenantHybridRetriever()
    retriever.add_documents(
        [
            DocumentChunk("doc-1", "tenant-a", "ISO 42001 AI governance policy requires human oversight for high-risk underwriting.", ["pol-iso42001"]),
            DocumentChunk("doc-2", "tenant-b", "Tenant B confidential claims pricing formula.", ["sec-b"]),
        ]
    )
    kg = EnterpriseKnowledgeGraph()
    kg.add_edge("pol-iso42001", "REQUIRES_CONTROL", "ctrl-arb-review", "tenant-a")
    kg.add_edge("ctrl-arb-review", "OWNED_BY", "role-chief-architect", "tenant-a")
    return GovernedMCPServer(retriever=retriever, graph=kg, max_steps_per_request=3)


def test_tenant_isolation_and_graph_expansion() -> None:
    mcp = _build_fixture()
    res = mcp.invoke("graphrag_search", tenant_id="tenant-a", role="architect", query="ISO 42001 underwriting")
    assert len(res["hits"]) == 1
    assert res["hits"][0]["doc_id"] == "doc-1"
    assert len(res["graph_context"]) == 2
    assert len(mcp.traces) == 1


def test_rbac_and_step_budget_enforcement() -> None:
    mcp = _build_fixture()
    with pytest.raises(PermissionError):
        mcp.invoke("graph_expand", tenant_id="tenant-a", role="analyst", entity_ids=["pol-iso42001"])
    with pytest.raises(PermissionError):
        mcp.invoke("graphrag_search", tenant_id="tenant-a", role="architect", step_index=4, query="ISO")


def test_trace_jsonl_export(tmp_path: Path) -> None:
    mcp = _build_fixture()
    mcp.invoke("graphrag_search", tenant_id="tenant-a", role="architect", query="ISO 42001")
    out = tmp_path / "traces.jsonl"
    written = export_traces_jsonl(mcp.traces, out)
    assert written == 1
    content = out.read_text(encoding="utf-8")
    assert "langfuse-otel-v1" in content
    assert "mcp.graphrag_search" in content


def test_retrieval_eval_metrics() -> None:
    retrieved = ["doc-2", "doc-1", "doc-3"]
    relevant = {"doc-1", "doc-4"}
    assert precision_at_k(retrieved, relevant, k=2) == 0.5
    assert recall_at_k(retrieved, relevant, k=2) == 0.5
    assert mean_reciprocal_rank([(retrieved, relevant), (["doc-1"], {"doc-1"})]) == 0.75


def test_end_to_end_benchmark_metrics() -> None:
    sys.path.insert(0, str(ROOT / "eval"))
    from run_benchmark import run_benchmark  # noqa: E402

    report = run_benchmark()
    assert report["precision_at_1"] == 1.0
    assert report["recall_at_3"] == 1.0
    assert report["mrr"] == 1.0
    assert report["traces_recorded"] == 3
