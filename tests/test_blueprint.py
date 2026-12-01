"""Tests for Enterprise GraphRAG + MCP Blueprint."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from graphrag.hybrid_retriever import DocumentChunk, MultiTenantHybridRetriever  # noqa: E402
from graphrag.knowledge_graph import EnterpriseKnowledgeGraph  # noqa: E402
from graphrag.mcp_server import GovernedMCPServer  # noqa: E402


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
