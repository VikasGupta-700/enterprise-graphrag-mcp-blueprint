"""End-to-end retrieval & graph-expansion benchmark for Enterprise GraphRAG + MCP."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from graphrag.eval_metrics import mean_reciprocal_rank, precision_at_k, recall_at_k  # noqa: E402
from graphrag.hybrid_retriever import DocumentChunk, MultiTenantHybridRetriever  # noqa: E402
from graphrag.knowledge_graph import EnterpriseKnowledgeGraph  # noqa: E402
from graphrag.mcp_server import GovernedMCPServer  # noqa: E402


def run_benchmark() -> dict:
    retriever = MultiTenantHybridRetriever()
    retriever.add_documents(
        [
            DocumentChunk("doc-iso", "tenant-a", "ISO 42001 AI management system requires human oversight for high-risk underwriting.", ["pol-iso42001"]),
            DocumentChunk("doc-dpdpa", "tenant-a", "DPDPA cross-border data residency requires PII redaction before external LLM inference.", ["pol-dpdpa"]),
            DocumentChunk("doc-arb", "tenant-a", "Architecture Review Board approves GraphRAG schemas and MCP tool permissions.", ["pol-arb"]),
            DocumentChunk("doc-b1", "tenant-b", "Tenant B private actuarial mortality table.", ["sec-b"]),
        ]
    )
    kg = EnterpriseKnowledgeGraph()
    kg.add_edge("pol-iso42001", "REQUIRES_CONTROL", "ctrl-human-oversight", "tenant-a")
    kg.add_edge("pol-dpdpa", "REQUIRES_CONTROL", "ctrl-pii-redaction", "tenant-a")
    kg.add_edge("pol-arb", "OWNED_BY", "role-chief-architect", "tenant-a")

    mcp = GovernedMCPServer(retriever=retriever, graph=kg, max_steps_per_request=5)

    eval_cases = [
        ("ISO 42001 human oversight underwriting", {"doc-iso"}),
        ("DPDPA PII redaction LLM inference", {"doc-dpdpa"}),
        ("Architecture Review Board MCP tool permissions", {"doc-arb"}),
    ]

    ranked_results = []
    p1_scores = []
    r3_scores = []
    for query, relevant in eval_cases:
        res = mcp.invoke("graphrag_search", tenant_id="tenant-a", role="architect", query=query, top_k=3)
        hit_ids = [h["doc_id"] for h in res["hits"]]
        ranked_results.append((hit_ids, relevant))
        p1_scores.append(precision_at_k(hit_ids, relevant, k=1))
        r3_scores.append(recall_at_k(hit_ids, relevant, k=3))

    report = {
        "queries": len(eval_cases),
        "precision_at_1": round(sum(p1_scores) / len(p1_scores), 4),
        "recall_at_3": round(sum(r3_scores) / len(r3_scores), 4),
        "mrr": mean_reciprocal_rank(ranked_results),
        "traces_recorded": len(mcp.traces),
    }
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run_benchmark()
