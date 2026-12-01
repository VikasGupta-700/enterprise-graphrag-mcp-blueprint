"""Governed Model Context Protocol (MCP) tool server & Langfuse-style OpenTelemetry trace emitter."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List

from .hybrid_retriever import MultiTenantHybridRetriever
from .knowledge_graph import EnterpriseKnowledgeGraph


@dataclass
class TraceSpan:
    trace_id: str
    span_name: str
    tenant_id: str
    duration_ms: float
    metadata: Dict[str, Any] = field(default_factory=dict)


class GovernedMCPServer:
    """MCP-style tool dispatcher enforcing tenant RBAC, step budgets, and observability traces."""

    def __init__(
        self,
        retriever: MultiTenantHybridRetriever,
        graph: EnterpriseKnowledgeGraph,
        max_steps_per_request: int = 5,
    ) -> None:
        self.retriever = retriever
        self.graph = graph
        self.max_steps_per_request = max_steps_per_request
        self.traces: List[TraceSpan] = []
        self._tools: Dict[str, tuple[set[str], Callable[..., Any]]] = {
            "graphrag_search": ({"architect", "analyst", "admin"}, self._tool_graphrag_search),
            "graph_expand": ({"architect", "admin"}, self._tool_graph_expand),
        }

    def _tool_graphrag_search(self, tenant_id: str, query: str, top_k: int = 3) -> Dict[str, Any]:
        hits = self.retriever.search(tenant_id=tenant_id, query=query, top_k=top_k)
        seed_entities = [eid for h in hits for eid in h.entity_ids]
        triples = self.graph.expand_neighborhood(tenant_id=tenant_id, seed_ids=seed_entities, max_hops=2)
        return {
            "hits": [{"doc_id": h.doc_id, "score": h.rrf_score, "text": h.text} for h in hits],
            "graph_context": [{"source": s, "relation": r, "target": t} for s, r, t in triples],
        }

    def _tool_graph_expand(self, tenant_id: str, entity_ids: List[str], max_hops: int = 2) -> Dict[str, Any]:
        triples = self.graph.expand_neighborhood(tenant_id=tenant_id, seed_ids=entity_ids, max_hops=max_hops)
        return {"triples": [{"source": s, "relation": r, "target": t} for s, r, t in triples]}

    def invoke(self, tool_name: str, tenant_id: str, role: str, step_index: int = 1, **kwargs: Any) -> Dict[str, Any]:
        if step_index > self.max_steps_per_request:
            raise PermissionError(f"Step budget exceeded ({step_index} > {self.max_steps_per_request})")
        if tool_name not in self._tools:
            raise KeyError(f"Unknown MCP tool: {tool_name}")

        allowed_roles, fn = self._tools[tool_name]
        if role not in allowed_roles:
            raise PermissionError(f"Role '{role}' is not authorized to invoke '{tool_name}'")

        t0 = time.perf_counter()
        result = fn(tenant_id=tenant_id, **kwargs)
        dur = round((time.perf_counter() - t0) * 1000.0, 3)

        self.traces.append(
            TraceSpan(
                trace_id=str(uuid.uuid4()),
                span_name=f"mcp.{tool_name}",
                tenant_id=tenant_id,
                duration_ms=dur,
                metadata={"role": role, "step": step_index},
            )
        )
        return result
