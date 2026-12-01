"""Lightweight Property Knowledge Graph for GraphRAG 2-hop context expansion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Set, Tuple


@dataclass
class Edge:
    source: str
    relation: str
    target: str
    tenant_id: str


class EnterpriseKnowledgeGraph:
    """Tenant-scoped directed property graph for multi-hop entity reasoning."""

    def __init__(self) -> None:
        self._edges: List[Edge] = []
        self._nodes: Dict[str, Dict[str, str]] = {}

    def add_node(self, node_id: str, tenant_id: str, node_type: str, label: str) -> None:
        self._nodes[node_id] = {"tenant_id": tenant_id, "type": node_type, "label": label}

    def add_edge(self, source: str, relation: str, target: str, tenant_id: str) -> None:
        self._edges.append(Edge(source=source, relation=relation, target=target, tenant_id=tenant_id))

    def expand_neighborhood(self, tenant_id: str, seed_ids: List[str], max_hops: int = 2) -> List[Tuple[str, str, str]]:
        visited: Set[str] = set(seed_ids)
        frontier: Set[str] = set(seed_ids)
        triples: List[Tuple[str, str, str]] = []

        for _ in range(max_hops):
            next_frontier: Set[str] = set()
            for e in self._edges:
                if e.tenant_id != tenant_id:
                    continue
                if e.source in frontier:
                    triples.append((e.source, e.relation, e.target))
                    if e.target not in visited:
                        visited.add(e.target)
                        next_frontier.add(e.target)
            frontier = next_frontier
            if not frontier:
                break
        return triples
