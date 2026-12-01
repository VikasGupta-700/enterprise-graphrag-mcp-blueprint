# 🕸️ Enterprise GraphRAG & Governed MCP Blueprint

[![CI](https://github.com/VikasGupta-700/enterprise-graphrag-mcp-blueprint/actions/workflows/ci.yml/badge.svg)](https://github.com/VikasGupta-700/enterprise-graphrag-mcp-blueprint/actions/workflows/ci.yml)

A production-oriented reference architecture for **Multi-Tenant Enterprise GraphRAG** and **Model Context Protocol (MCP)** tool orchestration. Combines **BM25 + TF-IDF Cosine Hybrid Search**, **Reciprocal Rank Fusion (RRF)**, **2-hop Property Knowledge Graph expansion**, **Role-Based Access Control (RBAC)**, **per-request step budgets**, and **OpenTelemetry/Langfuse-compatible trace spans**.

---

## Core Components

![Architecture](docs/architecture.svg)

- `src/graphrag/hybrid_retriever.py` — Tenant-isolated `MultiTenantHybridRetriever` fusing lexical BM25 and dense cosine rankings via RRF (`k=60`).
- `src/graphrag/knowledge_graph.py` — `EnterpriseKnowledgeGraph` supporting tenant-scoped 2-hop neighborhood traversal (`expand_neighborhood`).
- `src/graphrag/mcp_server.py` — `GovernedMCPServer` enforcing role-based tool authorization, step-budget guardrails, and latency trace emission (`TraceSpan`).

---

## Quickstart & Verification

```bash
pip install -r requirements.txt
python -m pytest tests/ -v
```

See [DESIGN.md](DESIGN.md) for Current-State / Target-State / Transition-State Enterprise Architecture, ADRs, and multi-cloud mapping.
