# Enterprise Architecture Specification (`DESIGN.md`)

## 1. Current -> Transition -> Target State Architecture
- **Current State:** Siloed keyword search + unauthenticated internal scripts + ad-hoc LLM prompts without tenant isolation or cost controls.
- **Transition State:** Introduce `GovernedMCPServer` as an RBAC & step-budget facade over existing REST/DB endpoints; deploy `MultiTenantHybridRetriever` with strict `tenant_id` filtering.
- **Target State:** Unified GraphRAG (Vector DB + Neo4j/Neptune Property Graph) with Langfuse/Grafana LLMOps observability and automated Architecture Review Board (ARB) policy gates.

## 2. Architecture Decision Records
- **ADR-001 (Tenant Isolation at Retrieval Boundary):** Every chunk and graph edge carries an immutable `tenant_id` predicate enforced before RRF scoring, eliminating cross-tenant context leakage.
- **ADR-002 (Bounded Agent Loops):** `GovernedMCPServer` enforces `max_steps_per_request` at the tool boundary so runaway agent loops fail fast with `PermissionError`.
