# MemBannk Cause Gate: semantic cause + A2UI elicitation

## Principle
MemBannk is not a dump. It serves one cause, derived from semantic search over
what is already stored, and it extracts context by asking questions (A2UI)
instead of accepting raw material. Only derived, structured context is kept.

## Concepts
- Cause: a living semantic boundary, not a config file. Represented by a
  centroid embedding over accepted checkpoints + KB chunks, plus a generated
  purpose statement and exemplar topics.
- Admission score: cosine similarity of incoming content to the cause centroid,
  combined with structural checks (topic match, schema completeness, dedup hash,
  secret/PII scan, quotas).
- Elicitation: when admission is ambiguous, the server asks structured
  questions instead of storing. Questions are returned as A2UI payloads so
  capable clients render a form; other clients receive the same questions as
  JSON schema / plain text (MCP elicitation fallback).

## Admission bands
- score >= 0.45 and schema complete: accept, store, update centroid (EMA).
- 0.25 <= score < 0.45, or schema incomplete: elicit. Do not store yet.
- score < 0.25: reject as off-cause, with nearest-cause explanation.
Thresholds are starting points; calibrate on real checkpoints like
RESUME_MATCH_SCORE was.

## Components
1. CauseProfiler
   - build_centroid(): mean embedding of ctx# checkpoint docs + top KB chunks,
     weighted by recency; persisted with version + sample count.
   - purpose_statement(): derived from top topics/terms; shown to agents in
     server instructions so they self-filter before calling.
   - score(text) -> float; explain(text) -> nearest topics + score.
2. AdmissionGate
   - checks in order: secret/PII scan, content-hash dedup, schema completeness,
     topic allowlist derived from existing topics, quotas, relevance score.
   - returns accept | elicit(questions) | reject(reason).
3. Elicitation (A2UI)
   - question sets generated from what is missing: topic confirmation,
     decision made, open questions, next steps, canonical-file selection.
   - payload: A2UI component tree (form, text fields, choice chips, confirm)
     plus a machine-readable JSON schema twin for non-A2UI agents.
   - session: elicitation_id with TTL; answers submitted via submit_context.
4. Storage
   - contexts.db: add cause_id, admission_score, elicitation_id columns.
   - quarantine table for elicited-but-unanswered and rejected items (audit,
     never searchable).
   - audit log table: actor source, action, score, decision.

## MCP surface
- save_context: now gated. Returns saved | elicitation_required(A2UI payload)
  | rejected(reason, nearest topics).
- submit_context(elicitation_id, answers): validates, derives structured
  checkpoint, stores, updates centroid.
- ingest_paths: gated per file; ambiguous files return a selection elicitation
  ("which of these are canonical for this cause?").
- cause_status: purpose statement, centroid version, counts, thresholds,
  recent rejections. Lets agents self-filter.
- resume/search_kb/list_topics: unchanged for readers, cause-filtered.

## Flows
1. Agent saves on-cause, complete checkpoint -> accepted immediately.
2. Agent saves vague summary -> elicitation form -> agent/user answers ->
   derived checkpoint stored. Raw dump never persisted.
3. Agent ingests a folder -> per-file scoring -> canonical selection question
   -> only confirmed, on-cause files indexed (content-hash IDs).
4. Off-cause save -> rejected with explanation + nearest topics, so the agent
   can route it to the right MemBannk instance or drop it.

## Fallbacks
- Clients without A2UI: same questions as MCP elicitation schema, then plain
  text. The gate never depends on rendering.
- Cold start (empty KB): no centroid yet; first N checkpoints define the cause,
  optionally seeded by a purpose statement the owner provides once.
- Centroid drift guard: EMA with small alpha, versioned snapshots, owner can
  pin/reset the cause; sudden drift triggers review, not silent redefinition.

## Security
- Elicitation answers are untrusted input: schema-validate, length-cap,
  secret-scan before storage.
- Read/write scopes per token; elicitation does not grant write access.
- Quarantine is never returned by resume/search.

## Rollout
- Phase 1: cause_status + scoring in observe-only mode (log decisions).
- Phase 2: gate save_context with elicitation; ingest selection questions.
- Phase 3: quotas, compaction of stale checkpoints, cause expiry/archive.
