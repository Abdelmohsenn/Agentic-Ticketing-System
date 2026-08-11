-- Runs once on first container start, before the app connects.
-- pgvector must be enabled per-database for app/rag/retrieval/pgvector.py to work.
CREATE EXTENSION IF NOT EXISTS vector;
