CREATE DATABASE mlflow_db;
\connect sentinel;
CREATE EXTENSION IF NOT EXISTS vector;
CREATE SCHEMA IF NOT EXISTS rag;
CREATE SCHEMA IF NOT EXISTS audit;
CREATE TABLE IF NOT EXISTS rag.runbook_chunks (
    chunk_id UUID PRIMARY KEY,
    doc_name TEXT NOT NULL,
    section_heading TEXT NOT NULL,
    content TEXT NOT NULL,
    content_tsv TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
    embedding VECTOR(768) NOT NULL,
    metadata JSONB DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_runbook_embedding_hnsw
    ON rag.runbook_chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS idx_runbook_content_tsv
    ON rag.runbook_chunks USING gin (content_tsv);
CREATE TABLE IF NOT EXISTS audit.incident_resolutions (
    incident_id TEXT PRIMARY KEY,
    root_cause_class TEXT NOT NULL,
    diagnosis_summary JSONB NOT NULL,
    remediation_payload JSONB NOT NULL,
    human_decision TEXT NOT NULL,
    total_tokens INT DEFAULT 0,
    latency_ms INT DEFAULT 0,
    created_at TIMESTAMPTZ DEFAULT NOW()
);