-- ============================================================================
-- D2A (Domain-to-Agent) AI Platform — PostgreSQL / Supabase Schema
-- ============================================================================

CREATE EXTENSION IF NOT EXISTS "pgcrypto";

-- Trigger helper to keep updated_at current on row modifications
CREATE OR REPLACE FUNCTION set_updated_at()
RETURNS TRIGGER
LANGUAGE plpgsql
SET search_path = ''
AS $$
BEGIN
    NEW.updated_at = now();
    RETURN NEW;
END;
$$;

-- ----------------------------------------------------------------------------
-- 1. agents
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS agents (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name                TEXT NOT NULL,
    domain              TEXT NOT NULL,
    problem_description TEXT NOT NULL,
    status              TEXT NOT NULL DEFAULT 'draft'
                        CHECK (status IN ('draft', 'active', 'archived')),
    active_version_id   UUID,
    approved_version_id UUID,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);

DROP TRIGGER IF EXISTS trg_agents_updated_at ON agents;
CREATE TRIGGER trg_agents_updated_at
    BEFORE UPDATE ON agents
    FOR EACH ROW
    EXECUTE FUNCTION set_updated_at();

CREATE INDEX IF NOT EXISTS idx_agents_domain ON agents (domain);
CREATE INDEX IF NOT EXISTS idx_agents_created_at ON agents (created_at DESC);

-- ----------------------------------------------------------------------------
-- 2. agent_versions
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS agent_versions (
    id                   UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    agent_id             UUID NOT NULL REFERENCES agents (id) ON DELETE CASCADE,
    version_number       INTEGER NOT NULL CHECK (version_number >= 1),
    parent_version_id    UUID REFERENCES agent_versions (id) ON DELETE SET NULL,
    agent_spec           JSONB NOT NULL,
    domain_understanding JSONB NOT NULL DEFAULT '{}'::jsonb,
    change_summary       TEXT NOT NULL DEFAULT '',
    status               TEXT NOT NULL DEFAULT 'draft'
                         CHECK (status IN ('draft', 'tested', 'approved', 'superseded')),
    execution_mode       TEXT NOT NULL DEFAULT 'deterministic_dev',
    created_at           TIMESTAMPTZ NOT NULL DEFAULT now(),
    approved_at          TIMESTAMPTZ,
    CONSTRAINT uq_agent_versions_agent_number UNIQUE (agent_id, version_number)
);

CREATE INDEX IF NOT EXISTS idx_agent_versions_agent_id ON agent_versions (agent_id);
CREATE INDEX IF NOT EXISTS idx_agent_versions_parent_id ON agent_versions (parent_version_id);
CREATE INDEX IF NOT EXISTS idx_agent_versions_status ON agent_versions (status);

-- Circular FK links from agents -> agent_versions (idempotent)
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint WHERE conname = 'fk_agents_active_version'
    ) THEN
        ALTER TABLE agents
            ADD CONSTRAINT fk_agents_active_version
            FOREIGN KEY (active_version_id) REFERENCES agent_versions (id) ON DELETE SET NULL;
    END IF;
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint WHERE conname = 'fk_agents_approved_version'
    ) THEN
        ALTER TABLE agents
            ADD CONSTRAINT fk_agents_approved_version
            FOREIGN KEY (approved_version_id) REFERENCES agent_versions (id) ON DELETE SET NULL;
    END IF;
END $$;

CREATE INDEX IF NOT EXISTS idx_agents_active_version_id ON agents (active_version_id);
CREATE INDEX IF NOT EXISTS idx_agents_approved_version_id ON agents (approved_version_id);

-- ----------------------------------------------------------------------------
-- 3. evaluation_criteria
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS evaluation_criteria (
    id               UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    agent_version_id UUID NOT NULL REFERENCES agent_versions (id) ON DELETE CASCADE,
    name             TEXT NOT NULL,
    criterion_type   TEXT NOT NULL
                     CHECK (criterion_type IN (
                         'tool_used',
                         'evidence_cited',
                         'uncertainty_flagged',
                         'schema_valid',
                         'prediction_accuracy',
                         'explanation_quality',
                         'custom'
                     )),
    description      TEXT NOT NULL,
    required         BOOLEAN NOT NULL DEFAULT true,
    weight           NUMERIC(5, 2) NOT NULL DEFAULT 1.00 CHECK (weight >= 0),
    config           JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_eval_criteria_version_id ON evaluation_criteria (agent_version_id);

-- ----------------------------------------------------------------------------
-- 4. execution_runs
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS execution_runs (
    id                 UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    agent_id           UUID NOT NULL REFERENCES agents (id) ON DELETE CASCADE,
    agent_version_id   UUID NOT NULL REFERENCES agent_versions (id) ON DELETE CASCADE,
    run_type           TEXT NOT NULL DEFAULT 'benchmark'
                       CHECK (run_type IN ('benchmark', 'optimization_eval', 'smoke')),
    dataset_name       TEXT NOT NULL,
    dataset_case_count INTEGER NOT NULL CHECK (dataset_case_count >= 0),
    status             TEXT NOT NULL DEFAULT 'pending'
                       CHECK (status IN ('pending', 'running', 'completed', 'failed')),
    metrics            JSONB NOT NULL DEFAULT '{}'::jsonb,
    trace_logs         JSONB NOT NULL DEFAULT '[]'::jsonb,
    execution_mode     TEXT NOT NULL DEFAULT 'deterministic_dev',
    started_at         TIMESTAMPTZ,
    completed_at       TIMESTAMPTZ,
    duration_ms        DOUBLE PRECISION,
    error_message      TEXT,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_execution_runs_agent_id ON execution_runs (agent_id);
CREATE INDEX IF NOT EXISTS idx_execution_runs_version_created ON execution_runs (agent_version_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_execution_runs_status ON execution_runs (status);

-- ----------------------------------------------------------------------------
-- 5. execution_traces
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS execution_traces (
    id                       UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    run_id                   UUID NOT NULL REFERENCES execution_runs (id) ON DELETE CASCADE,
    case_id                  TEXT NOT NULL,
    location_id              TEXT NOT NULL,
    ground_truth             BOOLEAN NOT NULL,
    predicted_label          BOOLEAN,
    outcome                  TEXT NOT NULL
                             CHECK (outcome IN ('TP', 'TN', 'FP', 'FN', 'ERROR')),
    input_summary            JSONB NOT NULL,
    tools_invoked            JSONB NOT NULL DEFAULT '[]'::jsonb,
    tool_outputs             JSONB NOT NULL DEFAULT '{}'::jsonb,
    evidence_report          JSONB NOT NULL DEFAULT '{}'::jsonb,
    missing_data_flags       JSONB NOT NULL DEFAULT '[]'::jsonb,
    criterion_results        JSONB NOT NULL DEFAULT '[]'::jsonb,
    all_criteria_passed      BOOLEAN NOT NULL DEFAULT false,
    has_missing_evidence     BOOLEAN NOT NULL DEFAULT false,
    unsupported_claims_count INTEGER NOT NULL DEFAULT 0 CHECK (unsupported_claims_count >= 0),
    latency_ms               DOUBLE PRECISION NOT NULL DEFAULT 0 CHECK (latency_ms >= 0),
    error_message            TEXT,
    created_at               TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT uq_execution_traces_run_case UNIQUE (run_id, case_id)
);

CREATE INDEX IF NOT EXISTS idx_execution_traces_run_id ON execution_traces (run_id);
CREATE INDEX IF NOT EXISTS idx_execution_traces_run_outcome ON execution_traces (run_id, outcome);

-- ----------------------------------------------------------------------------
-- 6. feedback_events
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS feedback_events (
    id                   UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    agent_id             UUID NOT NULL REFERENCES agents (id) ON DELETE CASCADE,
    source_version_id    UUID NOT NULL REFERENCES agent_versions (id) ON DELETE CASCADE,
    generated_version_id UUID REFERENCES agent_versions (id) ON DELETE SET NULL,
    feedback_text        TEXT NOT NULL,
    diagnosis            JSONB NOT NULL DEFAULT '{}'::jsonb,
    proposed_changes     JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at           TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_feedback_events_agent_id ON feedback_events (agent_id);
CREATE INDEX IF NOT EXISTS idx_feedback_events_source_version ON feedback_events (source_version_id);
CREATE INDEX IF NOT EXISTS idx_feedback_events_generated_version ON feedback_events (generated_version_id);

-- ----------------------------------------------------------------------------
-- Supabase Security Hardening: enable RLS on exposed public schema tables.
-- FastAPI connects via the postgres owner role (BYPASSRLS). No public anon/
-- authenticated policies are granted so the browser cannot access tables
-- directly via Supabase Data API.
-- ----------------------------------------------------------------------------
ALTER TABLE agents ENABLE ROW LEVEL SECURITY;
ALTER TABLE agent_versions ENABLE ROW LEVEL SECURITY;
ALTER TABLE evaluation_criteria ENABLE ROW LEVEL SECURITY;
ALTER TABLE execution_runs ENABLE ROW LEVEL SECURITY;
ALTER TABLE execution_traces ENABLE ROW LEVEL SECURITY;
ALTER TABLE feedback_events ENABLE ROW LEVEL SECURITY;
