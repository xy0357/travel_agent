CREATE TABLE IF NOT EXISTS run_sessions (
    session_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL CHECK (tenant_id = 'local'),
    user_id TEXT NOT NULL,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES run_sessions(session_id),
    tenant_id TEXT NOT NULL CHECK (tenant_id = 'local'),
    user_id TEXT NOT NULL,
    query TEXT NOT NULL,
    model_profile TEXT NOT NULL,
    max_steps INTEGER CHECK (max_steps IS NULL OR max_steps BETWEEN 1 AND 50),
    options_json TEXT,
    replay INTEGER NOT NULL DEFAULT 0 CHECK (replay = 0),
    status TEXT NOT NULL CHECK (status IN
        ('queued', 'running', 'waiting_approval', 'cancelling',
         'finished', 'failed', 'timeout', 'cancelled')),
    idempotency_key TEXT,
    attempts INTEGER NOT NULL DEFAULT 0,
    max_attempts INTEGER NOT NULL CHECK (max_attempts >= 1),
    worker_id TEXT,
    lease_expires_at REAL,
    result_json TEXT,
    error_code TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    UNIQUE (tenant_id, idempotency_key)
);
CREATE INDEX IF NOT EXISTS idx_runs_claim ON runs(status, created_at);
CREATE INDEX IF NOT EXISTS idx_runs_lease ON runs(status, lease_expires_at);

CREATE TABLE IF NOT EXISTS run_events (
    run_id TEXT NOT NULL REFERENCES runs(run_id),
    tenant_id TEXT NOT NULL CHECK (tenant_id = 'local'),
    seq INTEGER NOT NULL,
    event TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at REAL NOT NULL,
    PRIMARY KEY (run_id, seq)
);
