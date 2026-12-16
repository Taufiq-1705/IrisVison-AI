-- =============================================================================
-- IrisVision AI — Application Role & Append-Only Audit Security (D3)
-- =============================================================================
-- Execute as a PostgreSQL superuser / schema owner inside `irisvision_ai_v2`
-- AFTER running `02_schema.sql`.
--
-- Purpose:
--   Creates a least-privilege application role (`iris_app`) for runtime use.
--   Enforces append-only guarantees on `activity_logs` at the privilege layer
--   (SELECT + INSERT only; NO UPDATE/DELETE/TRUNCATE), complementing the
--   `trg_activity_logs_append_only` database trigger.
--
-- IMPORTANT:
--   Replace `'CHANGE_ME_LOCAL_DEV_PASSWORD'` via your local secret manager or
--   environment setup before deploying outside local development.
-- =============================================================================

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'iris_app') THEN
        CREATE ROLE iris_app LOGIN PASSWORD 'CHANGE_ME_LOCAL_DEV_PASSWORD'
            NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT;
    END IF;
END
$$;

REVOKE ALL ON DATABASE irisvision_ai_v2 FROM PUBLIC;
GRANT CONNECT ON DATABASE irisvision_ai_v2 TO iris_app;

REVOKE CREATE ON SCHEMA public FROM PUBLIC;
GRANT USAGE ON SCHEMA public TO iris_app;

-- Revoke any default table access from PUBLIC
REVOKE ALL ON ALL TABLES IN SCHEMA public FROM PUBLIC;

-- Operational clinical tables: standard CRUD for runtime application
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE
    users,
    faskes_profile,
    patients,
    screenings,
    fundus_images,
    ai_results,
    doctor_reviews
TO iris_app;

-- Append-only audit table: ONLY SELECT and INSERT are permitted (no UPDATE/DELETE)
REVOKE ALL ON TABLE activity_logs FROM iris_app;
GRANT SELECT, INSERT ON TABLE activity_logs TO iris_app;
