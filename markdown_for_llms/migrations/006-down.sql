-- 006-down: back to schema 5, only after DOWN_CHECKS[6] (no removed run or source, no pinned run, no user but
-- local, no quota exception, every key of local). The triggers go first: the key is rewritten below.
DROP TRIGGER users_in_use;
DROP TRIGGER users_id_fixed;
DROP TRIGGER gpu_requests_owner_fixed;
DROP TRIGGER gpu_sessions_owner_fixed;
DROP TRIGGER user_settings_owner_fixed;
DROP TRIGGER conversion_presets_owner_fixed;
DROP TRIGGER runs_owner_fixed;
DROP TRIGGER documents_owner_fixed;
DROP TRIGGER gpu_requests_owner_insert;
DROP TRIGGER gpu_sessions_owner_insert;
DROP TRIGGER user_settings_owner_insert;
DROP TRIGGER conversion_presets_owner_insert;
DROP TRIGGER documents_owner_insert;
DROP TRIGGER documents_source_removed;
DROP TRIGGER runs_insert_fresh;
DROP TRIGGER runs_insert_source;
DROP TRIGGER runs_insert_owner;
DROP TRIGGER runs_key_cleared;
DROP TRIGGER runs_removal;
DROP TRIGGER runs_removed_final;
DROP TRIGGER runs_finished_once;
DROP TRIGGER runs_finished;
DROP INDEX runs_expiry;
DROP INDEX runs_history;
-- the keys without their owner, in two steps as in 006 (F3 of MFL053): every key is of local (DOWN_CHECKS[6])
CREATE TEMP TABLE migration_keys (id TEXT PRIMARY KEY, idempotency_key TEXT NOT NULL);
INSERT INTO temp.migration_keys (id, idempotency_key)
    SELECT id, substr(idempotency_key, instr(idempotency_key, ':') + 1) FROM runs WHERE idempotency_key IS NOT NULL;
UPDATE runs SET idempotency_key = NULL WHERE id IN (SELECT id FROM temp.migration_keys);
UPDATE runs SET idempotency_key = (SELECT k.idempotency_key FROM temp.migration_keys k WHERE k.id = runs.id)
    WHERE id IN (SELECT id FROM temp.migration_keys);
DROP TABLE temp.migration_keys;
ALTER TABLE runs DROP COLUMN removed_at;
ALTER TABLE runs DROP COLUMN removed;
ALTER TABLE runs DROP COLUMN finished;
ALTER TABLE runs DROP COLUMN pinned;
ALTER TABLE runs DROP COLUMN route;
ALTER TABLE documents DROP COLUMN source_removed;
DELETE FROM metadata WHERE key IN ('retention_since', 'retention_days');
DROP TABLE users;
PRAGMA user_version = 5;
