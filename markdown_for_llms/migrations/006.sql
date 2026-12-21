-- 006: the users of the archive and their quota exception; pinned, finished and removed conversions; the
-- effective route of a run; the idempotency key scoped by its owner (MFL053). The owner of every row is a user
-- and never changes; a removed run is final and frees its key; a source is removed once, after every run of its
-- document; no new run starts on a removed source.
CREATE TABLE users (
    id TEXT PRIMARY KEY CHECK (length(id) BETWEEN 1 AND 64 AND instr(id, ':') = 0),
    storage_mib INTEGER CHECK (storage_mib IS NULL
                               OR (typeof(storage_mib) = 'integer' AND storage_mib BETWEEN 1 AND 2147483647)),
    created REAL NOT NULL, updated REAL NOT NULL
);
INSERT INTO users (id, storage_mib, created, updated)
    SELECT owner, NULL, (julianday('now') - 2440587.5) * 86400.0, (julianday('now') - 2440587.5) * 86400.0 FROM (
        SELECT 'local' AS owner UNION SELECT owner FROM documents UNION SELECT owner FROM runs
        UNION SELECT owner FROM conversion_presets UNION SELECT owner FROM user_settings
        UNION SELECT owner FROM gpu_sessions UNION SELECT owner FROM gpu_requests);
-- read as a number by the worker, never compared in SQL (E6): a TEXT is greater than every number in SQLite
INSERT INTO metadata (key, value) VALUES ('retention_since', printf('%.3f', (julianday('now') - 2440587.5) * 86400.0));
ALTER TABLE documents ADD COLUMN source_removed REAL;
ALTER TABLE runs ADD COLUMN route TEXT;
ALTER TABLE runs ADD COLUMN pinned INTEGER NOT NULL DEFAULT 0 CHECK (pinned IN (0, 1));
ALTER TABLE runs ADD COLUMN finished REAL;
ALTER TABLE runs ADD COLUMN removed TEXT CHECK (removed IN ('expired', 'deleted'));
ALTER TABLE runs ADD COLUMN removed_at REAL;
UPDATE runs SET finished = updated WHERE state IN ('completed', 'failed', 'interrupted', 'cancelled');
-- the keys scoped by their owner (E12), in two steps through a table of this transaction: one UPDATE of the UNIQUE
-- column collides when a raw key is the scoped form of another one (`x` and `local:x`, F3 of MFL053)
CREATE TEMP TABLE migration_keys (id TEXT PRIMARY KEY, idempotency_key TEXT NOT NULL);
INSERT INTO temp.migration_keys (id, idempotency_key)
    SELECT id, owner || ':' || idempotency_key FROM runs WHERE idempotency_key IS NOT NULL;
UPDATE runs SET idempotency_key = NULL WHERE id IN (SELECT id FROM temp.migration_keys);
UPDATE runs SET idempotency_key = (SELECT k.idempotency_key FROM temp.migration_keys k WHERE k.id = runs.id)
    WHERE id IN (SELECT id FROM temp.migration_keys);
DROP TABLE temp.migration_keys;
-- the converter that ran (manifest), else the one asked, else the default of the matrix of this version for
-- the extension of the source (pinned to routes.MATRIX by a unit test)
UPDATE runs SET route = COALESCE(
    CASE WHEN json_valid(manifest) THEN json_extract(manifest, '$.runtime.converter') END,
    CASE WHEN json_valid(options) THEN json_extract(options, '$.route') END,
    (SELECT CASE lower(substr(d.source_path, instr(d.source_path, '.') + 1))
                WHEN 'pdf' THEN 'marker' WHEN 'png' THEN 'marker' WHEN 'jpg' THEN 'marker' WHEN 'jpeg' THEN 'marker'
                WHEN 'tif' THEN 'marker' WHEN 'tiff' THEN 'marker' WHEN 'djvu' THEN 'marker' WHEN 'djv' THEN 'marker'
                WHEN 'txt' THEN 'text'
                WHEN 'docx' THEN 'pandoc' WHEN 'xlsx' THEN 'pandoc' WHEN 'pptx' THEN 'pandoc' WHEN 'odt' THEN 'pandoc'
                WHEN 'ods' THEN 'pandoc' WHEN 'epub' THEN 'pandoc' WHEN 'doc' THEN 'pandoc' WHEN 'rtf' THEN 'pandoc'
                WHEN 'html' THEN 'pandoc' WHEN 'htm' THEN 'pandoc' END
     FROM documents d WHERE d.id = runs.document_id));
CREATE INDEX runs_history ON runs(owner, created DESC, id DESC);
CREATE INDEX runs_expiry ON runs(finished) WHERE removed IS NULL AND pinned = 0;
-- the end of a run, written once, when it becomes terminal
CREATE TRIGGER runs_finished AFTER UPDATE OF state ON runs
WHEN NEW.state IN ('completed', 'failed', 'interrupted', 'cancelled') AND NEW.finished IS NULL
BEGIN UPDATE runs SET finished = NEW.updated WHERE id = NEW.id; END;
CREATE TRIGGER runs_finished_once BEFORE UPDATE OF finished ON runs
WHEN OLD.finished IS NOT NULL OR NEW.finished IS NULL
     OR NEW.state NOT IN ('completed', 'failed', 'interrupted', 'cancelled')
BEGIN SELECT RAISE(ABORT, 'finished is written once, when the run ends'); END;
-- a removed run is final: no column changes after it (state, bundle, finished, pinned, gpu, error...)
CREATE TRIGGER runs_removed_final BEFORE UPDATE ON runs
WHEN OLD.removed IS NOT NULL
BEGIN SELECT RAISE(ABORT, 'a removed run does not change'); END;
CREATE TRIGGER runs_removal BEFORE UPDATE OF removed, removed_at ON runs
WHEN (NEW.removed IS NULL) != (NEW.removed_at IS NULL)
     OR (NEW.removed IS NOT NULL
         AND (OLD.state NOT IN ('completed', 'failed', 'interrupted', 'cancelled') OR NEW.state IS NOT OLD.state
              OR OLD.pinned = 1 OR NEW.pinned = 1 OR NEW.idempotency_key IS NOT NULL))
BEGIN SELECT RAISE(ABORT, 'only a terminal run that is not pinned is removed, with its time and without its key'); END;
CREATE TRIGGER runs_key_cleared BEFORE UPDATE OF idempotency_key ON runs
WHEN NEW.idempotency_key IS NOT NULL
BEGIN SELECT RAISE(ABORT, 'an idempotency key is only cleared'); END;
-- a new run: queued, with its route, a key of its owner, the owner of its document, on a source that is kept
CREATE TRIGGER runs_insert_owner BEFORE INSERT ON runs
WHEN NEW.owner IS NOT (SELECT owner FROM documents WHERE id = NEW.document_id)
     OR NOT EXISTS (SELECT 1 FROM users WHERE id = NEW.owner)
     OR (NEW.idempotency_key IS NOT NULL AND substr(NEW.idempotency_key, 1, length(NEW.owner) + 1) IS NOT NEW.owner || ':')
BEGIN SELECT RAISE(ABORT, 'a run has the owner of its document, a user, and a key of that owner'); END;
CREATE TRIGGER runs_insert_source BEFORE INSERT ON runs
WHEN (SELECT source_removed FROM documents WHERE id = NEW.document_id) IS NOT NULL
BEGIN SELECT RAISE(ABORT, 'no new run on a removed source'); END;
CREATE TRIGGER runs_insert_fresh BEFORE INSERT ON runs
WHEN NEW.state IS NOT 'queued' OR NEW.route IS NULL OR NEW.finished IS NOT NULL OR NEW.removed IS NOT NULL
     OR NEW.removed_at IS NOT NULL
BEGIN SELECT RAISE(ABORT, 'a new run is queued, with its route, neither finished nor removed'); END;
CREATE TRIGGER documents_source_removed BEFORE UPDATE OF source_removed ON documents
WHEN OLD.source_removed IS NOT NULL OR NEW.source_removed IS NULL
     OR EXISTS (SELECT 1 FROM runs WHERE document_id = NEW.id AND removed IS NULL)
BEGIN SELECT RAISE(ABORT, 'a source is removed once, after every run of its document'); END;
-- owner -> users: a user on insert, never changed afterwards (the run of a document keeps its owner)
CREATE TRIGGER documents_owner_insert BEFORE INSERT ON documents
WHEN NOT EXISTS (SELECT 1 FROM users WHERE id = NEW.owner)
BEGIN SELECT RAISE(ABORT, 'unknown owner'); END;
CREATE TRIGGER conversion_presets_owner_insert BEFORE INSERT ON conversion_presets
WHEN NOT EXISTS (SELECT 1 FROM users WHERE id = NEW.owner)
BEGIN SELECT RAISE(ABORT, 'unknown owner'); END;
CREATE TRIGGER user_settings_owner_insert BEFORE INSERT ON user_settings
WHEN NOT EXISTS (SELECT 1 FROM users WHERE id = NEW.owner)
BEGIN SELECT RAISE(ABORT, 'unknown owner'); END;
CREATE TRIGGER gpu_sessions_owner_insert BEFORE INSERT ON gpu_sessions
WHEN NOT EXISTS (SELECT 1 FROM users WHERE id = NEW.owner)
BEGIN SELECT RAISE(ABORT, 'unknown owner'); END;
CREATE TRIGGER gpu_requests_owner_insert BEFORE INSERT ON gpu_requests
WHEN NOT EXISTS (SELECT 1 FROM users WHERE id = NEW.owner)
BEGIN SELECT RAISE(ABORT, 'unknown owner'); END;
CREATE TRIGGER documents_owner_fixed BEFORE UPDATE OF owner ON documents
WHEN NEW.owner IS NOT OLD.owner
BEGIN SELECT RAISE(ABORT, 'the owner of a row does not change'); END;
CREATE TRIGGER runs_owner_fixed BEFORE UPDATE OF owner ON runs
WHEN NEW.owner IS NOT OLD.owner
BEGIN SELECT RAISE(ABORT, 'the owner of a row does not change'); END;
CREATE TRIGGER conversion_presets_owner_fixed BEFORE UPDATE OF owner ON conversion_presets
WHEN NEW.owner IS NOT OLD.owner
BEGIN SELECT RAISE(ABORT, 'the owner of a row does not change'); END;
CREATE TRIGGER user_settings_owner_fixed BEFORE UPDATE OF owner ON user_settings
WHEN NEW.owner IS NOT OLD.owner
BEGIN SELECT RAISE(ABORT, 'the owner of a row does not change'); END;
CREATE TRIGGER gpu_sessions_owner_fixed BEFORE UPDATE OF owner ON gpu_sessions
WHEN NEW.owner IS NOT OLD.owner
BEGIN SELECT RAISE(ABORT, 'the owner of a row does not change'); END;
CREATE TRIGGER gpu_requests_owner_fixed BEFORE UPDATE OF owner ON gpu_requests
WHEN NEW.owner IS NOT OLD.owner
BEGIN SELECT RAISE(ABORT, 'the owner of a row does not change'); END;
CREATE TRIGGER users_id_fixed BEFORE UPDATE OF id ON users
BEGIN SELECT RAISE(ABORT, 'the id of a user does not change'); END;
CREATE TRIGGER users_in_use BEFORE DELETE ON users
WHEN EXISTS (SELECT 1 FROM documents WHERE owner = OLD.id) OR EXISTS (SELECT 1 FROM runs WHERE owner = OLD.id)
     OR EXISTS (SELECT 1 FROM conversion_presets WHERE owner = OLD.id)
     OR EXISTS (SELECT 1 FROM user_settings WHERE owner = OLD.id)
     OR EXISTS (SELECT 1 FROM gpu_sessions WHERE owner = OLD.id) OR EXISTS (SELECT 1 FROM gpu_requests WHERE owner = OLD.id)
BEGIN SELECT RAISE(ABORT, 'a user with data is not removed'); END;
PRAGMA user_version = 6;
