"""Schema 6 of the archive (MFL053 tranche B, plan r2 §6 and App. B, errata r2 F3 and F6): the users of the archive and
their quota exception, pinned, finished and removed conversions, the effective route of a run and the idempotency key
scoped by its owner, with the return to schema 5.

On an archive of schema 5 built here from the migrations 001-005 (never the archive of a user):
1. a new archive is born at schema 6 with the catalog of 001-006;
2. an archive of schema 5 goes to 6 with the catalog of a new one, its rows unchanged in the columns of 5 and
   identity.json byte for byte; `users` holds `local` and every owner; `finished`, `route` and the keys as App. B.4;
3. concurrent openers upgrade once, and an interrupted upgrade is completed by the next opening;
4. the triggers (E8), each with its message;
5. E12 (a key per owner, freed by a removal) and E6 (`retention_since` read as a number; the plans of the two queries);
6. back to 5: each refusal of `DOWN_CHECKS[6]` changes nothing; then the catalog of 001-005, the rows of before, no
   trigger of 6; two steps from 6 to 4;
7. the targets of the return: 3 to 5, never 2.
F3: the keys `x` and `local:x`, in both orders of the rows, up and back. F6: the service inserts a run with its route
and a key of its owner, finds a replay by that key and shows the route.
"""
from concurrent.futures import ThreadPoolExecutor
import io
import json
import os
from pathlib import Path
import sqlite3
import sys
import threading
import unittest
from unittest.mock import patch
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_migration_004 import Base, CURRENT, fresh, sql  # noqa: E402
from test_formats_product import SAMPLES  # noqa: E402

from markdown_for_llms import storage  # noqa: E402
from markdown_for_llms.engine import routes  # noqa: E402
from markdown_for_llms.services import Service  # noqa: E402
from markdown_for_llms.storage import Storage, StorageError  # noqa: E402

PDF = b'%PDF-1.4\nsynthetic schema 6\n'
REMOVAL = 'only a terminal run that is not pinned is removed, with its time and without its key'
OWNER_OF_RUN = 'a run has the owner of its document, a user, and a key of that owner'
FRESH_RUN = 'a new run is queued, with its route, neither finished nor removed'
SOURCE_ONCE = 'a source is removed once, after every run of its document'
RUN = ("INSERT INTO runs (id, document_id, attempt_id, idempotency_key, options, state, created, updated, owner, "
       "scope_recorded, route) VALUES (?, ?, ?, ?, '{}', 'queued', 1, 1, ?, 0, ?)")


def manifest(converter):
    return json.dumps({'schema': 1, 'runtime': {'engine': 'markdown_for_llms.engine', 'converter': converter},
                       'artifacts': []})


def tables(conn):
    return [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]


def dump(conn):
    return {t: conn.execute('SELECT * FROM %s ORDER BY 1' % t).fetchall() for t in tables(conn)}


def columns(conn, table):
    return [r[1] for r in conn.execute('PRAGMA table_info(%s)' % table)]


class SchemaSixTests(Base):
    def make5(self, keys=('key-1', 'key-2'), owners=()):
        """An archive of schema 5 as the version before leaves it: a document of several kinds, a run in every state,
        a retry, two keys, a preset, the default of the user, a closed GPU session and a request done."""
        self.root.mkdir(mode=0o700)
        for name in ('sources', 'attempts', 'results', 'staging', 'downloads', 'operations'):
            (self.root / name).mkdir(mode=0o700)
        storage_id = uuid.uuid4().hex
        (self.root / 'identity.json').write_text(json.dumps({'id': storage_id, 'config': self.settings.identity()}))
        conn = sqlite3.connect(self.root / 'archive.sqlite3')
        conn.executescript(sql(*['%03d' % n for n in range(1, 6)]))
        conn.execute("INSERT INTO metadata VALUES ('storage_id',?)", (storage_id,))
        for ident, ext in (('d-pdf', 'pdf'), ('d-docx', 'docx'), ('d-txt', 'txt'), ('d-jpg', 'jpg'), ('d-html', 'htm'),
                           ('d-djv', 'djv')):
            conn.execute('INSERT INTO documents (id, name, source_path, source_sha256, source_bytes, created) '
                         'VALUES (?, ?, ?, ?, ?, ?)', (ident, 'synthetic.' + ext, 'sources/%stok.%s' % (ident, ext),
                                                       'a' * 64, 10, 100))
        runs = [  # id, document, state, options, manifest, key, retry_of, gpu
            ('r-done', 'd-docx', 'completed', {'route': None}, manifest('pandoc'), keys[0], None, None),
            ('r-queued', 'd-pdf', 'queued', {'route': None}, None, keys[1], None, None),
            ('r-datalab', 'd-pdf', 'failed', {'route': 'datalab'}, None, None, None, None),
            ('r-txt', 'd-txt', 'interrupted', {'route': None}, None, None, None, None),
            ('r-jpg', 'd-jpg', 'cancelled', {'route': None}, None, None, None, None),
            ('r-html', 'd-html', 'running', {'route': None}, None, None, None, None),
            ('r-djv', 'd-djv', 'publishing', {'route': None}, manifest('marker'), None, None, None),
            ('r-bad', 'd-docx', 'completed', {'route': None}, '{not json', None, None, None),
            ('r-retry', 'd-docx', 'completed', {'route': 'marker'}, manifest('marker'), None, 'r-done',
             json.dumps({'preset': 'p', 'bound_cents': '12'})),
        ]
        for n, (ident, doc, state, opts, man, key, retry, gpu) in enumerate(runs):
            conn.execute('INSERT INTO runs (id, document_id, retry_of, attempt_id, idempotency_key, options, state, '
                         'created, updated, manifest, scope_recorded, gpu) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)',
                         (ident, doc, retry, 'att-' + ident, key, json.dumps(opts), state, 100 + n, 200 + n, man, gpu))
        conn.execute("INSERT INTO conversion_presets VALUES ('p', 'local', 'test', '{}', 100, 200)")
        conn.execute("INSERT INTO user_settings VALUES ('local', 'test', 200)")
        conn.execute("INSERT INTO gpu_requests VALUES ('request', 'local', 'synthetic', 'arm', 'done', NULL, 100, 200)")
        conn.execute("INSERT INTO gpu_sessions (arm_id, owner, gpu_preset, provider, resource, url, ledger_path, key_env, "
                     "origin, a_cents, w_s, state, created, updated) VALUES ('arm', 'local', 'synthetic', 'runpod', "
                     "'fake', 'https://invalid.invalid', 'synthetic', 'FAKE_KEY', 'job', '0', 10, 'closed', 100, 200)")
        for n, owner in enumerate(owners):                  # owners of earlier rows, before the users of schema 6
            conn.execute("INSERT INTO gpu_requests VALUES (?, ?, 'synthetic', 'arm', 'done', NULL, 1, 1)",
                         ('owned-%d' % n, owner))
        conn.commit()
        conn.close()

    def db(self):
        conn = sqlite3.connect(self.root / 'archive.sqlite3')
        conn.execute('PRAGMA foreign_keys=ON')
        self.addCleanup(conn.close)
        return conn

    def full(self):
        """Everything the return must not change: identity.json, the schema, the catalog and every row."""
        conn = sqlite3.connect(self.root / 'archive.sqlite3')
        try:
            return ((self.root / 'identity.json').read_bytes(), conn.execute('PRAGMA user_version').fetchone()[0],
                    sorted(conn.execute("SELECT type,name,tbl_name,sql FROM sqlite_master").fetchall(),
                           key=lambda r: (r[0], r[1])), dump(conn))
        finally:
            conn.close()

    def attempt(self, conn, sql_text, args=(), refused=None):
        """`sql_text` in a savepoint always rolled back; `refused`: the message expected, or None when accepted."""
        conn.execute('SAVEPOINT probe')
        try:
            conn.execute(sql_text, args)
            got = None
        except sqlite3.Error as exc:
            got = str(exc)
        finally:
            conn.execute('ROLLBACK TO probe')
            conn.execute('RELEASE probe')
        self.assertEqual(got, refused, sql_text)

    # --- 1, 2: up

    def test_a_new_archive_is_born_at_schema_6(self):
        self.open()
        snap = self.snapshot()
        self.assertEqual((storage.SCHEMA, snap[1], snap[2]), (6, 6, fresh(*CURRENT)))
        conn = self.db()
        self.assertEqual(conn.execute('SELECT id, storage_mib FROM users').fetchall(), [('local', None)])
        since = conn.execute("SELECT value, typeof(value) FROM metadata WHERE key='retention_since'").fetchone()
        self.assertEqual(since[1], 'text')
        self.assertGreater(float(since[0]), 1.7e9)

    def test_an_archive_of_schema_5_goes_to_6(self):
        self.make5(owners=('someone',))
        f5 = sqlite3.connect(':memory:')
        f5.executescript(sql(*['%03d' % n for n in range(1, 6)]))
        before_identity = (self.root / 'identity.json').read_bytes()
        conn = sqlite3.connect(self.root / 'archive.sqlite3')
        before = dump(conn)
        conn.close()
        self.open()
        snap = self.snapshot()
        self.assertEqual((snap[0], snap[1], snap[2]), (before_identity, 6, fresh(*CURRENT)))
        conn = self.db()
        self.assertEqual(conn.execute('SELECT id, storage_mib FROM users ORDER BY id').fetchall(),
                         [('local', None), ('someone', None)])
        self.assertEqual(conn.execute('SELECT id, finished FROM runs ORDER BY id').fetchall(),
                         [('r-bad', 207.0), ('r-datalab', 202.0), ('r-djv', None), ('r-done', 200.0), ('r-html', None),
                          ('r-jpg', 204.0), ('r-queued', None), ('r-retry', 208.0), ('r-txt', 203.0)])
        # the converter that ran, else the one asked, else the default of the matrix for the extension
        self.assertEqual(conn.execute('SELECT id, route FROM runs ORDER BY id').fetchall(),
                         [('r-bad', 'pandoc'), ('r-datalab', 'datalab'), ('r-djv', 'marker'), ('r-done', 'pandoc'),
                          ('r-html', 'pandoc'), ('r-jpg', 'marker'), ('r-queued', 'marker'), ('r-retry', 'marker'),
                          ('r-txt', 'text')])
        self.assertEqual(conn.execute('SELECT id, idempotency_key FROM runs WHERE idempotency_key IS NOT NULL '
                                      'ORDER BY id').fetchall(), [('r-done', 'local:key-1'), ('r-queued', 'local:key-2')])
        self.assertEqual(conn.execute('SELECT count(*) FROM runs WHERE pinned != 0 OR removed IS NOT NULL '
                                      'OR removed_at IS NOT NULL').fetchone()[0], 0)
        self.assertEqual(conn.execute('SELECT count(*) FROM documents WHERE source_removed IS NOT NULL').fetchone()[0], 0)
        for table in before:
            keep = [c for c in columns(f5, table) if not (table == 'runs' and c == 'idempotency_key')]
            got = conn.execute('SELECT %s FROM %s ORDER BY 1' % (','.join(keep), table)).fetchall()
            index = [columns(f5, table).index(c) for c in keep]
            want = [tuple(r[i] for i in index) for r in before[table]]
            if table == 'metadata':
                got = [r for r in got if r[0] != 'retention_since']
            self.assertEqual(got, want, table)
        self.assertEqual(conn.execute('PRAGMA integrity_check').fetchone()[0], 'ok')
        self.assertEqual(conn.execute('PRAGMA foreign_key_check').fetchall(), [])

    def test_the_matrix_of_the_migration_is_the_one_of_the_engine(self):
        """The default route that 006.sql writes for a run without manifest and route, by extension, is the one of
        `routes.MATRIX` for the format of that extension."""
        from markdown_for_llms.engine.formats import EXTENSIONS
        conn = sqlite3.connect(':memory:')
        conn.executescript(sql(*['%03d' % n for n in range(1, 6)]))
        for n, ext in enumerate(sorted(EXTENSIONS)):
            conn.execute("INSERT INTO documents (id,name,source_path,source_sha256,source_bytes,created) "
                         "VALUES (?,?,?,'0',1,0)", ('d%d' % n, 'x.' + ext, 'sources/t%d.%s' % (n, ext.upper())))
            conn.execute("INSERT INTO runs (id,document_id,attempt_id,options,state,created,updated) "
                         "VALUES (?,?,?,'{}','queued',0,0)", ('r%d' % n, 'd%d' % n, 'a%d' % n))
        conn.executescript(sql('006'))
        got = dict(conn.execute("SELECT substr(d.source_path, instr(d.source_path, '.') + 1), r.route FROM runs r "
                                "JOIN documents d ON d.id = r.document_id").fetchall())
        self.assertEqual({ext.lower(): route for ext, route in got.items()},
                         {ext: routes.MATRIX[fmt][0] for ext, fmt in EXTENSIONS.items()})

    # --- 3: concurrency and interruption

    def test_concurrent_openers_upgrade_once(self):
        self.make5()
        barrier = threading.Barrier(4)

        def open_storage(_):
            barrier.wait()
            try:
                Storage(self.settings).close()
                return 'opened'
            except StorageError as exc:
                return str(exc)
        with ThreadPoolExecutor(max_workers=4) as pool:
            outcomes = list(pool.map(open_storage, range(4)))
        self.assertIn('opened', outcomes)
        self.assertLessEqual(set(outcomes), {'opened', storage.UPGRADE_BUSY})
        self.assertEqual(self.snapshot()[1:3], (6, fresh(*CURRENT)))
        self.assertEqual(self.db().execute('SELECT count(*) FROM users').fetchone()[0], 1)

    def test_an_interrupted_upgrade_to_6_is_completed_by_the_next_opening(self):
        self.make5()
        before = self.full()
        real = storage.migration

        def broken(name):
            if name == '006':
                return real(name).replace('PRAGMA user_version = 6;', 'SELECT no_such_function();')
            return real(name)
        with patch.object(storage, 'migration', side_effect=broken):
            with self.assertRaises(sqlite3.OperationalError):
                self.open()
        self.assertEqual(self.full(), before)                       # one transaction: nothing of 006 stays
        self.open()
        self.assertEqual(self.snapshot()[1:3], (6, fresh(*CURRENT)))

    # --- 4: the triggers

    def test_the_triggers(self):
        self.make5()
        self.open()
        conn = self.db()
        conn.execute("INSERT INTO users VALUES ('other', NULL, 1, 1)")
        conn.commit()
        for table, where in (('documents', "id = 'd-pdf'"), ('runs', "id = 'r-done'"), ('conversion_presets', "id = 'p'"),
                             ('user_settings', "owner = 'local'"), ('gpu_sessions', "arm_id = 'arm'"),
                             ('gpu_requests', "id = 'request'")):
            with self.subTest(owner_of=table):
                self.attempt(conn, "UPDATE %s SET owner = 'other' WHERE %s" % (table, where),
                             refused='the owner of a row does not change')
        self.attempt(conn, "UPDATE documents SET owner = 'local' WHERE id = 'd-pdf'")
        for statement in (
                "INSERT INTO documents (id, name, source_path, source_sha256, source_bytes, created, owner) "
                "VALUES ('d-x', 'x.pdf', 'sources/x.pdf', 'b', 1, 1, 'nobody')",
                "INSERT INTO conversion_presets VALUES ('p2', 'nobody', 'n', '{}', 1, 1)",
                "INSERT INTO user_settings VALUES ('nobody', NULL, 1)",
                "INSERT INTO gpu_requests VALUES ('q2', 'nobody', 's', 'arm', 'done', NULL, 1, 1)",
                "INSERT INTO gpu_sessions (arm_id, owner, gpu_preset, provider, resource, url, ledger_path, key_env, "
                "origin, a_cents, w_s, state, created, updated) VALUES ('a2', 'nobody', 's', 'p', 'r', 'u', 'l', 'K', "
                "'job', '0', 1, 'closed', 1, 1)"):
            with self.subTest(unknown_owner=statement[:40]):
                self.attempt(conn, statement, refused='unknown owner')
        self.attempt(conn, RUN, ('n1', 'd-pdf', 'a-n1', None, 'other', 'marker'), refused=OWNER_OF_RUN)
        self.attempt(conn, RUN, ('n2', 'd-pdf', 'a-n2', 'other:k', 'local', 'marker'), refused=OWNER_OF_RUN)
        self.attempt(conn, RUN, ('n3', 'd-pdf', 'a-n3', None, 'local', None), refused=FRESH_RUN)
        self.attempt(conn, "INSERT INTO runs (id, document_id, attempt_id, options, state, created, updated, route) "
                           "VALUES ('n4', 'd-pdf', 'a-n4', '{}', 'completed', 1, 1, 'marker')", refused=FRESH_RUN)
        self.attempt(conn, RUN, ('n5', 'd-pdf', 'a-n5', 'local:k5', 'local', 'marker'))
        self.attempt(conn, "UPDATE runs SET finished = 1 WHERE id = 'r-done'",
                     refused='finished is written once, when the run ends')
        self.attempt(conn, "UPDATE runs SET finished = 1 WHERE id = 'r-queued'",
                     refused='finished is written once, when the run ends')
        conn.execute('SAVEPOINT end')
        conn.execute("UPDATE runs SET state = 'completed', updated = 999 WHERE id = 'r-html'")
        self.assertEqual(conn.execute("SELECT finished FROM runs WHERE id = 'r-html'").fetchone()[0], 999.0)
        conn.execute('ROLLBACK TO end')
        conn.execute('RELEASE end')
        self.attempt(conn, "UPDATE runs SET removed = 'deleted', removed_at = 1, idempotency_key = NULL "
                           "WHERE id = 'r-queued'", refused=REMOVAL)
        self.attempt(conn, "UPDATE runs SET removed = 'deleted', removed_at = 1 WHERE id = 'r-done'", refused=REMOVAL)
        self.attempt(conn, "UPDATE runs SET removed = 'deleted', idempotency_key = NULL WHERE id = 'r-done'",
                     refused=REMOVAL)
        conn.execute("UPDATE runs SET pinned = 1 WHERE id = 'r-retry'")
        self.attempt(conn, "UPDATE runs SET removed = 'expired', removed_at = 1 WHERE id = 'r-retry'", refused=REMOVAL)
        conn.execute("UPDATE runs SET pinned = 0 WHERE id = 'r-retry'")
        self.attempt(conn, "UPDATE documents SET source_removed = 1 WHERE id = 'd-docx'", refused=SOURCE_ONCE)
        # a removed run: r-jpg (cancelled), the only run of its document; then its source
        conn.execute("UPDATE runs SET removed = 'expired', removed_at = 500, idempotency_key = NULL WHERE id = 'r-jpg'")
        conn.execute("UPDATE documents SET source_removed = 500 WHERE id = 'd-jpg'")
        conn.commit()
        for column, value in (('finished', '1'), ('bundle', "'invalid'"), ('state', "'completed'"), ('pinned', '1'),
                              ('removed', "'deleted'"), ('removed_at', '2'), ('error', "'x'"), ('gpu', "'{}'")):
            with self.subTest(removed_run=column):
                self.attempt(conn, "UPDATE runs SET %s = %s WHERE id = 'r-jpg'" % (column, value),
                             refused='a removed run does not change')
        self.attempt(conn, RUN, ('n6', 'd-jpg', 'a-n6', None, 'local', 'marker'), refused='no new run on a removed source')
        self.attempt(conn, "INSERT INTO runs (id, document_id, retry_of, attempt_id, options, state, created, updated, "
                           "route) VALUES ('n7', 'd-jpg', 'r-jpg', 'a-n7', '{}', 'queued', 1, 1, 'marker')",
                     refused='no new run on a removed source')
        self.attempt(conn, "UPDATE documents SET source_removed = 2 WHERE id = 'd-jpg'", refused=SOURCE_ONCE)
        self.attempt(conn, "UPDATE documents SET source_removed = NULL WHERE id = 'd-jpg'", refused=SOURCE_ONCE)
        self.attempt(conn, "UPDATE runs SET idempotency_key = 'local:z' WHERE id = 'r-txt'",
                     refused='an idempotency key is only cleared')
        self.attempt(conn, "UPDATE users SET id = 'renamed' WHERE id = 'local'", refused='the id of a user does not change')
        self.attempt(conn, "DELETE FROM users WHERE id = 'local'", refused='a user with data is not removed')
        self.attempt(conn, "DELETE FROM users WHERE id = 'other'")
        for bad in ("'a:b'", "''", "'%s'" % ('u' * 65)):
            with self.subTest(user=bad):
                conn.execute('SAVEPOINT user')
                with self.assertRaisesRegex(sqlite3.IntegrityError, 'CHECK constraint failed'):
                    conn.execute('INSERT INTO users VALUES (%s, NULL, 1, 1)' % bad)
                conn.execute('ROLLBACK TO user')
                conn.execute('RELEASE user')
        for bad in ('1.5', '0', '2147483648', "'x'"):          # '64' and 64.0 are the integer 64 (affinity)
            with self.subTest(quota=bad):
                conn.execute('SAVEPOINT quota')
                with self.assertRaisesRegex(sqlite3.IntegrityError, 'CHECK constraint failed'):
                    conn.execute("UPDATE users SET storage_mib = %s WHERE id = 'local'" % bad)
                conn.execute('ROLLBACK TO quota')
                conn.execute('RELEASE quota')
        self.attempt(conn, "UPDATE users SET storage_mib = 1 WHERE id = 'local'")

    # --- 5: E12 and E6

    def test_a_key_is_of_its_owner_and_a_removal_frees_it(self):                      # E12
        self.make5()
        self.open()
        conn = self.db()
        conn.execute("INSERT INTO users VALUES ('other', NULL, 1, 1)")
        conn.execute("INSERT INTO documents (id, name, source_path, source_sha256, source_bytes, created, owner) "
                     "VALUES ('d-o', 'o.pdf', 'sources/dotok.pdf', 'c', 1, 1, 'other')")
        conn.commit()
        self.attempt(conn, RUN, ('k1', 'd-o', 'a-k1', 'other:key-1', 'other', 'marker'))
        with self.assertRaisesRegex(sqlite3.IntegrityError, 'UNIQUE constraint failed: runs.idempotency_key'):
            conn.execute(RUN, ('k2', 'd-pdf', 'a-k2', 'local:key-2', 'local', 'marker'))
        conn.execute("UPDATE runs SET removed = 'deleted', removed_at = 600, idempotency_key = NULL WHERE id = 'r-done'")
        self.attempt(conn, RUN, ('k3', 'd-docx', 'a-k3', 'local:key-1', 'local', 'pandoc'))

    def test_retention_since_is_read_as_a_number_and_the_two_queries_use_their_index(self):    # E6
        self.make5()
        self.open()
        conn = self.db()
        now, days = 1_800_000_000.0, 30
        conn.execute("UPDATE metadata SET value = '1766000000.000' WHERE key = 'retention_since'")
        conn.execute("UPDATE runs SET state = 'completed', updated = ? WHERE id = 'r-html'", (now - 5 * 86400,))
        # in SQL the text is greater than every number: max() returns it, and a run finished 5 days ago would expire
        typed = conn.execute("SELECT typeof(max(finished, (SELECT value FROM metadata WHERE key = 'retention_since'))) "
                             "FROM runs WHERE id = 'r-html'").fetchone()[0]
        self.assertEqual(typed, 'text')
        since = float(conn.execute("SELECT value FROM metadata WHERE key = 'retention_since'").fetchone()[0])
        bound = now - days * 86400
        self.assertLess(since, bound)
        expired = [r[0] for r in conn.execute('SELECT id FROM runs WHERE removed IS NULL AND pinned = 0 AND finished < ? '
                                              'ORDER BY finished LIMIT 100', (bound,))]
        self.assertEqual(sorted(expired), ['r-bad', 'r-datalab', 'r-done', 'r-jpg', 'r-retry', 'r-txt'])
        self.assertNotIn('r-html', expired)
        plan = [p[-1] for p in conn.execute('EXPLAIN QUERY PLAN SELECT id FROM runs WHERE removed IS NULL AND pinned = 0 '
                                            'AND finished < ? ORDER BY finished LIMIT 100', (bound,))]
        self.assertTrue(any('runs_expiry' in p for p in plan), plan)
        self.assertFalse(any('TEMP B-TREE' in p for p in plan), plan)
        # retention_since 10 days ago: nothing expires before 30 days from it
        conn.execute("UPDATE metadata SET value = ? WHERE key = 'retention_since'", ('%.3f' % (now - 10 * 86400),))
        since = float(conn.execute("SELECT value FROM metadata WHERE key = 'retention_since'").fetchone()[0])
        self.assertGreaterEqual(since, bound)
        for where, args in (('', ()), (' AND route = ?', ('marker',))):
            with self.subTest(history=where):
                plan = [p[-1] for p in conn.execute(
                    'EXPLAIN QUERY PLAN SELECT id FROM runs WHERE owner = ? AND (created, id) < (?, ?)' + where +
                    ' ORDER BY created DESC, id DESC LIMIT 50', ('local', 1e12, 'z') + args)]
                self.assertTrue(any('runs_history' in p for p in plan), plan)
                self.assertFalse(any('TEMP B-TREE' in p for p in plan), plan)

    # --- F3: the keys x and local:x

    def test_a_raw_key_that_is_the_scoped_form_of_another_goes_up_and_back_in_both_orders(self):
        """F3 of the errata r2: one UPDATE of the UNIQUE column collided (`x` becomes `local:x`, still taken)."""
        for keys in (('x', 'local:x'), ('local:x', 'x')):
            with self.subTest(keys=keys):
                self.tmp.cleanup()
                os.makedirs(self.tmp.name)
                self.make5(keys=keys)
                before = self.full()
                self.open()
                conn = sqlite3.connect(self.root / 'archive.sqlite3')
                stored = dict(conn.execute("SELECT id, idempotency_key FROM runs WHERE idempotency_key IS NOT NULL"))
                conn.close()
                self.assertEqual(stored, {'r-done': 'local:' + keys[0], 'r-queued': 'local:' + keys[1]})
                self.execute("UPDATE runs SET state='failed' WHERE state IN ('running','publishing')")
                self.assertEqual(Storage.downgrade(self.settings, self.settings.identity(), 5)['schema'], 5)
                after = self.full()
                self.assertEqual(after[:3], before[:3])
                conn = sqlite3.connect(self.root / 'archive.sqlite3')
                self.assertEqual(dict(conn.execute("SELECT id, idempotency_key FROM runs WHERE idempotency_key "
                                                   "IS NOT NULL")), {'r-done': keys[0], 'r-queued': keys[1]})
                conn.close()

    # --- 6, 7: back to 5

    def test_what_refuses_the_return_from_6_changes_nothing(self):
        cases = (
            ("UPDATE runs SET removed = 'deleted', removed_at = 1, idempotency_key = NULL WHERE id = 'r-jpg'",
             'a conversion was removed \\(there is no return to 5\\)'),
            ("INSERT INTO documents (id, name, source_path, source_sha256, source_bytes, created) "
             "VALUES ('d-lone', 'l.pdf', 'sources/lone.pdf', 'e', 1, 1); "
             "UPDATE documents SET source_removed = 1 WHERE id = 'd-lone'",
             'a source was removed \\(there is no return to 5\\)'),
            ("UPDATE runs SET pinned = 1 WHERE id = 'r-done'", 'a conversion is pinned \\(first: mdf unpin\\)'),
            ("INSERT INTO users VALUES ('other', NULL, 1, 1)",
             'the archive has a user other than local \\(there is no return to 5\\)'),
            ("UPDATE users SET storage_mib = 64 WHERE id = 'local'",
             'a user has a quota exception \\(first: mdf quota --default\\)'))
        for statements, message in cases:
            for to in (5, 4):
                with self.subTest(message=message, to=to):
                    self.tmp.cleanup()
                    os.makedirs(self.tmp.name)
                    self.make5()
                    self.open()
                    self.execute("UPDATE runs SET state='failed' WHERE state IN ('running','publishing')")
                    conn = sqlite3.connect(self.root / 'archive.sqlite3')
                    conn.executescript(statements)
                    conn.commit()
                    conn.close()
                    before = self.full()
                    with self.assertRaisesRegex(StorageError, 'Downgrade unavailable: ' + message):
                        Storage.downgrade(self.settings, self.settings.identity(), to)
                    self.assertEqual(self.full(), before)

    def test_a_key_of_another_owner_refuses_the_return(self):
        """The last check of `DOWN_CHECKS[6]`: a key that does not begin with `local:`. The triggers of 6 keep such a
        key out of the archive (and its user would refuse first): the check is called on a database without them."""
        conn = sqlite3.connect(':memory:')
        conn.executescript(sql(*CURRENT))
        conn.execute('DROP TRIGGER runs_insert_owner')
        conn.execute("INSERT INTO documents (id,name,source_path,source_sha256,source_bytes,created) "
                     "VALUES ('d','a.pdf','sources/a.pdf','0',1,0)")
        conn.execute(RUN, ('r', 'd', 'a', 'other:k', 'local', 'marker'))
        with self.assertRaisesRegex(StorageError, 'a key belongs to another owner \\(there is no return to 5\\)'):
            Storage._check_v5_content(conn)
        conn.execute("UPDATE runs SET idempotency_key = NULL")
        Storage._check_v5_content(conn)
        conn.close()

    def test_back_to_5_with_the_catalog_and_the_rows_of_before_then_two_steps_to_4(self):
        self.make5()
        conn = sqlite3.connect(self.root / 'archive.sqlite3')
        conn.execute("UPDATE runs SET state='failed' WHERE state IN ('running','publishing')")
        conn.commit()
        conn.close()
        before = self.full()
        self.open()
        # work on schema 6 that leaves nothing 5 cannot show: a pin and an exception, set and cleared
        self.execute("UPDATE runs SET pinned = 1 WHERE id = 'r-done'")
        self.execute("UPDATE runs SET pinned = 0 WHERE id = 'r-done'")
        self.execute("UPDATE users SET storage_mib = 64 WHERE id = 'local'")
        self.execute("UPDATE users SET storage_mib = NULL WHERE id = 'local'")
        code, out = self.downgrade_cli()                                  # the default: the schema before, 5
        self.assertEqual((code, out['schema']), (0, 5))
        after = self.full()
        self.assertEqual(after[:2], before[:2])
        self.assertEqual(after[2], before[2])                             # the catalog of before
        self.assertEqual(self.snapshot()[2], fresh(*['%03d' % n for n in range(1, 6)]))
        self.assertEqual(after[3], before[3])                             # every row, the keys without the prefix
        conn = sqlite3.connect(self.root / 'archive.sqlite3')
        self.assertEqual(conn.execute("SELECT name FROM sqlite_master WHERE type = 'trigger'").fetchall(),
                         [('runs_scope_recorded_monotonic',)])
        conn.close()
        self.open()                                                       # 5 -> 6 again
        self.assertEqual(self.snapshot()[1:3], (6, fresh(*CURRENT)))
        self.execute("UPDATE runs SET gpu = NULL")                        # the check of 5 to 4 refuses GPU facts
        self.assertEqual(Storage.downgrade(self.settings, self.settings.identity(), 4)['schema'], 4)
        self.assertEqual(self.snapshot()[1:3], (4, fresh('001', '002', '003', '004')))

    def test_the_targets_of_the_return(self):
        self.make5()
        self.open()
        before = self.full()
        for to in (2, 1, 6, 7, True, '5'):
            with self.subTest(to=to):
                with self.assertRaisesRegex(StorageError, 'Downgrade target: a database schema from 3 to 5$'):
                    Storage.downgrade(self.settings, self.settings.identity(), to)
                self.assertEqual(self.full(), before)


class ServiceOnSchemaSixTests(Base):
    """F6 of the errata r2: the service inserts a run with its route and a key of its owner, finds a replay by that
    key, and shows the route; the key a client gives is never shown with the prefix."""

    def stored(self, service, run_id):
        with service.storage.connect() as conn:
            return tuple(conn.execute('SELECT route, idempotency_key FROM runs WHERE id=?', (run_id,)).fetchone())

    def test_a_run_has_its_route_and_a_key_of_its_owner(self):
        service = Service(self.settings)
        self.addCleanup(service.storage.close)
        pdf = service.submit(io.BytesIO(PDF), 'a.pdf', key='k-1')
        self.assertEqual(self.stored(service, pdf['id']), ('marker', 'local:k-1'))
        self.assertEqual(pdf['route'], 'marker')
        self.assertEqual(service.submit(io.BytesIO(PDF), 'a.pdf', key='k-1')['id'], pdf['id'])     # the replay
        text = service.submit(io.BytesIO(b'plain text\n'), 'a.txt')
        self.assertEqual(self.stored(service, text['id']), ('text', None))
        datalab = service.submit(io.BytesIO(PDF), 'b.pdf', {'route': 'datalab', 'transit_confirmed': True})
        self.assertEqual((self.stored(service, datalab['id'])[0], service.get(datalab['id'])['route']),
                         ('datalab', 'datalab'))
        # a raw key that is the scoped form of another one is another key (F3: `:` is not refused in a key)
        x = service.submit(io.BytesIO(PDF), 'x.pdf', key='x')
        scoped = service.submit(io.BytesIO(PDF), 'x.pdf', key='local:x')
        self.assertNotEqual(x['id'], scoped['id'])
        self.assertEqual((self.stored(service, x['id'])[1], self.stored(service, scoped['id'])[1]),
                         ('local:x', 'local:local:x'))
        self.assertNotIn('idempotency_key', service.get(x['id']))
        # a retry: its route, no key
        service.cancel(text['id'])
        again = service.retry(text['id'])
        self.assertEqual((self.stored(service, again['id']), again['route']), (('text', None), 'text'))

    def test_the_route_of_a_run_is_the_one_of_the_matrix_or_the_one_asked(self):
        service = Service(self.settings)
        self.addCleanup(service.storage.close)
        for fmt, (name, body) in sorted(SAMPLES.items()):
            with self.subTest(fmt=fmt):
                job = service.submit(io.BytesIO(body), name)
                self.assertEqual((self.stored(service, job['id']), job['route']),
                                 ((routes.MATRIX[fmt][0], None), routes.MATRIX[fmt][0]))
        for fmt, route in (('docx', 'marker'), ('djvu', 'djvutxt'), ('xlsx', 'libreoffice')):
            with self.subTest(fmt=fmt, route=route):
                name, body = SAMPLES[fmt]
                job = service.submit(io.BytesIO(body), name, {'route': route})
                self.assertEqual((self.stored(service, job['id'])[0], job['route']), (route, route))

if __name__ == '__main__':
    unittest.main()
