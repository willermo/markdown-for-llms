"""The identity of the archive and the opening of an earlier schema (ADR 0011, K5 of MFL032; MFL018 (c) and MFL055 (g)
in MFL053 tranche B).

The identity of schema 3 is the only one an archive opens with: the identities of schema 1 and 2 (archives of the
versions before 2026-11) are refused with the text of every mismatch, and nothing changes; the return to the database
of schema 2 is gone with them. An archive of database schema 3 or later goes up by its migrations, its identity
unchanged."""
from contextlib import redirect_stdout
from dataclasses import replace
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch
import uuid
import zipfile

from markdown_for_llms import storage
from markdown_for_llms.cli import main
from markdown_for_llms.files import identify, write, write_json
from markdown_for_llms.services import Refused, Service
from markdown_for_llms.settings import Settings
from markdown_for_llms.storage import Storage, StorageError
from markdown_for_llms.worker import Worker

# Identity schemas 1 and 2 as computed at 17de44f and 59ed8ca, frozen here: the code no longer knows them.
V1_FIELDS = ("data_root", "model_root", "host", "port", "timeout_seconds", "memory_mib",
             "upload_mib", "max_pages", "output_mib", "log_mib", "storage_mib", "reserve_mib",
             "max_pixels", "max_dimension", "threads", "poll_seconds", "lease_seconds",
             "grace_seconds", "process_limit", "bind_profile", "review_provider")
MIGRATIONS = Path(__file__).parents[2] / 'markdown_for_llms' / 'migrations'
# The job options of a run of schema 2 (Marker 1).
V2_OPTIONS = dict(use_llm=False, force_ocr=False, strip_existing_ocr=False, disable_image_extraction=False,
                  paginate_output=True, pdftext_workers=1, layout_batch_size=1, recognition_batch_size=1,
                  detection_batch_size=1, table_rec_batch_size=1, ocr_error_batch_size=1,
                  lowres_image_dpi=96, highres_image_dpi=192)
PDF = b'%PDF-1.4\nsynthetic identity input\n'


def sql(*numbers):
    return ''.join((MIGRATIONS / ('%03d.sql' % n)).read_text() for n in numbers)


def legacy_value(settings, fields):
    value = {name: getattr(settings, name) for name in fields}
    value['bind_profile'] = 'marker-cpu-v1'
    return value


def v1_identity(settings, timeout=450):
    value = legacy_value(settings, V1_FIELDS)
    value['timeout_seconds'] = timeout
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def v2_identity(settings):
    value = legacy_value(settings, [f for f in V1_FIELDS if f != 'timeout_seconds'])
    value['identity_schema'] = 2
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def catalog(conn):
    return conn.execute("SELECT type,name,tbl_name,sql FROM sqlite_master ORDER BY name").fetchall()


class StorageIdentityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.settings = Settings(data_root=self.tmp.name + '/data', model_root=self.tmp.name + '/models',
                                 upload_mib=1, output_mib=3, log_mib=1, storage_mib=16, reserve_mib=1)
        self.root = Path(self.settings.data_root)

    def make(self, schema, config):
        """An archive as an earlier version leaves it: the database of `schema` (its migrations from 001), the
        identity `config`, one failed run with the job options of schema 2."""
        self.root.mkdir(mode=0o700)
        for name in ("sources", "attempts", "results", "staging", "downloads", "operations"):
            (self.root / name).mkdir(mode=0o700)
        storage_id = uuid.uuid4().hex
        (self.root / 'identity.json').write_text(json.dumps({'id': storage_id, 'config': config}))
        conn = sqlite3.connect(self.root / 'archive.sqlite3')
        conn.executescript(sql(*range(1, schema + 1)))
        conn.execute("INSERT INTO metadata VALUES ('storage_id',?)", (storage_id,))
        conn.execute("INSERT INTO documents (id,name,source_path,source_sha256,source_bytes,created) "
                     "VALUES ('d1','old.pdf','sources/old.pdf',?,3,1.0)", ('0' * 64,))
        conn.execute("INSERT INTO runs (id,document_id,attempt_id,options,state,created,updated,error) "
                     "VALUES ('r1','d1','a1',?,'failed',1.0,2.0,'old failure')", (json.dumps(V2_OPTIONS),))
        conn.commit()
        conn.close()

    def snapshot(self):
        conn = sqlite3.connect(self.root / 'archive.sqlite3')
        try:
            return ((self.root / 'identity.json').read_bytes(), conn.execute('PRAGMA user_version').fetchone()[0],
                    catalog(conn), conn.execute('SELECT * FROM runs').fetchall(),
                    # what an opening may create besides: its lock files, the sidecars of SQLite
                    sorted(p.relative_to(self.root).as_posix() for p in self.root.rglob('*')
                           if not p.name.endswith(('.lock', '-wal', '-shm'))))
        finally:
            conn.close()

    def identity(self):
        return json.loads((self.root / 'identity.json').read_text())

    def test_an_identity_of_schema_1_or_2_is_refused_and_nothing_changes(self):
        """MFL018 (c): before, the first opening upgraded it to schema 3."""
        for schema, config in ((1, v1_identity(self.settings)), (2, v2_identity(self.settings)),
                               (2, v1_identity(self.settings, timeout=5400))):
            with self.subTest(schema=schema):
                if self.root.exists():
                    import shutil
                    shutil.rmtree(self.root)
                self.make(schema, config)
                before = self.snapshot()
                for opener in (lambda: Storage(self.settings), lambda: Service(self.settings),
                               lambda: Storage(replace(self.settings, port=23460)),
                               lambda: Storage(self.settings, administrative=True)):
                    with self.assertRaises(StorageError) as raised:
                        opener()
                    self.assertEqual(str(raised.exception), storage.MISMATCH)
                    self.assertEqual(self.snapshot(), before)

    def test_the_text_of_a_mismatch_names_the_way_out_and_no_earlier_schema(self):
        """MFL018 (c), MFL055 (g): the text of every mismatch, with the settings of before or a new archive."""
        self.assertEqual(storage.MISMATCH, (
            "Storage configuration mismatch: the archive was created with other settings. Put the values of before "
            "back in the env file, or keep this archive with `make backup` and start a new one (`make clean-archive`, "
            "`make up`); the steps are in docs/how-to/run-in-containers.md"))
        for old in ("schema 1 or 2", "23460", "8765", "MDF_MODEL_ROOT", "mdf-models"):
            self.assertNotIn(old, storage.MISMATCH)
        Storage(self.settings).close()
        with self.assertRaises(StorageError) as raised:
            Storage(replace(self.settings, memory_mib=8192))
        self.assertEqual(str(raised.exception), storage.MISMATCH)

    def test_the_return_to_schema_2_is_refused(self):
        """MFL018 (c): the return to the database of schema 2 is gone; the targets are 3 to the schema before."""
        self.make(3, self.settings.identity())
        Storage(self.settings).close()
        before = self.snapshot()
        for to in (2, 1, storage.SCHEMA, True, '3'):
            with self.subTest(to=to):
                with self.assertRaisesRegex(StorageError, 'Downgrade target: a database schema from 3 to %d$'
                                            % (storage.SCHEMA - 1)):
                    Storage.downgrade(self.settings, self.settings.identity(), to)
                self.assertEqual(self.snapshot(), before)
        self.assertFalse((MIGRATIONS / '003-down.sql').exists())
        self.assertNotIn(3, Storage.DOWN_CHECKS)
        self.assertFalse((Path(storage.__file__).parent / 'legacy_identity.py').exists())

    def test_the_return_without_a_schema_goes_one_level_down(self):
        """`mdf downgrade-storage` without `--to-schema`: the schema before the current one."""
        self.make(3, self.settings.identity())
        Storage(self.settings).close()
        env = Path(self.tmp.name) / '.env'
        env.write_text('MDF_UPLOAD_MIB=1\nMDF_OUTPUT_MIB=3\nMDF_LOG_MIB=1\nMDF_STORAGE_MIB=16\nMDF_RESERVE_MIB=1\n')
        output = io.StringIO()
        with redirect_stdout(output):
            code = main(['--env-file', str(env), '--data-root', self.settings.data_root, '--model-root',
                         self.settings.model_root, 'downgrade-storage', '--expected-config', self.settings.identity()])
        self.assertEqual(code, 0, output.getvalue())
        self.assertEqual(json.loads(output.getvalue()), {'previous_config': self.settings.identity(),
                                                          'config': self.settings.identity(),
                                                          'schema': storage.SCHEMA - 1})
        self.assertEqual(self.snapshot()[1], storage.SCHEMA - 1)

    def test_an_archive_of_database_schema_3_goes_up_with_its_identity_unchanged(self):
        self.make(3, self.settings.identity())
        before = self.snapshot()
        service = Service(self.settings)
        service.storage.close()
        after = self.snapshot()
        self.assertEqual((after[0], after[1]), (before[0], storage.SCHEMA))
        self.assertNotIn('history', self.identity())
        self.assertEqual(Service(self.settings).get('r1')['error'], 'old failure')
        # the settings that are not part of the identity change without configure
        for other in (dict(timeout_seconds=900), dict(port=8799), dict(model_root=self.tmp.name + '/other-models'),
                      dict(datalab_cap_usd='0.10')):
            with self.subTest(other=other):
                Service(replace(self.settings, **other)).storage.close()

    def test_a_run_with_the_options_of_marker_1_is_shown_as_stored_and_not_retried(self):
        """The effect left by MFL018 (c): the options of Marker 1 are no longer mapped. Such a run, in an archive
        that went up from schema 2 long ago, shows its options as they are stored and is not retried
        (`invalid_setting`); its bundle stays downloadable."""
        service = Service(self.settings)
        self.addCleanup(service.storage.close)
        job = service.submit(io.BytesIO(PDF), 'old.pdf')
        worker = Worker(self.settings)
        self.addCleanup(worker.storage.close)
        row = worker.claim()
        scratch = worker.storage.root / 'attempts' / row['attempt_id']
        (scratch / 'original').mkdir(parents=True)
        write(scratch / 'original', 'document.md', b'old text')
        write_json(scratch, 'engine.json', {'inventory': [identify(scratch / 'original', 'document.md')],
                                            'inventory_complete': True})
        with patch('markdown_for_llms.worker.execute', return_value={'exit': 1, 'reason': 'synthetic'}):
            worker.publish(row, scratch, {'test': 'mock'}, {'elapsed_seconds': 0})
        with service.storage.connect() as conn:
            conn.execute('UPDATE runs SET options=?', (json.dumps(V2_OPTIONS),))
        got = service.get(job['id'])
        self.assertEqual((got['state'], got['download_available'], got['options']), ('completed', True, V2_OPTIONS))
        with self.assertRaises(Refused) as raised:
            service.retry(job['id'])
        self.assertEqual(raised.exception.code, 'invalid_setting')
        with service.bundle(job['id']).stream as stream, zipfile.ZipFile(stream) as archive:
            self.assertEqual(sorted(archive.namelist()), ['manifest.json', 'result/document.md', 'source/document.pdf'])
            self.assertEqual(archive.read('source/document.pdf'), PDF)

    def test_new_archive_is_born_with_schema_3(self):
        Service(self.settings).storage.close()
        self.assertEqual(self.identity()['config'], self.settings.identity())
        self.assertNotIn('history', self.identity())
        self.assertEqual(self.snapshot()[1], storage.SCHEMA)

    def test_the_default_model_root_is_the_models_volume(self):                # D10, MFL051
        """The one model root a Marker child can read: the launcher mounts the models volume in it. A constant of
        the containers, whatever the environment says."""
        from markdown_for_llms import settings as settings_module
        from markdown_for_llms.engine import containers
        self.assertEqual(settings_module.MODEL_ROOT, containers.MODEL_ROOT)
        with patch.dict(os.environ, {'XDG_CACHE_HOME': self.tmp.name + '/cache'}):
            self.assertEqual(Settings(data_root=self.tmp.name + '/d').model_root, containers.MODEL_ROOT)

    def test_scope_indicator_is_monotonic(self):
        service = Service(self.settings)
        job = service.submit(io.BytesIO(PDF), 'a.pdf')
        with service.storage.connect() as conn:
            self.assertEqual(conn.execute('SELECT scope_recorded FROM runs WHERE id=?', (job['id'],)).fetchone()[0], 0)
            conn.execute('UPDATE runs SET scope_recorded=1 WHERE id=?', (job['id'],))
        for value in (0, None):
            with self.subTest(value=value), self.assertRaisesRegex(sqlite3.IntegrityError, 'monotonic'):
                with service.storage.connect() as conn:
                    conn.execute('UPDATE runs SET scope_recorded=? WHERE id=?', (value, job['id']))
        service.storage.close()

    def test_a_live_process_of_a_previous_version_refuses_the_upgrade_without_changes(self):
        # A process of a previous version holds configuration.lock shared for its whole life.
        self.make(3, self.settings.identity())
        before = self.snapshot()
        fd = os.open(self.root / 'configuration.lock', os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_SH)
            with self.assertRaisesRegex(StorageError, 'stop the API, worker and CLI of every version'):
                Service(self.settings)
            self.assertEqual(self.snapshot()[:4], before[:4])
        finally:
            os.close(fd)
        Service(self.settings).storage.close()
        self.assertEqual(self.snapshot()[1], storage.SCHEMA)

    def test_configure_checks_expected_before_upgrading(self):
        # A wrong expected identity on an archive of an earlier database schema changes nothing.
        self.make(3, self.settings.identity())
        before = self.snapshot()
        with self.assertRaisesRegex(StorageError, 'Previous configuration identity mismatch'):
            Storage.configure(self.settings, 'wrong', storage_mib=20)
        self.assertEqual(self.snapshot(), before)
        with self.assertRaisesRegex(StorageError, 'Only the storage quota'):
            Storage.configure(self.settings, self.settings.identity(), timeout_seconds=600)
        result = Storage.configure(self.settings, self.settings.identity(), storage_mib=20)
        new = replace(self.settings, storage_mib=20)
        self.assertEqual(result['config'], new.identity())
        self.assertEqual([e['config'] for e in self.identity()['history']], [self.settings.identity()])
        self.assertEqual(self.snapshot()[1], storage.SCHEMA)
        Service(new).storage.close()

    def test_the_return_with_a_running_run_is_refused(self):
        Service(self.settings).storage.close()
        self.make_run()
        before = self.snapshot()
        with self.assertRaisesRegex(StorageError, 'reconcile running runs'):
            Storage.downgrade(self.settings, self.settings.identity(), storage.SCHEMA - 1)
        self.assertEqual(self.snapshot(), before)
        service = Service(self.settings)
        with self.assertRaisesRegex(StorageError, 'Stop API, worker and CLI'):
            Storage.downgrade(self.settings, self.settings.identity(), storage.SCHEMA - 1)
        service.storage.close()

    def make_run(self):
        with sqlite3.connect(self.root / 'archive.sqlite3') as conn:
            conn.execute("INSERT INTO documents (id,name,source_path,source_sha256,source_bytes,created,owner) "
                         "VALUES ('d1','a.pdf','sources/a.pdf','00',1,0,'local')")
            # a run is born queued with its route (schema 6, MFL053), then the worker takes it
            conn.execute("INSERT INTO runs (id,document_id,attempt_id,options,state,created,updated,owner,route) "
                         "VALUES ('r1','d1','a1','{}','queued',0,0,'local','marker')")
            conn.execute("UPDATE runs SET state='running' WHERE id='r1'")
        conn.close()


if __name__ == '__main__':
    unittest.main()
