"""Two follow-ups of the worker (MFL053 tranche B, commit 1).

MFL009 I002: the diagnosis of `GET /runs/{id}` on a run in publication reads `worker.lock` with a shared lock, so two
readings never exclude each other and a worker that starts while one reads waits for it (2 s, then it leaves with
`another worker holds worker.lock`); before, the reading took the lock exclusively and the start failed with
`BlockingIOError`, and of two readings the second one took the first for a live worker.

MFL009 I003 (E3): an entry of the archive that is not a folder or a file of its own (a link, a special file) outside
the entries of a publication holds that publication with a diagnosis (one UPDATE, no reservation) and the worker,
which stays alive, takes no job (`storage_unsafe_entry` and the path in its readiness) until the entry is gone: then it
reconciles and probes again by itself. Inside the entries of a publication the entry stays a corruption: the run is
`interrupted`, as before. Every case starts from `Worker.run`.
"""
import fcntl
import io
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import types
import unittest
from unittest import mock

from markdown_for_llms import worker as worker_module
from markdown_for_llms.files import identify, write, write_json
from markdown_for_llms.services import Service
from markdown_for_llms.settings import Settings
from markdown_for_llms.storage import StorageError
from markdown_for_llms.worker import Worker

from engine_fake import fake_convert, launcher_fake

PDF = b'%PDF-1.4\nsynthetic follow-ups of the archive\n'
ROUTES = {name: {"available": True, "code": None} for name in ("text", "pandoc", "libreoffice", "djvutxt", "marker")}
REAL_FLOCK = fcntl.flock
REAL_RENAME = worker_module.rename
REAL_SLEEP = time.sleep


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.settings = Settings(data_root=self.tmp.name + '/data', model_root=self.tmp.name + '/models',
                                 upload_mib=1, output_mib=3, log_mib=1, storage_mib=16, reserve_mib=1)
        self.service = Service(self.settings)
        self.addCleanup(self.service.storage.close)
        self.root = self.service.storage.root

    def pending(self):
        """A run left in publication by a worker that died after moving its result to `results/`."""
        job = self.service.submit(io.BytesIO(PDF), 'fixture.pdf')
        w = Worker(self.settings)
        self.addCleanup(w.storage.close)
        row = w.claim()
        scratch = w.storage.root / 'attempts' / row['attempt_id']
        original = scratch / 'original'
        original.mkdir(parents=True)
        write(original, 'document.md', b'intact output')
        write_json(scratch, 'engine.json', dict(inventory_complete=True, inventory=[identify(original, 'document.md')]))

        class Crash(BaseException):
            pass

        def move(*args):
            REAL_RENAME(*args)
            raise Crash()
        with mock.patch.object(worker_module, 'rename', side_effect=move), \
                mock.patch.object(worker_module, 'execute', return_value={'exit': 1, 'reason': 'synthetic gallery'}), \
                self.assertRaises(Crash):
            w.publish(row, scratch, {'synthetic': True}, {'elapsed_seconds': 0})
        w.storage.close()
        self.assertEqual(self.service.get(job['id'])['state'], 'publishing')
        return job['id'], row['attempt_id']


class SharedDiagnosisTests(Base):
    """MFL009 I002."""

    def flocks(self, flock):
        """`fcntl` of the services with `flock` in place of the real one (the module of the process stays as it is)."""
        return mock.patch('markdown_for_llms.services.fcntl', types.SimpleNamespace(
            flock=flock, LOCK_EX=fcntl.LOCK_EX, LOCK_SH=fcntl.LOCK_SH, LOCK_NB=fcntl.LOCK_NB, LOCK_UN=fcntl.LOCK_UN))

    def test_a_worker_that_starts_while_a_reading_holds_the_lock_waits_for_it(self):
        run_id, _ = self.pending()
        held, release = threading.Event(), threading.Event()

        def flock(fd, operation):
            REAL_FLOCK(fd, operation)
            held.set()
            release.wait(5)
        answers = []
        with self.flocks(flock):
            reading = threading.Thread(target=lambda: answers.append(self.service.get(run_id)))
            reading.start()
            self.assertTrue(held.wait(5))
            worker = Worker(self.settings)
            self.addCleanup(worker.storage.close)
            threading.Timer(0.3, release.set).start()
            started = time.monotonic()
            with worker.exclusive():
                waited = time.monotonic() - started
            reading.join(5)
        self.assertGreaterEqual(waited, 0.2)                    # it waited for the reading, then took the lock
        self.assertIn('recovery', answers[0])                   # the reading saw no worker

    def test_two_readings_at_once_both_see_that_no_worker_is_alive(self):
        run_id, _ = self.pending()
        tried, guard, both = [], threading.Lock(), threading.Event()

        def flock(fd, operation):
            try:
                REAL_FLOCK(fd, operation)
            finally:
                with guard:
                    tried.append(operation)
                    if len(tried) == 2:
                        both.set()
            both.wait(5)                                        # the first holds the lock until the second has tried
        answers = []
        with self.flocks(flock):
            readings = [threading.Thread(target=lambda: answers.append(self.service.get(run_id))) for _ in range(2)]
            for reading in readings:
                reading.start()
            for reading in readings:
                reading.join(10)
        self.assertEqual(len(answers), 2)
        self.assertEqual([('recovery' in answer) for answer in answers], [True, True])

    def test_a_live_worker_is_still_seen_and_a_second_worker_leaves_after_two_seconds(self):
        run_id, _ = self.pending()
        first = Worker(self.settings)
        self.addCleanup(first.storage.close)
        with first.exclusive():
            self.assertNotIn('recovery', self.service.get(run_id))      # a live worker: its reconciliation is coming
            second = Worker(self.settings)
            self.addCleanup(second.storage.close)
            started = time.monotonic()
            with self.assertRaisesRegex(StorageError, 'another worker holds worker.lock'):
                with second.exclusive():
                    pass
            self.assertGreaterEqual(time.monotonic() - started, 1.9)


class UnsafeEntryTests(Base):
    """MFL009 I003 (E3)."""

    def setUp(self):
        super().setUp()
        self.launcher = launcher_fake.patched(self, Path(self.tmp.name) / 'volume')

        def execute(settings, scratch, module, **kw):
            work = Path(scratch) / 'probe'
            work.mkdir()
            (work / 'probe.json').write_text('{}')
            return {'exit': 0, 'reason': None, 'asked': False, 'elapsed_seconds': 0.0, 'dir': work}
        for target, value in (('markdown_for_llms.worker.availability', lambda **kw: dict(ROUTES)),
                              ('markdown_for_llms.worker.convert', fake_convert()),
                              ('markdown_for_llms.worker.execute', execute)):
            patcher = mock.patch(target, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = mock.patch.object(worker_module.selfprobe, 'verdict', lambda report, **kw: [])
        patcher.start()
        self.addCleanup(patcher.stop)
        self.outside = Path(self.tmp.name) / 'outside.txt'
        self.outside.write_text('a file outside the archive')

    def readiness(self):
        with self.service.storage.connect() as conn:
            return json.loads(conn.execute('SELECT readiness FROM worker').fetchone()[0])

    def run_worker(self, at_first_pause):
        """`Worker.run` until its second pause: at the first one `at_first_pause()` looks and removes the entry; at
        the second the worker is asked to stop. Returns what the first pause saw and the readiness of the second."""
        worker = Worker(self.settings)
        self.addCleanup(worker.storage.close)
        seen = []

        def sleep(seconds):
            if seconds != self.settings.poll_seconds:
                return REAL_SLEEP(seconds)
            if not seen:
                seen.append(at_first_pause())
            else:
                seen.append(self.readiness())
                worker.stop = True
        with mock.patch.object(worker_module.time, 'sleep', sleep):
            worker.run()
        self.assertEqual(len(seen), 2)
        return seen[0], seen[1]

    def test_a_link_in_downloads_holds_the_publication_until_it_is_removed(self):
        run_id, attempt = self.pending()
        stray = self.root / 'downloads' / 'stray'
        stray.symlink_to(self.outside)

        def look():
            seen = (self.service.get(run_id), self.readiness())
            stray.unlink()
            return seen
        (job, held), after = self.run_worker(look)
        self.assertEqual(job['state'], 'publishing')                        # held, not interrupted
        self.assertIn('downloads/stray', job['error'])
        self.assertEqual((held['ready'], held['code']), (False, 'storage_unsafe_entry'))
        self.assertIn('downloads/stray', held['message'])
        self.assertIs(after['ready'], True)
        done = self.service.get(run_id)
        self.assertEqual((done['state'], done['attempt_id'], done['error']), ('completed', attempt, None))
        self.assertTrue(done['download_available'])

    def test_the_same_link_at_the_start_keeps_the_worker_alive_and_takes_no_job(self):
        queued = self.service.submit(io.BytesIO(PDF), 'queued.pdf')['id']
        stray = self.root / 'downloads' / 'stray'
        stray.symlink_to(self.outside)

        def look():
            seen = (self.service.get(queued)['state'], self.readiness())
            stray.unlink()
            return seen
        (state, held), after = self.run_worker(look)
        self.assertEqual(state, 'queued')                                   # no claim while the entry is there
        self.assertEqual((held['ready'], held['code']), (False, 'storage_unsafe_entry'))
        self.assertIn('downloads/stray', held['message'])
        self.assertIs(after['ready'], True)
        self.assertEqual(self.service.get(queued)['state'], 'completed')     # the worker went on by itself

    def test_a_link_inside_the_publication_still_interrupts_the_run(self):
        run_id, attempt = self.pending()
        stray = self.root / 'results' / attempt / 'original' / 'stray'
        stray.symlink_to(self.outside)

        def look():
            seen = (self.service.get(run_id), self.readiness())
            stray.unlink()
            return seen
        (job, held), after = self.run_worker(look)
        self.assertEqual(job['state'], 'interrupted')
        self.assertIn('Publication integrity failure', job['error'])
        # the entry is outside every reservation that follows: the worker waits for it to go, as for any other
        self.assertEqual((held['ready'], held['code']), (False, 'storage_unsafe_entry'))
        self.assertIn('results/%s/original/stray' % attempt, held['message'])
        self.assertIs(after['ready'], True)
        self.assertEqual(self.service.get(run_id)['state'], 'interrupted')


if __name__ == '__main__':
    unittest.main()
