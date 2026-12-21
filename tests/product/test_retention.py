"""The retention and the removal of the conversions (MFL053 tranche B, plan r2 §7 and App. F.3-F.4; E6, E11, D2):
a run that has ended and is not pinned expires `MDF_RETENTION_DAYS` after its end, never in the first days after the
upgrade (`retention_since`, text read as a number) nor after the retention is switched on again; a pinned run stays;
a source goes with the last run of its document; a run whose attempt the worker still holds is left (`run_busy`); a
crash between the transaction and the files is resumed by the next sweep, which with the retention off still runs
(E11), and the probe folders of the workers of before go under the four constraints of D2.

`Archive` is the base of the tests of tranche B on an archive of their own: small sizes, runs published as the
worker publishes them, without the engine (as `test_product.ProductTests.completed`)."""
import io
import os
from pathlib import Path
import sqlite3
import tempfile
import time
import unittest
from unittest.mock import patch
import uuid

from markdown_for_llms.files import identify, write, write_json
from markdown_for_llms.services import Refused, Service
from markdown_for_llms.settings import Settings
from markdown_for_llms.worker import Worker

PDF = b'%PDF-1.4\nsynthetic retention input\n'
DAY = 86400


class Archive(unittest.TestCase):
    """An archive of its own (upload 1 MiB, output 3, log 1, quota 64 MiB) and runs published without the engine."""
    SIZES = dict(upload_mib=1, output_mib=3, log_mib=1, storage_mib=64, reserve_mib=1)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.settings = self.make_settings()
        self.service = Service(self.settings)
        self.addCleanup(self.service.storage.close)
        self.root = self.service.storage.root

    def make_settings(self, **changes):
        return Settings(data_root=self.temp.name + '/data', model_root=self.temp.name + '/models',
                        **dict(self.SIZES, **changes))

    def worker(self, **changes):
        worker = Worker(self.make_settings(**changes) if changes else self.settings)
        self.addCleanup(worker.storage.close)
        return worker

    def publish(self, worker, row, raw='hello'):
        """What the worker writes for a job that converted `raw`, then its publication (no gallery)."""
        scratch = worker.storage.root / 'attempts' / row['attempt_id']
        original = scratch / 'original'
        original.mkdir(parents=True)
        write(original, 'document.md', raw.encode())
        write_json(scratch, 'engine.json', {'inventory': [identify(original, 'document.md')],
                                            'inventory_complete': True})
        with patch('markdown_for_llms.worker.execute',
                   return_value={'exit': 1, 'reason': 'synthetic gallery unavailable'}):
            worker.publish(row, scratch, {'test': 'mock'}, {'elapsed_seconds': 0})

    def completed(self, name='a.pdf', body=PDF, raw='hello', retry_of=None, zip=True):
        """A run completed with its bundle and, with `zip`, its ZIP already built."""
        job = self.service.retry(retry_of) if retry_of else self.service.submit(io.BytesIO(body), name)
        worker = self.worker()
        row = worker.claim()
        self.assertEqual(row['id'], job['id'])
        self.publish(worker, row, raw)
        if zip:
            self.service.bundle(job['id']).stream.close()
        return self.service.get(job['id'])

    def files(self, job):
        """{path: exists} of the files of a run and of the source of its document."""
        row = self.service.storage.get(job['id'])
        a = row['attempt_id']
        return {name: os.path.lexists(self.root / name) for name in
                ('results/' + a, 'downloads/' + a + '.zip', 'downloads/' + a + '.json', row['source_path'])}

    def since(self, value):
        """`retention_since` of the archive, as 006.sql writes it: a number in text."""
        with self.service.storage.connect() as conn:
            conn.execute("UPDATE metadata SET value=? WHERE key='retention_since'", ('%.3f' % value,))

    def finished(self, job):
        return self.service.storage.get(job['id'])['finished']

    def refused(self, code, call, *args, **kwargs):
        with self.assertRaises(Refused) as raised:
            call(*args, **kwargs)
        self.assertEqual(raised.exception.code, code)
        return raised.exception


class RetentionTests(Archive):
    def test_a_run_expires_after_its_days_and_a_pinned_one_stays(self):
        old, pinned = self.completed(), self.completed(name='b.pdf')
        self.service.pin(pinned['id'])
        end = max(self.finished(old), self.finished(pinned))
        self.since(end - DAY)
        worker = self.worker()
        self.assertEqual(worker.sweep(end + 29 * DAY), [])
        self.assertEqual(worker.sweep(end + 31 * DAY), [old['id']])
        gone = self.service.get(old['id'])
        self.assertEqual((gone['archive'], gone['download_available'], gone['expires_at'], gone['pinned']),
                         ('expired', False, None, False))
        self.assertIsNotNone(gone['removed_at'])
        self.assertIn(' — expired: source and result removed', gone['message'])
        self.assertEqual(self.files(old), dict.fromkeys(self.files(old), False))
        self.assertEqual(self.files(pinned), dict.fromkeys(self.files(pinned), True))
        kept = self.service.get(pinned['id'])
        self.assertEqual((kept['archive'], kept['pinned'], kept['expires_at']), ('kept', True, None))
        self.assertEqual([job['id'] for job in self.service.list()], [pinned['id']])
        for call in (self.service.bundle, self.service.retry, self.service.verified_files):
            with self.subTest(call=call.__name__):
                self.refused('run_removed', call, old['id'])
        self.refused('run_removed', self.service.pin, old['id'])
        # unpinned, it expires at the next sweep
        self.service.pin(pinned['id'], False)
        self.assertEqual(worker.sweep(end + 31 * DAY), [pinned['id']])

    def test_the_end_or_the_start_of_the_retention_whichever_is_later(self):
        job = self.completed()
        since = float(self.service.storage.metadata()['retention_since'])
        self.assertEqual(job['expires_at'], max(self.finished(job), since) + 30 * DAY)
        self.since(self.finished(job) + 5 * DAY)                 # an archive upgraded 5 days after the run ended
        self.assertAlmostEqual(self.service.get(job['id'])['expires_at'], self.finished(job) + 35 * DAY, places=2)
        self.assertIsNone(self.worker(retention_days=0).service.get(job['id'])['expires_at'])

    def test_nothing_expires_in_the_first_days_after_the_upgrade(self):
        """E6: `retention_since` is text; read as a number in Python, a run that ended before the upgrade expires
        `days` after the upgrade, not after its end."""
        job = self.completed()
        with sqlite3.connect(self.root / 'archive.sqlite3') as conn:
            self.assertEqual(conn.execute("SELECT typeof(value) FROM metadata WHERE key='retention_since'").fetchone(),
                             ('text',))
        conn.close()
        end = self.finished(job)
        self.since(end + 10 * DAY)
        worker = self.worker()
        self.assertEqual(worker.sweep(end + 31 * DAY), [])        # its end is past the bound, the upgrade is not
        self.assertEqual(worker.sweep(end + 39 * DAY), [])
        self.assertEqual(worker.sweep(end + 41 * DAY), [job['id']])

    def test_the_retention_switched_on_again_counts_from_then(self):
        job = self.completed()
        end = self.finished(job)
        self.since(end - DAY)
        self.assertEqual(self.worker(retention_days=0).sweep(end + 100 * DAY), [])
        self.assertEqual(self.service.storage.metadata()['retention_days'], '0')
        on = self.worker()
        later = end + 100 * DAY
        self.assertEqual(on.sweep(later), [])                      # the grace starts now
        meta = self.service.storage.metadata()
        self.assertAlmostEqual(float(meta['retention_since']), later, places=2)
        self.assertEqual(meta['retention_days'], '30')
        self.assertEqual(on.sweep(later + 29 * DAY), [])
        self.assertEqual(on.sweep(later + 31 * DAY), [job['id']])

    def test_with_the_retention_off_the_sweep_resumes_the_removals_and_the_probes(self):
        """E11: a removal whose transaction committed and whose files a crash left, and the probe folder of a worker
        of before, both go at the sweep of a worker with `MDF_RETENTION_DAYS=0`."""
        job = self.completed()
        with patch.object(Service, 'remove_files', side_effect=OSError(5, 'synthetic crash')):
            with self.assertRaises(OSError):
                self.service.delete(job['id'])
        self.assertEqual(self.service.get(job['id'])['archive'], 'deleted')
        self.assertTrue(any(self.files(job).values()))
        probe = self.root / 'staging' / ('worker-' + uuid.uuid4().hex)
        probe.mkdir()
        (probe / 'probe.json').write_bytes(b'{}')
        self.assertEqual(self.worker(retention_days=0).sweep(), [])
        self.assertEqual(self.files(job), dict.fromkeys(self.files(job), False))
        self.assertFalse(probe.exists())
        with sqlite3.connect(self.root / 'archive.sqlite3') as conn:
            self.assertIsNotNone(conn.execute('SELECT source_removed FROM documents').fetchone()[0])
        conn.close()

    def test_a_source_goes_with_the_last_run_of_its_document(self):
        first = self.completed()
        second = self.completed(retry_of=first['id'])
        source = self.root / self.service.storage.get(first['id'])['source_path']
        entry = self.service.delete(first['id'])
        self.assertEqual((entry['id'], entry['archive'], entry['route']), (first['id'], 'deleted', 'marker'))
        self.assertTrue(source.exists())
        self.assertIsNone(self.service.storage.get(second['id'])['source_removed'])
        self.refused('run_removed', self.service.retry, first['id'])
        self.service.delete(second['id'])
        self.assertFalse(source.exists())
        self.assertIsNotNone(self.service.storage.get(second['id'])['source_removed'])
        self.refused('run_removed', self.service.delete, second['id'])

    def test_what_refuses_a_deletion(self):
        done = self.completed(name='d.pdf')
        queued = self.service.submit(io.BytesIO(PDF), 'q.pdf')
        self.refused('run_not_terminal', self.service.delete, queued['id'])
        self.service.pin(done['id'])
        self.refused('run_pinned', self.service.delete, done['id'])
        self.assertEqual(self.files(done), dict.fromkeys(self.files(done), True))
        with self.assertRaisesRegex(Exception, 'Run not found'):
            self.service.delete('no-such-run')

    def test_a_run_whose_attempt_the_worker_holds_is_busy(self):
        """B1: a commitment kept until Docker attests the end of the containers of the attempt; the user is told
        `run_busy`, the sweep leaves the run to the next one."""
        job = self.completed()
        attempt = self.service.storage.get(job['id'])['attempt_id']
        context = self.service.storage.reservation('worker', 4 * 1048576, attempt,
                                                   ('attempts/' + attempt, 'results/' + attempt))
        kept = context.__enter__().keep()
        context.__exit__(None, None, None)
        self.addCleanup(lambda: kept.close())
        self.refused('run_busy', self.service.delete, job['id'])
        self.since(self.finished(job) - DAY)
        worker = self.worker()
        self.assertEqual(worker.sweep(self.finished(job) + 31 * DAY), [])
        self.assertEqual(self.service.get(job['id'])['archive'], 'kept')
        kept.close()
        self.assertEqual(worker.sweep(self.finished(job) + 31 * DAY), [job['id']])

    def test_the_probe_folders_of_the_workers_of_before(self):
        """D2: only a folder (by `lstat`) named `worker-<hex32>[-n]`, of a token other than the one of the worker,
        that no record of `operations/` names, goes with its tree."""
        worker = self.worker()
        staging = self.root / 'staging'
        stale = [staging / ('worker-' + uuid.uuid4().hex), staging / ('worker-%s-2' % uuid.uuid4().hex)]
        for folder in stale:
            folder.mkdir()
            (folder / 'probe.json').write_bytes(b'{}')
        named = uuid.uuid4().hex
        kept = [staging / ('worker-' + worker.token), staging / ('worker-%s-1' % worker.token),
                staging / ('worker-' + named), staging / 'worker-x', staging / ('worker-' + 'A' * 32),
                staging / ('upload-' + uuid.uuid4().hex), staging / ('worker-%s-' % uuid.uuid4().hex)]
        for folder in kept:
            folder.mkdir()
        outside = Path(self.temp.name) / 'outside'
        outside.mkdir()
        (outside / 'keep.txt').write_bytes(b'kept')
        link = staging / ('worker-' + uuid.uuid4().hex)
        link.symlink_to(outside, target_is_directory=True)
        plain = staging / ('worker-' + uuid.uuid4().hex)
        plain.write_bytes(b'a file')
        record = 'operations/lease-' + uuid.uuid4().hex + '.json'
        write_json(self.root, record, {'token': named, 'kind': 'worker', 'budget': 4096,
                                       'paths': ['staging/worker-' + named], 'owner': None})
        try:
            with self.service.storage.lock('admission.lock'):
                removed = worker.stale_probes()
        finally:
            link.unlink()
            plain.unlink()
            (self.root / record).unlink()
        self.assertEqual(removed, sorted('staging/' + folder.name for folder in stale))
        self.assertFalse(any(folder.exists() for folder in stale))
        self.assertTrue(all(folder.is_dir() for folder in kept))
        self.assertEqual((outside / 'keep.txt').read_bytes(), b'kept')

    def test_the_sweep_runs_at_the_start_and_then_once_an_hour(self):
        worker = self.worker()
        with patch.object(Worker, 'sweep', return_value=[]) as sweep, \
                patch.object(Worker, 'ready', return_value=None), patch.object(Worker, 'heartbeat'):
            worker.turn()
            worker.turn()
            self.assertEqual(sweep.call_count, 1)
            worker._swept_at -= 3601
            worker.turn()
            self.assertEqual(sweep.call_count, 2)


if __name__ == '__main__':
    unittest.main()
