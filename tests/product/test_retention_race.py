"""The races of a removal (MFL053 tranche B, plan r2 App. F.7), each repeated `ROUNDS` times: two threads, each with
its own service (its own connections and descriptors: `flock` is per descriptor), started together by a barrier;
the clock of the sweep is given (`Worker.sweep(now)`).

1. a removal against a retry of the same run: never a queued run whose source was removed;
2. a removal against the ZIP: either a whole ZIP or `run_removed`, the bundle never `invalid`;
3. a removal against a pin: in the end either pinned and kept, or removed and not pinned;
4. a removal against a conversion of the same document: the source of a running run stays and the conversion ends
   (with the fake engine of the worker tests);
5. two removals together (the worker and `mdf delete`): one removal, no error;
6. two uploads of the same user with room for one only (E2): one passes, and the usage never exceeds the quota."""
import io
import threading
from unittest.mock import patch
import zipfile

from markdown_for_llms.capacity import MIB, usage
from markdown_for_llms.services import Refused, Service
from markdown_for_llms.storage import CapacityError

from engine_fake import fake_convert
from tests.product.test_retention import DAY, PDF, Archive

ROUNDS = 200


class RaceTests(Archive):
    def setUp(self):
        super().setUp()
        self.one, self.two = Service(self.settings), Service(self.settings)
        self.addCleanup(self.one.storage.close)
        self.addCleanup(self.two.storage.close)
        self.converter = self.worker()

    def together(self, first, second):
        """Run the two calls at the same time; returns their (outcome, value) pairs: ('ok', result) or
        ('refused', code) for a refusal with a code (a `Refused`, a quota). Any other exception fails the test."""
        barrier, results, errors = threading.Barrier(2), [None, None], []

        def run(index, call):
            try:
                barrier.wait(10)
                try:
                    results[index] = ('ok', call())
                except (Refused, CapacityError) as exc:
                    if exc.code is None:
                        raise
                    results[index] = ('refused', exc.code)
            except BaseException as exc:             # reported by the main thread
                errors.append(exc)
        threads = [threading.Thread(target=run, args=(i, call)) for i, call in enumerate((first, second))]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(60)
        self.assertFalse(any(thread.is_alive() for thread in threads), 'a thread of the race hangs')
        if errors:
            raise errors[0]
        return results

    def ended(self, name='r.pdf'):
        """A run that has ended without a conversion: cancelled while queued (it keeps its source)."""
        job = self.service.submit(io.BytesIO(PDF), name)
        return self.service.cancel(job['id'])

    def published(self, name='z.pdf'):
        job = self.service.submit(io.BytesIO(PDF), name)
        row = self.converter.claim()
        self.assertEqual(row['id'], job['id'])
        self.publish(self.converter, row)
        return job

    def source_kept(self, run_id):
        row = self.service.storage.get(run_id)
        return row['source_removed'] is None and (self.root / row['source_path']).is_file()

    def test_1_a_removal_against_a_retry_of_the_same_run(self):
        for _ in range(ROUNDS):
            job = self.ended()
            retried, removed = self.together(lambda: self.one.retry(job['id']), lambda: self.two.delete(job['id']))
            self.assertTrue(retried[0] == 'ok' or retried == ('refused', 'run_removed'), retried)
            self.assertEqual(removed[0], 'ok')
            if retried[0] == 'ok':
                self.assertTrue(self.source_kept(retried[1]['id']))
                self.service.cancel(retried[1]['id'])
            with self.service.storage.connect() as conn:
                self.assertEqual(conn.execute(
                    "SELECT count(*) FROM runs r JOIN documents d ON d.id=r.document_id WHERE r.state='queued' AND "
                    "(d.source_removed IS NOT NULL OR r.removed IS NOT NULL)").fetchone()[0], 0)

    def test_2_a_removal_against_the_zip(self):
        for _ in range(ROUNDS):
            job = self.published()
            bundle = self.service.storage.get(job['id'])['bundle']
            self.assertIn(bundle, ('ready', 'unchecked'))

            def download():
                with self.one.bundle(job['id']).stream as stream:
                    return stream.read()
            zipped, removed = self.together(download, lambda: self.two.delete(job['id']))
            self.assertEqual(removed[0], 'ok')
            if zipped[0] == 'ok':
                with zipfile.ZipFile(io.BytesIO(zipped[1])) as archive:
                    self.assertIsNone(archive.testzip())
                    self.assertEqual(archive.read('source/document.pdf'), PDF)
            else:
                self.assertEqual(zipped, ('refused', 'run_removed'))
            row = self.service.storage.get(job['id'])
            self.assertEqual((row['removed'], row['bundle']), ('deleted', bundle))

    def test_3_a_removal_against_a_pin(self):
        for _ in range(ROUNDS):
            job = self.ended()
            pinned, removed = self.together(lambda: self.one.pin(job['id']), lambda: self.two.delete(job['id']))
            row = self.service.storage.get(job['id'])
            if row['removed'] is None:
                self.assertEqual((row['pinned'], pinned[0], removed), (1, 'ok', ('refused', 'run_pinned')))
                self.service.pin(job['id'], False)
                self.service.delete(job['id'])
            else:
                self.assertEqual((row['pinned'], pinned, removed[0]), (0, ('refused', 'run_removed'), 'ok'))

    def test_4_a_removal_against_a_conversion_of_the_same_document(self):
        with patch('markdown_for_llms.worker.convert', side_effect=fake_convert()), \
                patch('markdown_for_llms.worker.execute', return_value={'exit': 1, 'reason': 'synthetic'}):
            for index in range(ROUNDS):
                ended = self.ended()
                running = self.service.retry(ended['id'])
                row = self.converter.claim()
                self.assertEqual(row['id'], running['id'])
                remove = (lambda: self.two.delete(ended['id'])) if index % 2 else (
                    lambda: self.two.remove_run(ended['id'], 'expired', skip_busy=True, system=True))
                converted, removed = self.together(lambda: self.converter.process(row), remove)
                self.assertEqual((converted[0], removed[0]), ('ok', 'ok'))
                self.assertIsNotNone(self.service.storage.get(ended['id'])['removed'])
                done = self.service.get(running['id'])
                self.assertEqual((done['state'], done['archive']), ('completed', 'kept'))
                self.assertTrue(self.source_kept(running['id']))
                self.service.verified_files(running['id'])
                self.service.delete(running['id'])
                self.assertFalse(self.source_kept(running['id']))

    def test_5_two_removals_together(self):
        self.since(0)
        sweeper = self.worker()
        for _ in range(ROUNDS):
            job = self.ended()
            later = self.finished(job) + 31 * DAY
            swept, deleted = self.together(lambda: sweeper.sweep(later), lambda: self.two.delete(job['id']))
            self.assertEqual(swept[0], 'ok')
            by_sweep = swept[1] == [job['id']]
            if by_sweep:
                self.assertEqual(deleted, ('refused', 'run_removed'))
            else:
                self.assertEqual((swept[1], deleted[0], deleted[1]['archive']), ([], 'ok', 'deleted'))
            self.assertEqual(self.service.storage.get(job['id'])['removed'], 'expired' if by_sweep else 'deleted')
            self.assertFalse(self.source_kept(job['id']))

    def test_6_two_uploads_of_the_same_user_with_room_for_one(self):
        """E2: the quota of the user is 10 MiB, an upload is of 1 MiB (its commitment 1 MiB and 68 KiB) and the room
        of its conversion 8 MiB. The first upload stops after its body while the second tries: the bytes the first
        has still to write count for the user, so the second is refused, and the first passes with the size it
        received. The roles alternate from round to round."""
        self.service.set_quota('local', 10)
        quota = 10 * MIB
        body = PDF + b'x' * (MIB - len(PDF) - 100)
        for index in range(ROUNDS):
            written, tried = threading.Event(), threading.Event()
            services = (self.one, self.two) if index % 2 else (self.two, self.one)

            def paused():
                with services[0].upload('a%d.pdf' % index) as receiver:
                    receiver.write(body)
                    written.set()
                    self.assertTrue(tried.wait(10))
                    self.assertLessEqual(usage(services[0].storage, 'local')[0], quota)
                    return receiver.finish()

            def second():
                try:
                    self.assertTrue(written.wait(10))
                    return services[1].submit(io.BytesIO(body), 'b%d.pdf' % index)
                finally:
                    tried.set()
            first, other = self.together(paused, second)
            self.assertEqual((first[0], other), ('ok', ('refused', 'user_quota_exceeded')))
            self.assertLessEqual(usage(self.service.storage, 'local')[0], quota)
            self.service.cancel(first[1]['id'])
            self.service.delete(first[1]['id'])
            self.assertLess(usage(self.service.storage, 'local')[0], MIB)
        self.assertEqual(self.service.list(), [])
