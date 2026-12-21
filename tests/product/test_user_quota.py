"""The quota of a user of the archive (MFL053 tranche B, plan r2 App. F.1-F.2, E2): each file has one owner, from
the first two components of its path, and a user uses its files (each once) plus what its commitments have still to
write; the room of one conversion is checked at the start of an upload, in `Upload.finish` and at the claim, where
the commitment is taken; the quota of the archive first (`storage_quota_exceeded`), then the one of the user
(`user_quota_exceeded`, with its hint only when the quota of the user is under the one of the archive). The two
settings are operational, outside the identity of the archive, and the floor of `MDF_STORAGE_MIB` makes room for one
upload and one attempt."""
import hashlib
import io
import os
import time
import unittest
import uuid

from markdown_for_llms.capacity import CONTROL, MIB, archive_sizes, owners, records, usage
from markdown_for_llms.files import make_directory, write
from markdown_for_llms.services import Refused, Service, conversion_room
from markdown_for_llms.settings import ConfigurationError, Settings, identity_names
from markdown_for_llms.storage import CapacityError, StorageQuotaError, UserQuotaError

from tests.product.test_retention import PDF, Archive

# The identity of the settings of base, with the archive at /data: the two settings of tranche B do not change it
# (plan r2 App. F.2; the plan pins `Settings()`, whose `data_root` depends on the folder it runs from).
IDENTITY = '772c3953abde3ad14c1eddb83f34edc67ad8188c57ab51de1b2b1ef72dbb74f5'


class SettingsTests(unittest.TestCase):
    def test_the_two_settings_are_outside_the_identity(self):
        base = Settings(data_root='/data')
        self.assertEqual((base.retention_days, base.user_storage_mib), (30, 0))
        self.assertEqual(base.identity(), IDENTITY)
        changed = Settings(data_root='/data', retention_days=7, user_storage_mib=100)
        self.assertEqual(changed.identity(), IDENTITY)
        self.assertEqual(identity_names(base, changed), [])

    def test_their_bounds(self):
        for good in (dict(retention_days=0), dict(retention_days=36500), dict(user_storage_mib=0),
                     dict(user_storage_mib=20480)):
            with self.subTest(good=good):
                Settings(data_root='/data', **good)
        for bad, text in ((dict(retention_days=-1), 'retention_days'), (dict(retention_days=36501), 'Retention over'),
                          (dict(user_storage_mib=-1), 'user_storage_mib'),
                          (dict(user_storage_mib=20481), 'Quota of a user over the quota of the archive')):
            with self.subTest(bad=bad), self.assertRaisesRegex(ConfigurationError, text):
                Settings(data_root='/data', **bad)

    def test_the_floor_is_one_upload_and_one_attempt(self):
        sizes = dict(data_root='/data', upload_mib=1, output_mib=3, log_mib=1, reserve_mib=1)
        with self.assertRaisesRegex(ConfigurationError, 'Storage quota too small for one upload and one attempt'):
            Settings(storage_mib=9, **sizes)
        self.assertEqual(Settings(storage_mib=10, **sizes).storage_mib, 10)


class UserQuotaTests(Archive):
    """Upload 1 MiB, output 3, log 1: the room of one conversion is 8 MiB, the quota of the archive 64 MiB."""

    def other_user(self, name='other'):
        """A second user with a document and a queued run of its own (the product has one user: `local`)."""
        source = 'sources/%s.pdf' % uuid.uuid4().hex
        write(self.root, source, PDF)
        document, run, attempt, now = uuid.uuid4().hex, uuid.uuid4().hex, uuid.uuid4().hex, time.time()
        with self.service.storage.connect() as conn:
            conn.execute("INSERT INTO users (id, storage_mib, created, updated) VALUES (?, NULL, ?, ?)",
                         (name, now, now))
            conn.execute("INSERT INTO documents (id,name,source_path,source_sha256,source_bytes,created,owner) "
                         "VALUES (?,?,?,?,?,?,?)", (document, 'o.pdf', source, hashlib.sha256(PDF).hexdigest(),
                                                    len(PDF), now, name))
            conn.execute("INSERT INTO runs (id,document_id,attempt_id,options,state,created,updated,owner,"
                         "scope_recorded,route) VALUES (?,?,?,'{}','queued',?,?,?,0,'marker')",
                         (run, document, attempt, now, now, name))
        make_directory(self.root, 'attempts/' + attempt)
        write(self.root, 'attempts/%s/partial.md' % attempt, b'o' * 5000)
        return source, attempt

    def clean(self):
        """Nothing of a refused upload is left: no staged body, no source, no commitment."""
        self.assertEqual([p.name for p in (self.root / 'staging').iterdir() if p.name.startswith('upload-')], [])
        self.assertEqual(list((self.root / 'operations').iterdir()), [])

    def test_the_quota_of_a_user_its_exception_and_its_default(self):
        quota = self.service.quota()
        self.assertEqual({k: quota[k] for k in ('user', 'storage_mib', 'default_mib', 'effective_mib', 'limit',
                                                'global_mib', 'notice')},
                         dict(user='local', storage_mib=None, default_mib=64, effective_mib=64, limit='archive',
                              global_mib=64, notice=None))
        self.assertEqual(self.service.set_quota('local', 16)['effective_mib'], 16)
        self.assertEqual((self.service.quota()['storage_mib'], self.service.quota()['limit']), (16, 'user'))
        self.assertEqual(self.service.set_quota('local', 64)['limit'], 'archive')
        self.assertEqual(self.service.set_quota('local', None)['storage_mib'], None)
        default = Service(self.make_settings(user_storage_mib=32))
        self.addCleanup(default.storage.close)
        self.assertEqual({k: default.quota()[k] for k in ('storage_mib', 'default_mib', 'effective_mib', 'limit')},
                         dict(storage_mib=None, default_mib=32, effective_mib=32, limit='user'))
        self.assertEqual(default.set_quota('local', 48)['effective_mib'], 48)       # the exception wins
        for bad in (0, 65, -1, 1.5, '16', True, None.__class__):
            with self.subTest(bad=bad):
                self.refused('quota_invalid', self.service.set_quota, 'local', bad)
        self.refused('user_unknown', self.service.set_quota, 'nobody', 16)
        self.refused('user_unknown', self.service.quota, 'nobody')
        # a quota under the largest upload with the room of its conversion is accepted, with a notice
        self.assertIn('no upload of the largest size', self.service.set_quota('local', 9)['notice'])
        self.assertIsNone(self.service.set_quota('local', 10)['notice'])

    def test_the_usage_of_a_user_is_its_files_once_and_its_commitments(self):
        job = self.completed()
        attempt = self.service.storage.get(job['id'])['attempt_id']
        other_source, other_attempt = self.other_user()
        storage = self.service.storage
        mine, system = uuid.uuid4().hex, uuid.uuid4().hex
        with storage.reservation('upload', 2 * MIB, mine, ('staging/upload-' + mine, 'sources/%s.pdf' % mine),
                                 owner='local'), \
                storage.reservation('upload', 2 * MIB, system, ('staging/upload-' + system,
                                                                'sources/%s.pdf' % system)), \
                storage.reservation('control', MIB, None, ('results/' + attempt,), owner='local'):
            for token in (mine, system):
                make_directory(self.root, 'staging/upload-' + token)
            write(self.root, 'staging/upload-%s/body' % mine, b'm' * 3000)
            write(self.root, 'staging/upload-%s/body' % system, b's' * 7000)
            found = archive_sizes(storage)
            found_records = records(storage)
            self.assertEqual(sorted((record.get('owner') for record in found_records), key=str),
                             [None, 'local', 'local'])
            of = owners(storage, found, found_records)
            self.assertEqual(of[storage.get(job['id'])['source_path']], 'local')
            self.assertEqual(of['downloads/%s.zip' % attempt], 'local')
            self.assertEqual(of['downloads/%s.json' % attempt], 'local')
            self.assertEqual({of[p] for p in found if p.startswith('results/%s/' % attempt)}, {'local'})
            self.assertEqual(of['staging/upload-%s/body' % mine], 'local')
            self.assertIsNone(of['staging/upload-%s/body' % system])
            self.assertEqual(of[other_source], 'other')
            self.assertEqual(of['attempts/%s/partial.md' % other_attempt], 'other')
            for name in ('archive.sqlite3', 'identity.json'):
                self.assertIsNone(of[name])
            self.assertTrue(all(of[p] is None for p in found if p.startswith('operations/')))
            results = sum(size for p, size in found.items() if p.startswith('results/%s/' % attempt))
            left = (2 * MIB - 3000) + max(0, MIB - results)
            files = sum(size for p, size in found.items() if of[p] == 'local')
            used, total = usage(storage, 'local', found)
            self.assertEqual(used, files + left)                   # each file once, though two paths name it
            self.assertEqual(total, sum(found.values()) + left + 2 * MIB - 7000)
            self.assertEqual(usage(storage, 'other', found)[0], len(PDF) + 5000)
            view = self.service.quota()
            self.assertGreaterEqual(view['global_used_bytes'], view['used_bytes'])

    def test_refused_at_the_start_of_an_upload(self):
        self.service.set_quota('local', 9)        # 1 MiB of upload and 8 of room do not fit in 9 MiB with the rest
        with self.assertRaises(UserQuotaError) as raised:
            self.service.submit(io.BytesIO(PDF), 'a.pdf')
        self.assertEqual(raised.exception.code, 'user_quota_exceeded')
        self.assertEqual(str(raised.exception),
                         'Archive quota of the user local: 0.0 of 9.0 MiB used; this upload needs 2 MiB and the room '
                         'of one conversion (8 MiB). Free space with mdf delete or mdf unpin, or raise it with mdf '
                         'quota --storage-mib N')
        self.clean()
        self.assertEqual(list((self.root / 'sources').iterdir()), [])
        self.service.set_quota('local', 10)
        self.assertEqual(self.service.submit(io.BytesIO(PDF), 'a.pdf')['state'], 'queued')

    def test_refused_in_finish_with_the_size_received(self):
        for fault in ('user', 'archive'):
            with self.subTest(fault=fault):
                before = len(self.service.list())
                with self.service.upload('a.pdf') as receiver:
                    receiver.write(PDF)
                    if fault == 'user':
                        # between the start and the end of the body the quota went down: the room of the conversion
                        # (8 MiB) and the body no longer fit in it
                        Service(self.settings).set_quota('local', 8)
                        expected = UserQuotaError
                    else:
                        total = self.service.storage.capacity()
                        write(self.root, 'fixture-padding', b'x' * (64 * MIB - total - conversion_room(self.settings)
                                                                    - CONTROL + 4096))
                        expected = StorageQuotaError
                    with self.assertRaises(expected) as raised:
                        receiver.finish()
                self.assertIn('; this upload needs the room of one conversion (8 MiB). Free space',
                              str(raised.exception))
                self.clean()
                self.assertEqual(len(self.service.list()), before)
                self.service.set_quota('local', None)
                (self.root / 'fixture-padding').unlink(missing_ok=True)

    def test_refused_at_the_claim_where_the_commitment_is_taken(self):
        for fault, code in (('user', 'user_quota_exceeded'), ('archive', 'storage_quota_exceeded')):
            with self.subTest(fault=fault):
                job = self.service.submit(io.BytesIO(PDF), '%s.pdf' % fault)
                if fault == 'user':
                    self.service.set_quota('local', 8)
                else:
                    total = self.service.storage.capacity()
                    write(self.root, 'fixture-padding', b'x' * (64 * MIB - total - conversion_room(self.settings)
                                                                - CONTROL))
                worker = self.worker()
                row = worker.claim()
                self.assertEqual(row['id'], job['id'])
                worker.process(row)
                failed = self.service.get(job['id'])
                self.assertEqual(failed['state'], 'failed')
                self.assertTrue(failed['error'].startswith(code + ': '), failed['error'])
                self.assertIn('this conversion needs 9 MiB', failed['error'])
                self.assertEqual(list((self.root / 'operations').iterdir()), [])
                self.assertFalse((self.root / 'attempts' / row['attempt_id']).exists())
                self.service.set_quota('local', None)
                (self.root / 'fixture-padding').unlink(missing_ok=True)

    def test_the_two_codes_and_the_hint_only_under_the_archive(self):
        """With the quotas of base the quota of the archive is always met first (CNB-1.2): its message tells
        `mdf configure`; the one of a user tells `mdf quota` only when its quota is under the one of the archive."""
        total = self.service.storage.capacity()
        write(self.root, 'fixture-padding', b'x' * (64 * MIB - total - CONTROL - 4 * MIB))
        with self.assertRaises(StorageQuotaError) as raised:
            self.service.submit(io.BytesIO(PDF), 'a.pdf')
        text = str(raised.exception)
        self.assertEqual(raised.exception.code, 'storage_quota_exceeded')
        self.assertIsInstance(raised.exception, CapacityError)
        self.assertTrue(text.startswith('Storage quota of the archive: '), text)
        self.assertIn('(the database and its journal included); this upload needs 2 MiB and the room of one '
                      'conversion (8 MiB). Free space with mdf delete or mdf unpin, or raise MDF_STORAGE_MIB with mdf '
                      'configure, with the product stopped', text)
        self.assertNotIn('mdf quota', text)
        (self.root / 'fixture-padding').unlink()
        self.service.set_quota('local', 9)
        with self.assertRaises(UserQuotaError) as raised:
            self.service.submit(io.BytesIO(PDF), 'a.pdf')
        self.assertTrue(str(raised.exception).endswith(', or raise it with mdf quota --storage-mib N'))
        self.clean()


if __name__ == '__main__':
    unittest.main()
