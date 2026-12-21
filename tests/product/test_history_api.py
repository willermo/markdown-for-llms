"""The history, the pin, the deletion and the quota through the API and the CLI (MFL053 tranche B, plan r2 App. F.6,
E7, E10): the entries of a user alone (`owner = ?`), the newest first, with their filters (`since` included,
`until` excluded) and a cursor bound to them; `/api/v1/runs` without the removed runs; every write behind the
origin and the CSRF token; every refusal a 409 with its code and its message."""
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import time
import unittest
import uuid

from fastapi.testclient import TestClient

from markdown_for_llms.api import create_app
from markdown_for_llms.capacity import CONTROL, MIB
from markdown_for_llms.cli import main
from markdown_for_llms.files import write
from markdown_for_llms.services import REFUSALS, Service
from markdown_for_llms.storage import OWNER

from tests.product.test_formats_product import SAMPLES
from tests.product.test_retention import PDF, Archive

ENTRY = {'id', 'document_id', 'name', 'format', 'route', 'gpu_preset', 'retry_of', 'error', 'state', 'bundle',
         'quality', 'archive', 'pinned', 'created', 'finished', 'removed_at', 'expires_at', 'source_bytes',
         'result_bytes', 'gpu'}


class Api(Archive):
    def setUp(self):
        super().setUp()
        self.client = TestClient(create_app(self.settings), base_url='http://127.0.0.1:%d' % self.settings.port)
        self.headers = {'origin': 'http://127.0.0.1:%d' % self.settings.port,
                        'x-mdf-csrf': self.client.get('/api/v1/session').json()['csrf']}

    def call(self, method, url, **kwargs):
        return self.client.request(method, url, headers=dict(self.headers, **kwargs.pop('headers', {})), **kwargs)

    def history(self, **query):
        response = self.client.get('/api/v1/history', params=query)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def ids(self, **query):
        return [entry['id'] for entry in self.history(**query)['items']]

    def created(self, job, value):
        with self.service.storage.connect() as conn:
            conn.execute('UPDATE runs SET created=? WHERE id=?', (value, job['id']))

    def code(self, response, code, message=None):
        self.assertEqual((response.status_code, response.json()),
                         (409, {'error': REFUSALS[code] if message is None else message, 'code': code}))


class HistoryTests(Api):
    def test_the_shape_of_an_entry(self):
        job = self.completed()
        body = self.history()
        self.assertEqual((len(body['items']), body['next']), (1, None))
        entry = body['items'][0]
        self.assertEqual(set(entry), ENTRY)
        row = self.service.storage.get(job['id'])
        self.assertEqual({k: entry[k] for k in ('id', 'document_id', 'name', 'format', 'route', 'gpu_preset',
                                                'retry_of', 'error', 'state', 'bundle', 'quality', 'archive',
                                                'pinned', 'removed_at', 'source_bytes', 'result_bytes', 'gpu')},
                         dict(id=job['id'], document_id=job['document_id'], name='a.pdf', format='pdf', route='marker',
                              gpu_preset=None, retry_of=None, error=None, state='completed', bundle=job['bundle'],
                              quality='unverified', archive='kept', pinned=False, removed_at=None,
                              source_bytes=len(PDF), result_bytes=len('hello'), gpu=None))
        self.assertEqual((entry['created'], entry['finished']), (row['created'], row['finished']))
        self.assertAlmostEqual(entry['expires_at'], max(row['finished'], self.service.retention_since()) + 30 * 86400,
                               places=2)
        self.service.delete(job['id'])
        entry = self.history()['items'][0]
        self.assertEqual((entry['archive'], entry['expires_at'], entry['result_bytes']), ('deleted', None, 5))
        self.assertIsNotNone(entry['removed_at'])

    def test_the_filters_since_included_and_until_excluded(self):
        jobs = [self.completed(name='%d.pdf' % i) for i in range(3)]
        name, body = SAMPLES['txt']
        text = self.service.submit(io.BytesIO(body), name)
        for job, value in zip(jobs + [text], (1000.0, 2000.0, 3000.0, 4000.0)):
            self.created(job, value)
        self.service.delete(jobs[0]['id'])
        a, b, c, t = jobs[0]['id'], jobs[1]['id'], jobs[2]['id'], text['id']
        self.assertEqual(self.ids(), [t, c, b, a])
        self.assertEqual(self.ids(since=2000), [t, c, b])
        self.assertEqual(self.ids(until=2000), [a])
        self.assertEqual(self.ids(since=1000, until=3000), [b, a])
        self.assertEqual(self.ids(since='1999.5', until='2000.5'), [b])
        self.assertEqual(self.ids(state='queued'), [t])
        self.assertEqual(self.ids(state='completed'), [c, b, a])
        self.assertEqual(self.ids(route='text'), [t])
        self.assertEqual(self.ids(route='marker', archive='kept'), [c, b])
        self.assertEqual(self.ids(archive='deleted'), [a])
        self.assertEqual(self.ids(archive='expired'), [])

    def test_pages_and_a_cursor_bound_to_its_filters(self):
        jobs = [self.service.submit(io.BytesIO(PDF + bytes([i])), '%d.pdf' % i) for i in range(5)]
        for job in jobs:
            self.created(job, 1000.0)                     # one instant: the id decides the order
        expected = sorted((job['id'] for job in jobs), reverse=True)
        first = self.history(limit=2)
        self.assertEqual([e['id'] for e in first['items']], expected[:2])
        second = self.history(limit=2, before=first['next'])
        self.assertEqual([e['id'] for e in second['items']], expected[2:4])
        third = self.history(limit=2, before=second['next'])
        self.assertEqual(([e['id'] for e in third['items']], third['next']), (expected[4:], None))
        self.assertEqual(self.ids(limit=200), expected)
        # the cursor of a page is of its filters: with others it is refused
        self.code(self.client.get('/api/v1/history', params=dict(limit=2, before=first['next'], state='queued')),
                  'history_invalid')
        bad = [dict(limit=0), dict(limit=201), dict(limit='abc'), dict(limit='2.0'), dict(state='bogus'),
               dict(route='nope'), dict(archive='gone'), dict(since='x'), dict(since='nan'), dict(until='inf'),
               dict(since=2000, until=2000), dict(since=3000, until=2000), dict(before='not-a-cursor'),
               dict(before='e30'), dict(other=1)]
        for query in bad:
            with self.subTest(query=query):
                self.code(self.client.get('/api/v1/history', params=query), 'history_invalid')

    def test_the_history_and_the_runs_of_the_user_alone(self):
        mine = self.completed()
        other = self.other_run()
        self.assertEqual(self.ids(), [mine['id']])
        self.assertEqual([job['id'] for job in self.client.get('/api/v1/runs').json()], [mine['id']])
        for method, url in (('GET', '/api/v1/runs/%s' % other), ('POST', '/api/v1/runs/%s/pin' % other),
                            ('DELETE', '/api/v1/runs/%s' % other), ('GET', '/api/v1/runs/%s/bundle' % other)):
            with self.subTest(method=method, url=url):
                response = self.call(method, url)
                self.assertEqual((response.status_code, response.json()), (409, {'error': 'Run not found'}))
        with self.service.storage.connect() as conn:
            self.assertEqual(conn.execute('SELECT pinned, removed FROM runs WHERE id=?', (other,)).fetchone()[:],
                             (0, None))

    def other_run(self):
        """A queued run of a second user, written as schema 6 accepts it."""
        source = 'sources/%s.pdf' % uuid.uuid4().hex
        write(self.root, source, PDF)
        document, run, now = uuid.uuid4().hex, uuid.uuid4().hex, time.time()
        with self.service.storage.connect() as conn:
            conn.execute("INSERT INTO users (id, storage_mib, created, updated) VALUES ('other', NULL, ?, ?)",
                         (now, now))
            conn.execute("INSERT INTO documents (id,name,source_path,source_sha256,source_bytes,created,owner) "
                         "VALUES (?,?,?,?,?,?,'other')", (document, 'o.pdf', source, hashlib.sha256(PDF).hexdigest(),
                                                          len(PDF), now))
            conn.execute("INSERT INTO runs (id,document_id,attempt_id,options,state,created,updated,owner,"
                         "scope_recorded,route) VALUES (?,?,?,'{}','queued',?,?,'other',0,'marker')",
                         (run, document, uuid.uuid4().hex, now, now))
        return run


class OwnerTests(Archive):
    def test_the_same_key_of_two_users_names_two_runs(self):
        """C-OWNER: an idempotency key is of its user. A second user of schema 6 and a service of that user, in this
        test alone (the product has no authentication: every request is of `local`)."""
        now = time.time()
        with self.service.storage.connect() as conn:
            conn.execute("INSERT INTO users (id, storage_mib, created, updated) VALUES ('other', NULL, ?, ?)",
                         (now, now))
        other = Service(self.settings)
        self.addCleanup(other.storage.close)
        other.owner = 'other'
        mine = self.service.submit(io.BytesIO(PDF), 'a.pdf', key='same')
        self.assertIsNone(other.previous('same'))
        theirs = other.submit(io.BytesIO(PDF + b'2'), 'b.pdf', key='same')
        self.assertNotEqual(theirs['id'], mine['id'])
        rows = [self.service.storage.get(job['id']) for job in (mine, theirs)]
        self.assertEqual([(r['owner'], r['idempotency_key']) for r in rows], [(OWNER, OWNER + ':same'),
                                                                               ('other', 'other:same')])
        # a replay finds the run of its user alone
        self.assertEqual(self.service.submit(io.BytesIO(PDF), 'a.pdf', key='same')['id'], mine['id'])
        self.assertEqual(other.submit(io.BytesIO(PDF + b'2'), 'b.pdf', key='same')['id'], theirs['id'])
        other.submit(io.BytesIO(PDF + b'3'), 'c.pdf', key='theirs')
        self.assertIsNone(self.service.previous('theirs'))
        # a write of the service on the run of another user changes nothing
        self.service.invalidate(theirs['id'], 'synthetic')
        row = self.service.storage.get(theirs['id'])
        self.assertEqual((row['bundle'], row['error']), ('pending', None))


class WritesTests(Api):
    def test_the_text_of_a_failed_run_removed(self):
        """BK-1: a removed run without a manifest answers `run_removed`, as the source, the assets and the bundle."""
        job = self.service.submit(io.BytesIO(PDF), 'f.pdf')
        worker = self.worker()
        row = worker.claim()
        self.assertEqual(row['id'], job['id'])
        worker.failure(row, RuntimeError('synthetic'))
        failed = self.service.get(job['id'])
        self.assertEqual((failed['state'], failed['manifest']), ('failed', None))
        self.assertEqual(self.call('DELETE', '/api/v1/runs/%s' % job['id']).json()['archive'], 'deleted')
        self.code(self.client.get('/api/v1/runs/%s/text' % job['id']), 'run_removed')

    def test_runs_lists_the_kept_runs_and_a_removed_one_still_answers(self):
        kept, gone = self.completed(), self.completed(name='b.pdf')
        response = self.call('DELETE', '/api/v1/runs/%s' % gone['id'])
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual((response.json()['id'], response.json()['archive']), (gone['id'], 'deleted'))
        self.assertEqual([job['id'] for job in self.client.get('/api/v1/runs').json()], [kept['id']])
        job = self.client.get('/api/v1/runs/%s' % gone['id']).json()
        self.assertEqual((job['archive'], job['download_available'], job['pinned']), ('deleted', False, False))
        for method, url in (('GET', '/bundle'), ('GET', '/source'), ('GET', '/text'), ('POST', '/retry'),
                            ('POST', '/pin'), ('DELETE', '')):
            with self.subTest(url=url):
                self.code(self.call(method, '/api/v1/runs/%s%s' % (gone['id'], url)), 'run_removed')

    def test_pin_unpin_delete_and_the_quota(self):
        job = self.completed()
        url = '/api/v1/runs/%s' % job['id']
        response = self.call('POST', url + '/pin')
        self.assertEqual((response.status_code, response.json()['pinned'], response.json()['expires_at']),
                         (200, True, None))
        self.code(self.call('DELETE', url), 'run_pinned')
        self.assertEqual(self.call('POST', url + '/unpin').json()['pinned'], False)
        self.assertEqual(self.call('DELETE', url).json()['archive'], 'deleted')
        self.code(self.call('DELETE', url), 'run_removed')
        quota = self.client.get('/api/v1/users/local/quota').json()
        self.assertEqual((quota['user'], quota['storage_mib'], quota['effective_mib'], quota['limit']),
                         ('local', None, 64, 'archive'))
        self.assertGreater(quota['global_used_bytes'], quota['used_bytes'])
        changed = self.call('PUT', '/api/v1/users/local/quota', json={'storage_mib': 32}).json()
        self.assertEqual((changed['storage_mib'], changed['effective_mib'], changed['limit']), (32, 32, 'user'))
        self.assertEqual(self.call('PUT', '/api/v1/users/local/quota', json={'storage_mib': None}).json()['limit'],
                         'archive')
        for body in ({'storage_mib': 'x'}, {'storage_mib': 0}, {'storage_mib': 65}, {'storage_mib': 1.5},
                     {'storage_mib': True}, {}, {'storage_mib': 8, 'user': 'local'}, [8]):
            with self.subTest(body=body):
                self.code(self.call('PUT', '/api/v1/users/local/quota', json=body), 'quota_invalid')
        self.code(self.call('PUT', '/api/v1/users/local/quota', content=b'{not json'), 'quota_invalid')
        self.code(self.call('PUT', '/api/v1/users/nobody/quota', json={'storage_mib': 8}), 'user_unknown')
        self.code(self.client.get('/api/v1/users/nobody/quota'), 'user_unknown')

    def test_every_write_needs_the_origin_and_the_token(self):
        job = self.completed()
        url = '/api/v1/runs/%s' % job['id']
        writes = (('POST', url + '/pin', {}), ('POST', url + '/unpin', {}), ('DELETE', url, {}),
                  ('PUT', '/api/v1/users/local/quota', {'json': {'storage_mib': 8}}))
        for headers in ({}, {'origin': 'https://evil.example', 'x-mdf-csrf': self.headers['x-mdf-csrf']},
                        {'origin': self.headers['origin'], 'x-mdf-csrf': 'wrong'}):
            for method, target, extra in writes:
                with self.subTest(headers=headers, method=method, target=target):
                    response = self.client.request(method, target, headers=headers, **extra)
                    self.assertEqual(response.status_code, 403)
        now = self.service.get(job['id'])
        self.assertEqual((now['pinned'], now['archive'], self.service.quota()['storage_mib']), (False, 'kept', None))

    def test_every_refusal_is_a_409_with_its_code_and_its_message(self):
        """E7: the codes of tranche B; each through the API with its text."""
        done = self.completed()
        queued = self.service.submit(io.BytesIO(PDF), 'q.pdf')
        self.code(self.call('DELETE', '/api/v1/runs/%s' % queued['id']), 'run_not_terminal')
        self.service.pin(done['id'])
        self.code(self.call('DELETE', '/api/v1/runs/%s' % done['id']), 'run_pinned')
        self.service.pin(done['id'], False)
        attempt = self.service.storage.get(done['id'])['attempt_id']
        with self.service.storage.reservation('worker', MIB, attempt, ('attempts/' + attempt,)):
            self.code(self.call('DELETE', '/api/v1/runs/%s' % done['id']), 'run_busy')
        self.service.delete(done['id'])
        self.code(self.client.get('/api/v1/runs/%s/bundle' % done['id']), 'run_removed')
        self.code(self.client.get('/api/v1/users/nobody/quota'), 'user_unknown')
        self.code(self.call('PUT', '/api/v1/users/local/quota', json={'storage_mib': 0}), 'quota_invalid')
        self.code(self.client.get('/api/v1/history', params={'limit': 0}), 'history_invalid')
        # the two quotas, with the message of their refusal
        self.service.set_quota('local', 9)
        response = self.call('POST', '/api/v1/runs', content=PDF, headers={'x-filename': 'a.pdf'})
        self.assertEqual((response.status_code, response.json()['code']), (409, 'user_quota_exceeded'))
        self.assertTrue(response.json()['error'].startswith('Archive quota of the user local: '))
        self.service.set_quota('local', None)
        total = self.service.storage.capacity()
        write(self.root, 'fixture-padding', b'x' * (64 * MIB - total - CONTROL - 4 * MIB))
        response = self.call('POST', '/api/v1/runs', content=PDF, headers={'x-filename': 'a.pdf'})
        self.assertEqual((response.status_code, response.json()['code']), (409, 'storage_quota_exceeded'))
        self.assertTrue(response.json()['error'].startswith('Storage quota of the archive: '))


class CliTests(Archive):
    def mdf(self, *argv):
        env = Path(self.temp.name) / 'mdf.env'
        env.write_text(''.join('MDF_%s=%s\n' % (k.upper(), v) for k, v in self.SIZES.items()))
        out = io.StringIO()
        with redirect_stdout(out):
            code = main(['--env-file', str(env), '--data-root', self.settings.data_root, '--model-root',
                         self.settings.model_root, *argv])
        return code, json.loads(out.getvalue())

    def test_history_pin_delete_and_quota(self):
        job = self.completed()
        with self.service.storage.connect() as conn:
            conn.execute('UPDATE runs SET created=? WHERE id=?', (1765929600.0, job['id']))     # 2025-12-17 00:00Z
        self.assertEqual(self.mdf('history')[1]['items'][0]['id'], job['id'])
        for since, until, found in (('2025-12-17', '2025-12-18', True), ('2025-12-17T00:00:01Z', None, False),
                                    (None, '2025-12-17T01:00:00+01:00', False),
                                    (None, '2025-12-17T01:00:01+01:00', True)):
            with self.subTest(since=since, until=until):
                argv = ['history'] + (['--since', since] if since else []) + (['--until', until] if until else [])
                code, body = self.mdf(*argv)
                self.assertEqual((code, [e['id'] for e in body['items']]), (0, [job['id']] if found else []))
        code, body = self.mdf('history', '--since', '2025-12-17T10:00:00')
        self.assertEqual((code, body['code']), (1, 'history_invalid'))
        self.assertEqual(self.mdf('history', '--since', 'yesterday')[1]['code'], 'history_invalid')
        self.assertEqual(self.mdf('history', '--limit', '0')[1]['code'], 'history_invalid')
        self.assertEqual(self.mdf('pin', job['id'])[1]['pinned'], True)
        self.assertEqual(self.mdf('delete', job['id'])[1]['code'], 'run_pinned')
        self.assertEqual(self.mdf('unpin', job['id'])[1]['pinned'], False)
        code, body = self.mdf('delete', job['id'])
        self.assertEqual((code, body['archive']), (0, 'deleted'))
        self.assertEqual(self.mdf('delete', job['id'])[1]['code'], 'run_removed')
        self.assertEqual(self.mdf('quota')[1]['user'], OWNER)
        self.assertEqual(self.mdf('quota', '--storage-mib', '32')[1]['effective_mib'], 32)
        self.assertEqual(self.mdf('quota', '--user', 'local', '--default')[1]['storage_mib'], None)
        self.assertEqual(self.mdf('quota', '--storage-mib', '0')[1]['code'], 'quota_invalid')
        self.assertEqual(self.mdf('quota', '--user', 'nobody')[1]['code'], 'user_unknown')


if __name__ == '__main__':
    unittest.main()
