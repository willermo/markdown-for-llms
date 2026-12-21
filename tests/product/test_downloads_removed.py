"""A download and a removal (MFL053 tranche B, E1, plan r2 App. F.5): the ZIP is opened under its lock and handed
over open, so a removal after the opening leaves the descriptor valid and the download ends whole, through the
service, the API and the CLI; a removal before the opening answers `run_removed`; a client that leaves in the middle
leaves no descriptor of the ZIP open."""
import asyncio
from contextlib import redirect_stdout
import gc
import io
import json
import os
from pathlib import Path
import zipfile

from fastapi.testclient import TestClient

from markdown_for_llms.api import create_app
from markdown_for_llms.cli import main
from markdown_for_llms.services import REFUSALS, Service

from tests.product.test_retention import PDF, Archive

LARGE = 'x' * 300000                     # a ZIP of several pieces of 64 KiB


class DownloadsTests(Archive):
    def setUp(self):
        super().setUp()
        self.app = create_app(self.settings)
        self.client = TestClient(self.app, base_url='http://127.0.0.1:%d' % self.settings.port)

    def zip_bytes(self, job):
        with self.service.bundle(job['id']).stream as stream:
            return stream.read()

    def whole(self, data, raw='hello'):
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            self.assertIsNone(archive.testzip())
            self.assertEqual(archive.read('source/document.pdf'), PDF)
            self.assertEqual(archive.read('result/document.md'), raw.encode())

    def mdf(self, *argv):
        env = Path(self.temp.name) / 'mdf.env'
        env.write_text(''.join('MDF_%s=%s\n' % (k.upper(), v) for k, v in self.SIZES.items()))
        out = io.StringIO()
        with redirect_stdout(out):
            code = main(['--env-file', str(env), '--data-root', self.settings.data_root, '--model-root',
                         self.settings.model_root, *argv])
        return code, json.loads(out.getvalue())

    def descriptors(self, attempt):
        """The descriptors of this process open on a file of the attempt (a ZIP, removed or not)."""
        found = []
        for fd in os.listdir('/proc/self/fd'):
            try:
                target = os.readlink('/proc/self/fd/' + fd)
            except OSError:
                continue
            if attempt in target:
                found.append(target)
        return found

    def test_a_removal_before_the_opening(self):
        job = self.completed()
        self.service.delete(job['id'])
        response = self.client.get('/api/v1/runs/%s/bundle' % job['id'])
        self.assertEqual((response.status_code, response.json()),
                         (409, {'error': REFUSALS['run_removed'], 'code': 'run_removed'}))
        self.refused('run_removed', self.service.bundle, job['id'])
        out = Path(self.temp.name) / 'out.zip'
        code, body = self.mdf('download', job['id'], '--output', str(out))
        self.assertEqual((code, body['code']), (1, 'run_removed'))
        self.assertFalse(out.exists())

    def test_a_removal_after_the_opening_through_the_service(self):
        for built in (True, False):
            with self.subTest(zip_built_before=built):
                job = self.completed(name='%s.pdf' % built, zip=built)
                attempt = self.service.storage.get(job['id'])['attempt_id']
                opened = self.service.bundle(job['id'])
                self.service.delete(job['id'])
                self.assertFalse((self.root / 'downloads' / (attempt + '.zip')).exists())
                with opened.stream as stream:
                    data = stream.read()
                self.assertEqual((len(data), opened.name), (opened.size, 'downloads/%s.zip' % attempt))
                self.whole(data)
                self.assertEqual(self.descriptors(attempt), [])

    def test_a_removal_after_the_opening_through_the_api(self):
        job = self.completed(raw=LARGE)
        expected = self.zip_bytes(job)
        service = self.app.state.service
        original, opened = service.bundle, []

        def removed_after_the_opening(run_id):
            bundle = original(run_id)
            opened.append(bundle)
            service.delete(run_id)
            return bundle
        service.bundle = removed_after_the_opening
        response = self.client.get('/api/v1/runs/%s/bundle' % job['id'])
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.content, expected)
        self.whole(response.content, LARGE)
        self.assertTrue(opened[0].stream.closed)
        self.assertEqual(self.service.get(job['id'])['archive'], 'deleted')

    def test_a_removal_after_the_opening_through_the_cli(self):
        job = self.completed()
        expected = self.zip_bytes(job)
        real = Service.bundle

        def removed_after_the_opening(service, run_id):
            bundle = real(service, run_id)
            service.delete(run_id)
            return bundle
        out = Path(self.temp.name) / 'out.zip'
        Service.bundle = removed_after_the_opening
        try:
            code, body = self.mdf('download', job['id'], '--output', str(out))
        finally:
            Service.bundle = real
        self.assertEqual((code, body['run']['archive']), (0, 'deleted'))
        self.assertEqual(out.read_bytes(), expected)

    def ended_before_the_body(self, how):
        """The bundle of a run asked through the ASGI app, ended before its body by `how`: `cancel` (the task
        cancelled while the headers are sent) or `send` (an OSError from `send` on the headers). Returns, at the
        moment the call ended (no collection of garbage), the exception, whether the ZIP is closed and the descriptors
        of the attempt still open."""
        job = self.completed(raw=LARGE)
        attempt = self.service.storage.get(job['id'])['attempt_id']
        service = self.app.state.service
        original, opened = service.bundle, []

        def kept(run_id):
            opened.append(original(run_id))
            return opened[-1]
        service.bundle = kept
        path = '/api/v1/runs/%s/bundle' % job['id']
        scope = {'type': 'http', 'asgi': {'version': '3.0'}, 'http_version': '1.1', 'method': 'GET',
                 'scheme': 'http', 'path': path, 'raw_path': path.encode(), 'query_string': b'', 'root_path': '',
                 'headers': [(b'host', b'127.0.0.1:%d' % self.settings.port)],
                 'client': ('127.0.0.1', 40000), 'server': ('127.0.0.1', self.settings.port)}

        async def call():
            headers, never, asked = asyncio.Event(), asyncio.Event(), []

            async def receive():
                if not asked:
                    asked.append(True)
                    return {'type': 'http.request', 'body': b'', 'more_body': False}
                await never.wait()

            async def send(message):
                self.assertNotEqual(message['type'], 'http.response.body')
                if message['type'] == 'http.response.start':
                    if how == 'send':
                        raise OSError('synthetic send error on the headers')
                    headers.set()
                    await never.wait()
            task = asyncio.ensure_future(self.app(scope, receive, send))
            if how == 'cancel':
                await asyncio.wait_for(headers.wait(), 30)
                task.cancel()
            try:
                await asyncio.wait_for(task, 30)
            except BaseException as exc:          # held: its frames keep everything they named alive
                return exc, opened[0].stream.closed, self.descriptors(attempt)
            return None, opened[0].stream.closed, self.descriptors(attempt)
        return asyncio.run(call())

    def test_a_task_cancelled_before_the_body(self):
        exc, closed, descriptors = self.ended_before_the_body('cancel')
        self.assertIsInstance(exc, asyncio.CancelledError)
        self.assertEqual((closed, descriptors), (True, []))

    def test_a_send_that_fails_on_the_headers(self):
        exc, closed, descriptors = self.ended_before_the_body('send')
        found = exc.subgroup(OSError) if isinstance(exc, BaseExceptionGroup) else exc
        self.assertIsInstance(found, (OSError, BaseExceptionGroup), repr(exc))
        self.assertEqual((closed, descriptors), (True, []))

    def test_a_client_that_leaves_in_the_middle(self):
        job = self.completed(raw=LARGE)
        attempt = self.service.storage.get(job['id'])['attempt_id']
        size = len(self.zip_bytes(job))
        sent = []

        async def leave():
            first, asked = asyncio.Event(), []

            async def receive():
                if not asked:
                    asked.append(True)
                    return {'type': 'http.request', 'body': b'', 'more_body': False}
                await first.wait()
                return {'type': 'http.disconnect'}

            async def send(message):
                sent.append(message)
                if message['type'] == 'http.response.body' and message.get('body'):
                    first.set()
            scope = {'type': 'http', 'asgi': {'version': '3.0'}, 'http_version': '1.1', 'method': 'GET',
                     'scheme': 'http', 'path': '/api/v1/runs/%s/bundle' % job['id'],
                     'raw_path': ('/api/v1/runs/%s/bundle' % job['id']).encode(), 'query_string': b'',
                     'root_path': '', 'headers': [(b'host', b'127.0.0.1:%d' % self.settings.port)],
                     'client': ('127.0.0.1', 40000), 'server': ('127.0.0.1', self.settings.port)}
            await asyncio.wait_for(self.app(scope, receive, send), 30)
        asyncio.run(leave())
        self.assertEqual(sent[0]['status'], 200)
        self.assertLessEqual(sum(len(m.get('body', b'')) for m in sent if m['type'] == 'http.response.body'), size)
        gc.collect()
        self.assertEqual(self.descriptors(attempt), [])
        # the lock of the ZIP is free: the run is removed at once, and nothing of it stays open
        self.assertEqual(self.service.delete(job['id'])['archive'], 'deleted')
        self.assertEqual(self.descriptors(attempt), [])


if __name__ == '__main__':
    import unittest
    unittest.main()
