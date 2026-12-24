import json
import threading
import unittest
from http.client import HTTPConnection
from unittest.mock import patch

from .lab import make_server


class DashboardIsolation(unittest.TestCase):
    def test_demo_cannot_select_local_data(self):
        with (
            patch('autonomous_inference_lab.lab.settings') as settings,
            patch('autonomous_inference_lab.lab.snapshot') as snapshot,
        ):
            with make_server(0, demo_only=True) as server:
                self.assertEqual(server.server_address[0], '127.0.0.1')
                thread = threading.Thread(target=server.serve_forever, args=(0.01,))
                thread.start()
                client = HTTPConnection(*server.server_address, timeout=3)
                try:
                    client.request('GET', '/data?run=auto-20250101-010101')
                    data = json.loads(client.getresponse().read())
                    self.assertTrue(data['demo'])
                    self.assertNotIn('auto-20250101-010101', data['runs'])
                    self.assertEqual(len(data['panels']), 3)
                    client.request('GET', '/', headers={'Host': 'example.org'})
                    self.assertEqual(client.getresponse().status, 403)
                    client.request('POST', '/data')
                    self.assertEqual(client.getresponse().status, 501)
                finally:
                    client.close()
                    server.shutdown()
                    thread.join()
            settings.assert_not_called()
            snapshot.assert_not_called()
