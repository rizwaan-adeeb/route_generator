"""No network discovery or LAN sockets. Download tests use only 127.0.0.1."""

import io
import socket
from contextlib import redirect_stderr
from http.client import HTTPConnection
from time import monotonic, sleep
from unittest import TestCase
from unittest.mock import patch
from urllib.parse import urlsplit

from ai_router.phone import PhoneShare, _wifi_address

PORTS = "Hardware Port: Ethernet\nDevice: en0\n\nHardware Port: Wi-Fi\nDevice: en1\n"
FILE = b"<gpx><trk>test</trk></gpx>"


class WifiTests(TestCase):
    @patch("ai_router.phone.subprocess.check_output")
    def test_selects_wifi_only(self, call):
        for address in ("192.168.1.5", "172.31.1.2", "10.0.0.2"):
            call.side_effect = [PORTS, address + "\n"]
            self.assertEqual(_wifi_address(), address)
            self.assertEqual(
                call.call_args.args[0], ("/usr/sbin/ipconfig", "getifaddr", "en1")
            )
        for address in (
            "172.32.0.1",
            "8.8.8.8",
            "0.0.0.0",
            "127.0.0.1",
            "::1",
            "169.254.1.2",
            "",
        ):
            call.side_effect = [PORTS, address]
            with self.assertRaises(ValueError):
                _wifi_address()
        for value in ["Hardware Port: Ethernet\nDevice: en0\n", OSError()]:
            call.side_effect = [value]
            with self.assertRaises(ValueError):
                _wifi_address()


class PhoneTests(TestCase):
    def setUp(self):
        self.address = self.enterContext(
            patch("ai_router.phone._wifi_address", return_value="127.0.0.1")
        )
        self.share = PhoneShare()
        self.addCleanup(self.share.stop)

    def start(self):
        return urlsplit(self.share.start("W1R 8.3km 362e.gpx", FILE))

    def fetch(self, url, method="GET", path=None, **headers):
        conn = HTTPConnection(url.netloc, timeout=2)
        self.addCleanup(conn.close)
        conn.request(method, path or url.path, headers=headers)
        r = conn.getresponse()
        return r.status, r.headers, r.read()

    def test_download_and_retries(self):
        self.address.assert_not_called()
        url = self.start()
        self.assertEqual(url.hostname, "127.0.0.1")
        self.assertRegex(url.path, r"^/[A-Za-z0-9_-]{32}\.gpx$")
        with redirect_stderr(io.StringIO()) as log:
            for method in ("HEAD", "GET", "GET"):
                status, headers, data = self.fetch(url, method)
                self.assertEqual(status, 200)
                self.assertEqual(headers["Content-Type"], "application/gpx+xml")
                self.assertEqual(headers["Cache-Control"], "no-store")
                self.assertEqual(
                    headers["Content-Disposition"],
                    'attachment; filename="W1R 8.3km 362e.gpx"',
                )
                self.assertEqual(int(headers["Content-Length"]), len(FILE))
                self.assertEqual(data, FILE if method == "GET" else b"")
            self.assertEqual(self.fetch(url, Host="example.org")[0], 404)
            for bad in (
                "/",
                url.path + "?x=1",
                "/" + url.path,
                "/W1R%208.3km%20362e.gpx",
            ):
                self.assertEqual(self.fetch(url, path=bad)[0], 404)
            self.assertNotEqual(self.fetch(url, "POST")[0], 200)
        self.assertFalse(log.getvalue())

    def test_no_bad_names(self):
        for name in ["walk.html", "../x.gpx", "bad\r\nx.gpx", 'wrong".gpx']:
            with self.assertRaises(ValueError):
                self.share.start(name, FILE)
        self.address.assert_not_called()

    def test_stop_and_replace(self):
        url = self.start()
        old = self.share._server
        conn = self.enterContext(
            socket.create_connection((url.hostname, url.port), timeout=2)
        )
        conn.sendall(f"GET {url.path} HTTP/1.1\r\n".encode())
        second = self.start()
        self.assertNotEqual(url.path, second.path)
        self.assertFalse(old.thread.is_alive())
        self.assertFalse(old.data)
        try:
            self.assertEqual(conn.recv(1), b"")
        except ConnectionError:
            pass
        self.assertEqual(self.fetch(second, path=url.path)[0], 404)
        self.share.stop()
        self.share.stop()
        with self.assertRaises(OSError):
            socket.create_connection((second.hostname, second.port), timeout=1)

    @patch("ai_router.phone._LIFETIME", 0.25)
    def test_expires_with_preconnected_client(self):
        url = self.start()
        server = self.share._server
        conn = self.enterContext(
            socket.create_connection((url.hostname, url.port), timeout=2)
        )
        conn.sendall(f"GET {url.path} HTTP/1.1\r\nHost: {url.netloc}\r\n".encode())
        server.thread.join(2)
        self.assertFalse(server.thread.is_alive())
        self.assertFalse(server.data)
        try:
            conn.sendall(b"\r\n")
            self.assertNotIn(FILE, conn.recv(1024))
        except ConnectionError:
            pass
        with self.assertRaises(OSError):
            socket.create_connection((url.hostname, url.port), timeout=1)

    def test_sleep_does_not_extend_share(self):
        self.start()
        server = self.share._server
        with patch("ai_router.phone.time", return_value=server.wall_deadline + 1):
            server.thread.join(2)
        self.assertFalse(server.thread.is_alive())
        self.assertFalse(server.data)

    def test_bounded_workers(self):
        url = self.start()
        server = self.share._server
        for _ in range(5):
            self.enterContext(
                socket.create_connection((url.hostname, url.port), timeout=2)
            )
        deadline = monotonic() + 1
        while len(server.active) < 4 and monotonic() < deadline:
            sleep(0.01)
        self.assertEqual(len(server.active), 4)
        self.share.stop()
