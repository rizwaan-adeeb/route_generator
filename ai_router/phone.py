"""Opt-in, short-lived transfer of one in-memory GPX over trusted Wi-Fi."""

import ipaddress
import re
import secrets
import socket
import subprocess
import threading
from contextlib import suppress
from http.server import BaseHTTPRequestHandler
from socketserver import ThreadingTCPServer
from time import monotonic, time

_LIFETIME = 120
_PRIVATE = tuple(
    ipaddress.ip_network(cidr)
    for cidr in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")
)


def _private(address):
    return any(ipaddress.IPv4Address(address) in net for net in _PRIVATE)


def _wifi_address():
    """Ask macOS which device is Wi-Fi. Never guess en0 or connect to a remote host."""

    def local(*cmd):
        return subprocess.check_output(
            cmd, timeout=3, text=True, stderr=subprocess.DEVNULL
        )

    try:
        ports = local("/usr/sbin/networksetup", "-listallhardwareports")
        device = re.search(
            r"^Hardware Port: (?:Wi-Fi|AirPort)\nDevice: (en\d+)$", ports, re.MULTILINE
        )
        if device:
            address = local("/usr/sbin/ipconfig", "getifaddr", device[1]).strip()
            if _private(address):
                return address
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    raise ValueError(
        "Connect this Mac to a trusted private Wi-Fi network and try again."
    )


class _Download(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass  # Never log the URL, even on a malformed request.

    def send_error(self, code, *args):
        self.send_response_only(code)
        self.send_header("Content-Length", "0")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

    def do_GET(self):
        server = self.server
        if (
            self.headers.get_all("Host") != [server.host]
            or self.requestline.split()[1] != server.path
            or server.remaining() <= 0
        ):
            return self.send_error(404)
        data = server.data
        self.send_response_only(200)
        self.send_header("Content-Type", "application/gpx+xml")
        self.send_header(
            "Content-Disposition", f'attachment; filename="{server.filename}"'
        )
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if self.command == "GET":
            self.wfile.write(data)

    do_HEAD = do_GET


class _Transfer(ThreadingTCPServer):
    daemon_threads = True

    def __init__(self, address, filename, data):
        super().__init__((address, 0), _Download)
        self.host = f"{address}:{self.server_address[1]}"
        self.path = "/" + secrets.token_urlsafe(24) + ".gpx"
        self.filename = filename
        self.data = data
        self.stopped = threading.Event()
        self.active = set()
        self.lock = threading.Lock()
        self.deadline = monotonic() + _LIFETIME
        self.wall_deadline = time() + _LIFETIME
        self.thread = threading.Thread(target=self.run, daemon=True)

    def remaining(self):
        # Mac sleep can pause a monotonic clock. Neither clock can extend a share.
        if self.stopped.is_set():
            return 0
        return min(self.deadline - monotonic(), self.wall_deadline - time())

    def verify_request(self, request, client_address):
        # Only accept private peers. Loopback is used by isolated tests.
        return client_address[0] == self.server_address[0] or _private(
            client_address[0]
        )

    def process_request(self, request, client_address):
        request.settimeout(4)
        with self.lock:
            if self.stopped.is_set() or len(self.active) >= 4:
                return super().shutdown_request(request)
            self.active.add(request)
        super().process_request(request, client_address)

    def shutdown_request(self, request):
        super().shutdown_request(request)
        with self.lock:
            self.active.discard(request)

    def handle_error(self, *args):
        pass  # Abandoned mobile connections must not dump request details.

    def run(self):
        try:
            while (left := self.remaining()) > 0:
                self.timeout = min(0.1, left)
                self.handle_request()
        finally:
            self.stopped.set()
            self.server_close()
            with self.lock:
                for connection in self.active:
                    with suppress(OSError):
                        connection.shutdown(socket.SHUT_RDWR)
            self.data = b""


class PhoneShare:
    """Serve one attachment. The caller serialises start and stop."""

    _server = None

    def start(self, filename: str, data: bytes) -> str:
        self.stop()
        if (
            not isinstance(filename, str)
            or not re.fullmatch(
                r"[\w -]{1,80}(?:\.\d[\w -]{0,30})?\.gpx", filename, re.ASCII
            )
            or not isinstance(data, bytes)
            or not data
        ):
            raise ValueError("Choose a GPX track to share.")
        try:
            server = _Transfer(_wifi_address(), filename, data)
        except OSError as exc:
            raise ValueError(
                "Could not start the Wi-Fi transfer. Check your network and try again."
            ) from exc
        self._server = server
        server.thread.start()
        return f"http://{server.host}{server.path}"

    def stop(self):
        if self._server:
            self._server.stopped.set()
            self._server.thread.join()
            self._server = None
