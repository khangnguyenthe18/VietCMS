"""A fake internet for tests: names resolve as told, and every connection ends at a server in this process"""

import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from urllib3.util import connection as urllib3_connection


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        internet = self.server.internet
        internet.requests.append((self.headers["Host"], self.path))
        internet.headers = self.headers
        internet.pages[self.path](self)

    def log_message(self, *args):
        pass


class FakeInternet:
    """
    names: host name -> list of answers. Each lookup uses the next answer, and the last one stays.
    lookups, connections, requests: what the code under test did, in order
    """

    def __init__(self, monkeypatch):
        self.names, self.pages = {}, {}
        self.lookups, self.connections, self.requests, self.headers = [], [], [], {}
        self.unreachable = set()
        self._resolve = socket.getaddrinfo
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.internet = self
        self._server.daemon_threads = True
        threading.Thread(target=self._server.serve_forever, args=[0.01], daemon=True).start()
        monkeypatch.setattr(socket, "getaddrinfo", self._getaddrinfo)
        monkeypatch.setattr(urllib3_connection, "create_connection", self._create_connection)

    def close(self):
        self._server.shutdown()
        self._server.server_close()

    def add_page(self, path, body=b"", status=200, **headers):
        def send(handler):
            handler.send_response(status)
            for name, value in {"Content-Length": len(body), **headers}.items():
                handler.send_header(name, value)
            handler.end_headers()
            handler.wfile.write(body)

        self.pages[path] = send

    def add_slow_page(self, path, start, repeated, pause=0.02, times=200):
        """A page that keeps the connection busy: something always arrives before the socket timeout"""
        def send(handler):
            try:
                handler.wfile.write(start)
                for _ in range(times):
                    handler.wfile.write(repeated)
                    time.sleep(pause)
            except OSError:
                pass  # the client left

        self.pages[path] = send

    def _getaddrinfo(self, host, port, *args, **kwargs):
        if host not in self.names:
            # Numbers such as 127.1 or 0x7f000001 need no DNS server, all other names do not exist here
            return self._resolve(host, port, *args, **{**kwargs, "flags": socket.AI_NUMERICHOST})
        self.lookups.append(host)
        answers = self.names[host]
        addresses = answers.pop(0) if len(answers) > 1 else answers[0]
        return [(socket.AF_INET6 if ":" in address else socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, port))
                for address in addresses]

    def _create_connection(self, address, timeout=None, **kwargs):
        self.connections.append(address)
        if address[0] in self.unreachable:
            raise ConnectionRefusedError("refused")
        return socket.create_connection(self._server.server_address, timeout)
