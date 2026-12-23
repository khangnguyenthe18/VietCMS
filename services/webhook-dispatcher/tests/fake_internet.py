"""A fake internet for tests: names resolve as told, and every connection ends at a server in this process"""

import asyncio
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PUBLIC, OTHER_PUBLIC, PUBLIC_V6 = "93.184.216.34", "1.1.1.1", "2606:4700::1111"


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        internet = self.server.internet
        internet.requests.append((self.command, self.headers["Host"], self.path))
        internet.headers = self.headers
        internet.body = self.rfile.read(int(self.headers["Content-Length"] or 0))
        internet.pages[self.path](self)

    do_GET = do_POST

    def log_message(self, *args):
        pass


class FakeInternet:
    """
    names: host name -> list of answers. Each lookup uses the next answer, and the last one stays.
    lookups, connections, requests: what the code under test did, in order
    """

    def __init__(self, monkeypatch):
        self.names, self.pages = {}, {}
        self.lookups, self.connections, self.requests = [], [], []
        self.headers, self.body = {}, b""
        self._resolve = socket.getaddrinfo
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.internet = self
        self._server.daemon_threads = True
        threading.Thread(target=self._server.serve_forever, args=[0.01], daemon=True).start()
        monkeypatch.setattr(socket, "getaddrinfo", self._getaddrinfo)

    def close(self):
        self._server.shutdown()
        self._server.server_close()

    def run(self, coroutine):
        """Run a coroutine in an event loop whose connections all end at the fake server"""
        async def with_fake_connections():
            loop = asyncio.get_running_loop()
            connect = loop.sock_connect

            async def sock_connect(sock, address):
                self.connections.append(address[:2])
                await connect(sock, self._server.server_address)

            loop.sock_connect = sock_connect
            return await coroutine

        return asyncio.run(with_fake_connections())

    def add_page(self, path, body=b"", status=200, **headers):
        def send(handler):
            handler.send_response(status)
            for name, value in {"Content-Length": len(body), **headers}.items():
                handler.send_header(name.replace("_", "-"), value)
            handler.end_headers()
            handler.wfile.write(body)

        self.pages[path] = send

    def add_endless_page(self, path, chunk, pause=0.0):
        """A page that never ends. Returns a list with the size of each chunk that was sent."""
        sent = []

        def send(handler):
            try:
                handler.wfile.write(b"HTTP/1.0 200 OK\r\n\r\n")
                while len(sent) < 2000:
                    handler.wfile.write(chunk)
                    sent.append(len(chunk))
                    time.sleep(pause)
            except OSError:
                pass  # the client left

        self.pages[path] = send
        return sent

    def _getaddrinfo(self, host, port, *args, **kwargs):
        host = host.decode() if isinstance(host, bytes) else host
        if host not in self.names:
            # Numbers such as 127.1 or 0x7f000001 need no DNS server, all other names do not exist here
            return self._resolve(host, port, type=socket.SOCK_STREAM, flags=socket.AI_NUMERICHOST)
        self.lookups.append(host)
        answers = self.names[host]
        addresses = answers.pop(0) if len(answers) > 1 else answers[0]
        return [_address_info(address, port) for address in addresses]


def _address_info(address, port):
    if ":" in address:
        return socket.AF_INET6, socket.SOCK_STREAM, 6, "", (address, port, 0, 0)
    return socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, port)
