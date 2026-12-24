"""Open the frontend in a browser. Usage: python serve.py [port] [--no-open]"""
import functools
import http.server
import sys
import webbrowser
from pathlib import Path


class Handler(http.server.SimpleHTTPRequestHandler):
    # Windows can map .js to text/plain in the registry, which browsers refuse to run as a module.
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, ".js": "text/javascript", ".woff2": "font/woff2"}

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_message(self, *args):
        pass


class Server(http.server.ThreadingHTTPServer):
    request_queue_size = 128   # the default of 5 refuses connections when a page loads its files in parallel
    allow_reuse_address = False   # on Windows, reuse would let two programs share one port


if __name__ == "__main__":
    port = next((int(a) for a in sys.argv[1:] if a.isdigit()), 8765)
    server = Server(("127.0.0.1", port), functools.partial(Handler, directory=Path(__file__).parent / "web"))
    url = f"http://localhost:{port}"
    print(f"SHADOW is running at {url} (Ctrl+C to stop)", flush=True)
    if "--no-open" not in sys.argv:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
