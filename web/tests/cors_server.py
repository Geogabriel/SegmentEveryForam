"""Serves a folder with CORS headers, standing in for Hugging Face; counts requests."""
import http.server, sys, functools
class H(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*"); self.send_header("Cross-Origin-Resource-Policy", "cross-origin"); super().end_headers()
    def log_message(self, fmt, *a): sys.stderr.write("REQ " + (fmt % a) + "\n")
http.server.ThreadingHTTPServer(("", int(sys.argv[1])), functools.partial(H, directory=sys.argv[2])).serve_forever()
