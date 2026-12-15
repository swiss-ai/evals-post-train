"""OpenAI-compatible stub for prompt_parity/run.sh: records every request body (one JSON line per request) and answers with a fixed reply
(stream or not). Used only to capture the exact messages each runner sends."""
import json, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
LOG, PORT, REPLY = sys.argv[1], int(sys.argv[2]), sys.argv[3]
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        body = json.dumps({"object": "list", "data": [{"id": "stub", "object": "model"}]}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
        with open(LOG, "a") as f: f.write(json.dumps({"path": self.path, "body": req}) + "\n")
        usage = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
        msg = {"role": "assistant", "content": REPLY}
        if req.get("stream"):
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
            for chunk in ({"choices": [{"index": 0, "delta": {"role": "assistant", "content": REPLY}, "finish_reason": None}]},
                          {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": usage}):
                self.wfile.write(b"data: " + json.dumps({"id": "x", "object": "chat.completion.chunk", "created": int(time.time()), "model": req.get("model"), **chunk}).encode() + b"\n\n")
            self.wfile.write(b"data: [DONE]\n\n"); return
        body = json.dumps({"id": "x", "object": "chat.completion", "created": int(time.time()), "model": req.get("model"),
                           "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}], "usage": usage}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
