"""The BrowseComp-Plus retriever: BM25 over the authors' Lucene index, searched with Pyserini as their BM25 searcher
does. It needs Java 21, pyserini==1.2.0 and openai==1.97.0, the authors' versions (docs/inspect-ai.md). POST /search
with {"query", "k"} returns the top k as [{"docid", "score"}], or 400 with {"error"} for a query Lucene refuses.
GET /health answers 200 once the index is open.

    python scripts/inspect_ai/browsecomp_plus_bm25.py --port 8001
"""

import argparse
import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer

from huggingface_hub import snapshot_download
from pyserini.search.lucene import LuceneSearcher

INDEX = ("Tevatron/browsecomp-plus-indexes", "b3f37f70c33829eb09d04784a54277a31871fd63")


class Server(HTTPServer):
    # Searches run one at a time (each takes milliseconds); the others wait in the queue
    request_queue_size = 256


def main() -> None:
    parser = argparse.ArgumentParser(description="BM25 retriever for BrowseComp-Plus")
    parser.add_argument("--port", type=int, default=8001)
    port = parser.parse_args().port
    path = snapshot_download(INDEX[0], repo_type="dataset", revision=INDEX[1], allow_patterns=["bm25/*"])
    searcher = LuceneSearcher(os.path.join(path, "bm25"))

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self._reply(200 if self.path == "/health" else 404, {})

        def do_POST(self):
            if self.path != "/search":
                return self._reply(404, {})
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            try:
                hits = searcher.search(request["query"], request["k"])
            except Exception as error:  # a query Lucene refuses, such as one with too many terms
                return self._reply(400, {"error": str(error)})
            self._reply(200, [{"docid": hit.docid, "score": hit.score} for hit in hits])

        def _reply(self, status: int, body) -> None:
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args) -> None:
            pass

    Server(("0.0.0.0", port), Handler).serve_forever()


if __name__ == "__main__":
    main()
