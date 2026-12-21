#!/usr/bin/env python3
"""The one endpoint in front of a direct-serving job's replicas (job.py, --replicas).

A chat that grows turn by turn (an agent) should keep hitting the server engine that already
holds its history: elsewhere the whole history is read again, and that prefill slows every
reply sharing the step. So a target is one data-parallel rank of one replica (pinned with
vLLM's X-data-parallel-rank header), and a request goes to the target that answered the
longest part of its message list before, unless that target is busier than the idlest one by
more than SLACK requests. Everything else goes to the least busy target.

/health answers 200 once every replica does. Every other path is passed on, replies streamed.
"""

import argparse
import asyncio
import hashlib
import json
from collections import OrderedDict

import aiohttp
from aiohttp import web

SLACK = 4
REMEMBERED = 500_000
# Headers that describe one connection, not the request or reply.
HOP_HEADERS = {"connection", "keep-alive", "transfer-encoding", "content-length", "content-encoding", "host", "upgrade"}
RANK_HEADER = "X-data-parallel-rank"


def prefix_keys(body: bytes) -> list[str]:
    """A key for every prefix of the request's message list that is a conversation of its own: one that
    holds more than the system prompt, which every conversation shares."""
    try:
        messages = json.loads(body)["messages"]
    except (ValueError, KeyError, TypeError):
        return []
    if not isinstance(messages, list):
        return []
    digest, keys, own = hashlib.sha256(), [], False
    for message in messages:
        digest.update(json.dumps(message, sort_keys=True).encode() + b"\n")
        own = own or not (isinstance(message, dict) and message.get("role") in ("system", "developer"))
        if own:
            keys.append(digest.hexdigest())
    return keys


class Targets:
    """Which (replica, rank) takes the next request."""

    def __init__(self, backends: list[str], ranks: int, slack: int = SLACK):
        # Ranks vary slowest, so requests that arrive together spread over the replicas first.
        self.targets = [(backend, rank) for rank in range(ranks) for backend in backends]
        self.slack = slack
        self.running = dict.fromkeys(self.targets, 0)
        self.seen: OrderedDict[str, tuple[str, int]] = OrderedDict()
        self.cursor = 0  # where the search for the least busy target starts: after the last one it chose

    def pick(self, keys: list[str]) -> tuple[str, int]:
        idlest = min(self.running.values())
        home = next((self.seen[key] for key in reversed(keys) if key in self.seen), None)
        if home is None or self.running[home] > idlest + self.slack:
            n = len(self.targets)
            index = next(i % n for i in range(self.cursor, self.cursor + n) if self.running[self.targets[i % n]] == idlest)
            home, self.cursor = self.targets[index], index + 1
        if keys:
            self.seen[keys[-1]] = home
            self.seen.move_to_end(keys[-1])
            while len(self.seen) > REMEMBERED:
                self.seen.popitem(last=False)
        return home


def application(backends: list[str], ranks: int) -> web.Application:
    targets = Targets(backends, ranks)

    async def client(app: web.Application):
        # No limit on connections or on how long a reply takes: the callers set their own.
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=None, sock_connect=30),
            # A new connection per request: vLLM closes an idle one after 5 s, and a request sent into
            # that moment would fail. Setting one up costs nothing next to generating a reply.
            connector=aiohttp.TCPConnector(limit=0, force_close=True),
            auto_decompress=False,
        ) as session:
            app["session"] = session
            yield

    async def health(request: web.Request) -> web.Response:
        async def up(backend: str) -> bool:
            try:
                async with request.app["session"].get(f"{backend}/health", timeout=aiohttp.ClientTimeout(total=4)) as reply:
                    return reply.status == 200
            except (aiohttp.ClientError, asyncio.TimeoutError):
                return False

        healthy = await asyncio.gather(*(up(backend) for backend in backends))
        return web.json_response({"replicas": len(backends), "healthy": sum(healthy)}, status=200 if all(healthy) else 503)

    async def forward(request: web.Request) -> web.StreamResponse:
        body = await request.read()
        target = targets.pick(prefix_keys(body))
        backend, rank = target
        headers = {name: value for name, value in request.headers.items() if name.lower() not in HOP_HEADERS}
        headers[RANK_HEADER] = str(rank)
        targets.running[target] += 1
        reply = None
        try:
            async with request.app["session"].request(
                request.method, f"{backend}{request.path_qs}", data=body, headers=headers, allow_redirects=False
            ) as upstream:
                reply = web.StreamResponse(
                    status=upstream.status,
                    headers={n: v for n, v in upstream.headers.items() if n.lower() not in HOP_HEADERS - {"content-encoding"}},
                )
                await reply.prepare(request)
                async for chunk in upstream.content.iter_any():
                    await reply.write(chunk)
                await reply.write_eof()
                return reply
        except (aiohttp.ClientError, asyncio.TimeoutError) as error:
            if reply is not None and reply.prepared:
                raise  # half a reply is on its way: drop the connection, so the caller sees it failed
            return web.json_response({"error": f"{backend}: {error!r}"}, status=502)
        finally:
            targets.running[target] -= 1

    app = web.Application(client_max_size=256 * 1024**2)
    app.cleanup_ctx.append(client)
    app.router.add_get("/health", health)
    app.router.add_route("*", "/{path:.*}", forward)
    return app


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="One endpoint in front of a job's vLLM replicas.")
    parser.add_argument("--backend", action="append", required=True, help="A replica's URL, without /v1; repeatable.")
    parser.add_argument("--ranks", type=int, default=1, help="Data-parallel ranks of each replica.")
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args(argv)
    # handler_cancellation: a caller that gives up (a trial's timeout) closes the upstream
    # request too, so the engine stops generating for nobody.
    web.run_app(application(args.backend, args.ranks), host="0.0.0.0", port=args.port,
                handler_cancellation=True, access_log=None)


if __name__ == "__main__":
    main()
