import asyncio
import json
import unittest

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from scripts.direct_serving import router


def _chat(*texts: str) -> bytes:
    """A request whose messages hold `texts`; one that reads "system" is a system message."""
    messages = [{"role": "system" if text == "system" else "user", "content": text} for text in texts]
    return json.dumps({"messages": messages}).encode()


class TargetTests(unittest.TestCase):
    def test_a_chat_that_grows_keeps_its_engine(self) -> None:
        targets = router.Targets(["a", "b"], ranks=2)
        first = targets.pick(router.prefix_keys(_chat("system", "task")))
        targets.pick(router.prefix_keys(_chat("system", "another task")))

        self.assertEqual(targets.pick(router.prefix_keys(_chat("system", "task", "reply", "output"))), first)

    def test_the_system_prompt_alone_does_not_tie_chats_together(self) -> None:
        targets = router.Targets(["a", "b"], ranks=2)
        picked = {targets.pick(router.prefix_keys(_chat("system", f"task {number}"))) for number in range(4)}

        self.assertEqual(len(picked), 4)

    def test_a_chat_without_a_system_prompt_keeps_its_engine_from_the_first_turn(self) -> None:
        targets = router.Targets(["a", "b"], ranks=2)
        first = targets.pick(router.prefix_keys(_chat("task")))
        targets.pick(router.prefix_keys(_chat("another task")))

        self.assertEqual(targets.pick(router.prefix_keys(_chat("task", "reply", "output"))), first)

    def test_a_busy_engine_loses_its_chat_to_an_idle_one(self) -> None:
        targets = router.Targets(["a", "b"], ranks=1, slack=2)
        keys = router.prefix_keys(_chat("system", "task"))
        home = targets.pick(keys)
        targets.running[home] = 2
        self.assertEqual(targets.pick(keys), home)
        targets.running[home] = 3
        self.assertNotEqual(targets.pick(keys), home)

    def test_requests_spread_over_the_replicas_before_their_ranks_repeat(self) -> None:
        targets = router.Targets(["a", "b", "c"], ranks=2)
        self.assertEqual({targets.pick([])[0] for _ in range(3)}, {"a", "b", "c"})

    def test_new_chats_spread_over_the_replicas_while_earlier_ones_run(self) -> None:
        # Each chat is still running when the next one starts (an agent's first request).
        targets = router.Targets(["a", "b"], ranks=4)
        picked = []
        for number in range(8):
            picked.append(targets.pick(router.prefix_keys(_chat("system", f"task {number}"))))
            targets.running[picked[-1]] += 1
        self.assertEqual([backend for backend, _ in picked], ["a", "b"] * 4)
        self.assertEqual(len(set(picked)), 8)
        # and after one finishes, its engine (now the idlest) takes the next new chat
        targets.running[picked[5]] -= 1
        self.assertEqual(targets.pick(router.prefix_keys(_chat("system", "task 8"))), picked[5])

    def test_a_body_without_messages_has_no_keys(self) -> None:
        for body in (b"", b"not json", b'{"prompt": [1, 2]}', b"[1]"):
            self.assertEqual(router.prefix_keys(body), [])


class ProxyTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.healthy = True

        async def health(request):
            return web.Response(status=200 if self.healthy else 503)

        async def chat(request):
            reply = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await reply.prepare(request)
            await reply.write(f"data: rank {request.headers[router.RANK_HEADER]}\n\n".encode())
            await reply.write((await request.read()) + b"\n")
            return reply

        backend = web.Application()
        backend.router.add_get("/health", health)
        backend.router.add_post("/v1/chat/completions", chat)
        server = TestServer(backend)
        await server.start_server()
        self.addAsyncCleanup(server.close)
        self.url = str(server.make_url("")).rstrip("/")

    async def _client(self, backends):
        client = TestClient(TestServer(router.application(backends, ranks=1)))
        await client.start_server()
        self.addAsyncCleanup(client.close)
        return client

    async def test_a_request_and_its_streamed_reply_pass_through_with_the_rank(self) -> None:
        client = await self._client([self.url])
        body = _chat("system", "task")

        reply = await client.post("/v1/chat/completions", data=body)

        self.assertEqual(reply.status, 200)
        self.assertEqual(reply.content_type, "text/event-stream")
        self.assertEqual(await reply.read(), b"data: rank 0\n\n" + body + b"\n")

    async def test_health_waits_for_every_replica(self) -> None:
        client = await self._client([self.url, "http://127.0.0.1:1"])
        reply = await client.get("/health")
        self.assertEqual((reply.status, await reply.json()), (503, {"replicas": 2, "healthy": 1}))
        self.assertEqual((await (await self._client([self.url])).get("/health")).status, 200)

    async def test_a_replica_that_cannot_be_reached_is_a_502(self) -> None:
        client = await self._client(["http://127.0.0.1:1"])
        self.assertEqual((await client.post("/v1/chat/completions", data=b"{}")).status, 502)

    async def test_a_replica_that_closes_idle_connections_costs_no_request(self) -> None:
        # vLLM does after 5 s. This one closes whenever a second request arrives on a connection.
        async def answer_once(reader, writer):
            await reader.read(65536)
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
            await writer.drain()
            await reader.read(65536)
            writer.close()

        server = await asyncio.start_server(answer_once, "127.0.0.1", 0)
        self.addCleanup(server.close)
        client = await self._client([f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"])

        statuses = [(await client.post("/v1/chat/completions", data=b"{}")).status for _ in range(3)]

        self.assertEqual(statuses, [200, 200, 200])

    async def test_a_reply_that_breaks_off_is_not_passed_on_as_complete(self) -> None:
        async def half(reader, writer):
            await reader.read(65536)
            writer.write(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n4\r\ndata\r\n")
            await writer.drain()
            writer.close()

        server = await asyncio.start_server(half, "127.0.0.1", 0)
        self.addCleanup(server.close)
        client = await self._client([f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"])

        reply = await client.post("/v1/chat/completions", data=b"{}")
        with self.assertRaises(aiohttp.ClientPayloadError):
            await reply.read()

    async def test_a_caller_that_gives_up_closes_the_replicas_request(self) -> None:
        closed = asyncio.Event()

        async def endless(request):
            reply = web.StreamResponse()
            await reply.prepare(request)
            try:
                while True:
                    await reply.write(b"data: token\n\n")
                    await asyncio.sleep(0.01)
            finally:
                closed.set()

        backend = web.Application()
        backend.router.add_post("/v1/completions", endless)
        server = TestServer(backend, handler_cancellation=True)
        await server.start_server()
        self.addAsyncCleanup(server.close)
        front = TestServer(router.application([str(server.make_url("")).rstrip("/")], ranks=1), handler_cancellation=True)
        client = TestClient(front)
        await client.start_server()
        self.addAsyncCleanup(client.close)

        reply = await client.post("/v1/completions", data=b"{}")
        await reply.content.readany()
        reply.close()

        await asyncio.wait_for(closed.wait(), 5)


if __name__ == "__main__":
    unittest.main()
