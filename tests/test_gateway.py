"""Exercise the gateway against temporary loopback servers."""

import asyncio
import os
import traceback
import unittest
from collections import deque
from unittest.mock import patch

from aiohttp import web
from aiohttp.test_utils import TestServer

from xiaoai_lan_bridge.errors import GatewayError
from xiaoai_lan_bridge.gateway import ChatGateway


def completion(content, **fields):
    message = {"role": "assistant", "content": content, **fields}
    return web.json_response({"choices": [{"message": message}]})


def user(text):
    return {"role": "user", "content": text}


def assistant(text):
    return {"role": "assistant", "content": text}


class GatewayURLTests(unittest.TestCase):
    def test_invalid_base_urls_are_rejected_without_disclosing_the_url(self):
        for url in (
            "http://name:private@localhost/v1", "http://private@localhost/v1",
            "http://:private@localhost/v1", "http://@localhost/v1",
            "http://localhost/v1?key=private", "http://localhost/v1?",
            "http://localhost/v1#private", "http://localhost/v1#",
            "ftp://localhost/v1", "//localhost/v1", "/v1", "http:///v1",
            "http://localhost:bad/v1", "http://localhost/api",
            "http://localhost/v1/chat/completions", "http://localhost/\nv1",
            "http://localhost\\private/v1",
        ):
            with self.subTest(url=url), self.assertRaises(GatewayError) as caught:
                ChatGateway(url, "model")
            self.assertNotIn("private", str(caught.exception))
            self.assertNotIn(url, str(caught.exception))

    def test_https_ipv6_base_and_reply_limits(self):
        base = "https://[::1]:443/prefix/v1/"
        ChatGateway(base, "model", history_turns=0)
        for options in (
            {"history_turns": -1}, {"max_reply_chars": 0},
            {"timeout_seconds": 0}, {"timeout_seconds": float("nan")},
        ):
            with self.subTest(options=options), self.assertRaises(GatewayError):
                ChatGateway(base, "model", **options)


class GatewayTests(unittest.IsolatedAsyncioTestCase):
    async def start_server(self, handler):
        app = web.Application()
        app.router.add_route("*", "/{path:.*}", handler)
        server = TestServer(app, host="127.0.0.1")
        await server.start_server()
        self.addAsyncCleanup(server.close)
        return server

    async def asyncSetUp(self):
        self.requests = []
        self.responses = deque()
        self.handler = None
        self.server = await self.start_server(self.record_request)

    async def record_request(self, request):
        body = await request.json() if request.can_read_body else None
        self.requests.append((request, body))
        if self.handler:
            return await self.handler(request, body)
        if self.responses:
            return self.responses.popleft()
        question = body["messages"][-1]["content"]
        return completion(f"**答 {question}**")

    def gateway(self, base_path="/v1", **options):
        return ChatGateway(str(self.server.make_url(base_path)), "test-model", **options)

    def messages(self):
        return [body["messages"] for _, body in self.requests]

    async def test_post_contract_and_speech_cleanup(self):
        self.responses.append(completion(
            "<think>私有推理</think>\n# 你好，English\n"
            "> - **XiaoAI** 和 `snake_case`，C++ 与 C#。\n"
            "[Read more](https://docs.invalid/ref_(v2))，_thanks_！\n"
            "```text\n中文不会丢。\n```",
            reasoning_content="private field",
        ))
        async with self.gateway("/home/team%2Fblue/v1/", api_key="fixture-key",
                                system_prompt="回答要简洁。") as gateway:
            reply = await gateway.answer("speaker", "你好，what time is it?")
        self.assertEqual(reply, "你好，English XiaoAI 和 snake_case，C++ 与 C#。 Read more，thanks！ 中文不会丢。")
        [(request, body)] = self.requests
        self.assertEqual(request.method, "POST")
        self.assertEqual(request.raw_path, "/home/team%2Fblue/v1/chat/completions")
        self.assertEqual(request.content_type, "application/json")
        self.assertEqual(request.headers["Accept"], "application/json")
        self.assertEqual(request.headers["Authorization"], "Bearer fixture-key")
        self.assertEqual(body, {
            "model": "test-model", "stream": False,
            "messages": [{"role": "system", "content": "回答要简洁。"}, user("你好，what time is it?")],
        })

    async def test_no_key_and_no_environment_proxy(self):
        proxy_calls = []

        async def proxy(request):
            proxy_calls.append(request.method)
            return web.Response(status=502)

        proxy_server = await self.start_server(proxy)
        proxy_url = str(proxy_server.make_url("/"))
        with patch.dict(os.environ, http_proxy=proxy_url, HTTP_PROXY=proxy_url,
                        no_proxy="", NO_PROXY=""):
            async with self.gateway() as gateway:
                self.assertEqual(await gateway.answer("a", "hello"), "答 hello")
        [(request, body)] = self.requests
        self.assertEqual(request.raw_path, "/v1/chat/completions")
        self.assertNotIn("Authorization", request.headers)
        self.assertEqual(body["messages"], [user("hello")])
        self.assertEqual(proxy_calls, [])

    async def test_history_is_bounded_and_isolated_by_device(self):
        async with self.gateway(history_turns=2) as gateway:
            for device, question in (("A", "一"), ("B", "b1"), ("A", "二"),
                                     ("A", "三"), ("A", "四"), ("B", "b2")):
                reply = await gateway.answer(device, question)
                gateway.commit_turn(device, question, reply)
        self.assertEqual(self.messages(), [
            [user("一")], [user("b1")],
            [user("一"), assistant("答 一"), user("二")],
            [user("一"), assistant("答 一"), user("二"), assistant("答 二"), user("三")],
            [user("二"), assistant("答 二"), user("三"), assistant("答 三"), user("四")],
            [user("b1"), assistant("答 b1"), user("b2")],
        ])

    async def test_device_cache_evicts_the_least_recently_successful_device(self):
        with patch("xiaoai_lan_bridge.gateway._MAX_DEVICE_HISTORIES", 2):
            async with self.gateway(history_turns=2) as gateway:
                for device in ("A", "B", "A", "C", "B"):
                    reply = await gateway.answer(device, device)
                    gateway.commit_turn(device, device, reply)
        self.assertEqual(self.messages()[2], [user("A"), assistant("答 A"), user("A")])
        self.assertEqual(self.messages()[-1], [user("B")])

    async def test_zero_turns_disables_history_by_default_and_when_requested(self):
        for options in ({}, {'history_turns': 0}):
            with self.subTest(options=options):
                async with self.gateway(**options) as gateway:
                    reply = await gateway.answer("A", "first")
                    gateway.commit_turn("A", "first", reply)
                    await gateway.answer("A", "second")
                self.assertEqual(self.messages()[-2:], [[user("first")], [user("second")]])

    async def test_model_success_without_confirmation_never_enters_history(self):
        async with self.gateway(history_turns=2) as gateway:
            self.assertEqual(await gateway.answer("A", "unconfirmed"), "答 unconfirmed")
            reply = await gateway.answer("A", "confirmed")
            gateway.commit_turn("A", "confirmed", reply)
            await gateway.answer("A", "after")
        self.assertEqual(self.messages(), [
            [user("unconfirmed")],
            [user("confirmed")],
            [user("confirmed"), assistant("答 confirmed"), user("after")],
        ])

    async def test_failed_responses_are_safe_and_do_not_enter_history(self):
        secret = "sensitive-fixture"
        failures = [
            web.Response(status=503, text=secret),
            web.Response(text=secret, content_type="application/json"),
            web.Response(text=secret, content_type="text/html"),
            web.json_response({"error": secret}), web.json_response({"choices": []}),
            completion(None, reasoning_content=secret), completion(f"<think>{secret}"),
            completion("\n ** ** \n"), completion([{"type": "reasoning", "text": secret}]),
            completion("……！？"), completion("\u200b\u200c\u2060"), completion("。" * 200 + "你好"),
            completion("<think>private</analysis>hidden"), completion("x" * 100_000),
            completion("你好\ud800"),
        ]
        async with self.gateway(api_key=secret, history_turns=2) as gateway:
            reply = await gateway.answer("A", "before")
            gateway.commit_turn("A", "before", reply)
            for response in failures:
                self.responses.append(response)
                with self.subTest(status=response.status), self.assertRaises(GatewayError) as caught:
                    await gateway.answer("A", secret)
                self.assertNotIn(secret, "".join(traceback.format_exception(caught.exception)))
                self.assertLess(len(str(caught.exception)), 90)
                if response.status == 503:
                    self.assertIn("503", str(caught.exception))
            self.assertEqual(await gateway.answer("A", "after"), "答 after")
        self.assertEqual(self.messages()[-1], [user("before"), assistant("答 before"), user("after")])

    async def test_answer_contains_only_spoken_text_and_caps_history_at_the_same_length(self):
        self.responses.append(completion([
            {"type": "reasoning", "text": "hidden"},
            {"type": "text", "text": "隐式推理</think>**你好**，"},
            {"type": "text", "text": "<think>秘密<think>嵌套</think>秘密</think>English!"},
        ], reasoning_content="private"))
        async with self.gateway(max_reply_chars=6, history_turns=2) as gateway:
            reply = await gateway.answer("A", "q")
            self.assertEqual(reply, "你好，Eng")
            gateway.commit_turn("A", "q", reply)
            await gateway.answer("A", "q2")
        self.assertEqual(self.messages()[-1], [user("q"), assistant("你好，Eng"), user("q2")])

    async def test_same_device_waits_and_other_devices_progress(self):
        first_started = asyncio.Event()
        release = asyncio.Event()

        async def respond(request, body):
            question = body["messages"][-1]["content"]
            if question == "first":
                first_started.set()
                await release.wait()
            return completion(question.upper())

        self.handler = respond
        try:
            async with self.gateway(history_turns=2) as gateway, asyncio.TaskGroup() as tasks:
                async def confirm_first():
                    reply = await gateway.answer("A", "first")
                    gateway.commit_turn("A", "first", reply)
                    return reply

                first = tasks.create_task(confirm_first())
                await asyncio.wait_for(first_started.wait(), 3)
                second = tasks.create_task(gateway.answer("A", "second"))
                self.assertEqual(await asyncio.wait_for(gateway.answer("B", "other"), 3), "OTHER")
                self.assertEqual(self.messages(), [[user("first")], [user("other")]])
                release.set()
        finally:
            release.set()
        self.assertEqual((first.result(), second.result()), ("FIRST", "SECOND"))
        self.assertEqual(self.messages()[-1], [user("first"), assistant("FIRST"), user("second")])

    async def test_cancellation_discards_the_turn_and_releases_the_device(self):
        started = asyncio.Event()
        release = asyncio.Event()

        async def respond(request, body):
            if body["messages"][-1]["content"] == "cancel":
                started.set()
                await release.wait()
            return completion("ok")

        self.handler = respond
        async with self.gateway(history_turns=2) as gateway, asyncio.TaskGroup() as tasks:
            pending = tasks.create_task(gateway.answer("A", "cancel"))
            try:
                await asyncio.wait_for(started.wait(), 3)
                pending.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await pending
            finally:
                release.set()
            self.assertEqual(await asyncio.wait_for(gateway.answer("A", "retry"), 3), "ok")
        self.assertEqual(self.messages()[-1], [user("retry")])

    async def test_timeout_releases_device_for_a_retry(self):
        release = asyncio.Event()

        async def respond(request, body):
            if body["messages"][-1]["content"] == "slow":
                await release.wait()
            return completion("ok")

        self.handler = respond
        try:
            async with self.gateway(timeout_seconds=0.15, history_turns=2) as gateway:
                with self.assertRaisesRegex(GatewayError, "超时"):
                    await gateway.answer("A", "slow")
                release.set()
                self.assertEqual(await gateway.answer("A", "retry"), "ok")
        finally:
            release.set()
        self.assertEqual(self.messages()[-1], [user("retry")])

    async def test_redirects_do_not_reach_the_destination(self):
        redirected = []

        async def target(request):
            redirected.append(request.method)
            return completion("unexpected")

        target_server = await self.start_server(target)
        location = str(target_server.make_url("/other?private=redirect-detail"))
        async with self.gateway(api_key="fixture-key") as gateway:
            for status in (301, 302, 303, 307, 308):
                self.responses.append(web.Response(status=status, headers={"Location": location}))
                with self.subTest(status=status), self.assertRaises(GatewayError) as caught:
                    await gateway.answer("A", "private question")
                self.assertIn(str(status), str(caught.exception))
                self.assertNotIn("redirect-detail", str(caught.exception))
        self.assertEqual(redirected, [])
        self.assertEqual(len(self.requests), 5)

    async def test_context_closes_session_even_on_a_network_error(self):
        async def disconnect(request, body):
            request.transport.abort()
            return web.Response()

        self.handler = disconnect
        gateway = self.gateway()
        with self.assertRaises(GatewayError) as caught:
            async with gateway:
                session = gateway._session
                await gateway.open()
                self.assertIs(gateway._session, session)
                await gateway.answer("A", "private question")
        self.assertTrue(session.closed)
        self.assertNotIn("private question", str(caught.exception))
        self.assertNotIn("127.0.0.1", str(caught.exception))
        await gateway.close()
        self.handler = None
        await gateway.open()
        try:
            self.assertEqual(await gateway.answer("A", "retry"), "答 retry")
        finally:
            await gateway.close()
        self.assertEqual(self.messages()[-1], [user("retry")])
