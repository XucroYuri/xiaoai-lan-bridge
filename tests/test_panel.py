"""Exercise the management page through loopback HTTP with simulated speakers."""
import asyncio
import os
import re
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, create_autospec, patch

from aiohttp import ClientSession, web

from xiaoai_lan_bridge.errors import LoginRequired, XiaomiError
from xiaoai_lan_bridge.instance import exclusive_voice
from xiaoai_lan_bridge.models import Speaker, VoiceEvent
from xiaoai_lan_bridge.panel import create_app, serve_panel
from xiaoai_lan_bridge.xiaomi import XiaomiClient


_TEST_PROMPT = "这是一条家庭助手试播。听到后，请在管理页确认。"
_CONFIG = '[gateway]\nmodel = "auto"\n'


class PanelTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.config = self.directory / "bridge.toml"
        self.token = self.directory / "data" / "mi-token.json"
        self.client = ClientSession()
        self.addAsyncCleanup(self.client.close)
        self.assets = self.directory / "assets"
        web_assets = self.assets / "web"
        web_assets.mkdir(parents=True)
        (web_assets / "index.html").write_text('<meta name="home-action" content="{{CSRF_TOKEN}}">', encoding="utf-8")
        (web_assets / "app.js").write_text('"use strict";', encoding="utf-8")
        (web_assets / "style.css").write_text("body {}", encoding="utf-8")
        self.enterContext(patch("xiaoai_lan_bridge.panel.files", return_value=self.assets))

    async def serve(self, *, demo=False):
        runner = web.AppRunner(create_app(self.config, demo=demo), access_log=None)
        await runner.setup()
        self.addAsyncCleanup(runner.cleanup)
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        self.port = runner.addresses[0][1]
        self.origin = f"http://127.0.0.1:{self.port}"
        async with self.client.get(self.origin + "/") as response:
            self.assertEqual(response.status, 200)
            self.assertEqual(response.content_type, "text/html")
            self.assertEqual(response.headers["Cache-Control"], "no-store")
            self.assertIn("default-src 'self'", response.headers["Content-Security-Policy"])
            self.assertIn("frame-ancestors 'none'", response.headers["Content-Security-Policy"])
            page = await response.text()
        self.csrf = re.search(r'content="([\w-]+)"', page)[1]
        return runner

    async def state(self):
        async with self.client.get(self.origin + "/api/state") as response:
            self.assertEqual(response.status, 200)
            self.assertEqual(response.headers["Cache-Control"], "no-store")
            return await response.json()

    async def post(self, action, device=None, *, expect=200):
        body = {"action": action} if device is None else {"action": action, "device": device}
        headers = {"Origin": self.origin, "X-Home-Action": self.csrf}
        async with self.client.post(self.origin + "/api/action", json=body, headers=headers) as response:
            self.assertEqual(response.status, expect)
            result = await response.json()
        self.assertIsInstance(result["status"], str)
        self.assertTrue(result["status"])
        return result["state"]

    def write_token(self):
        self.token.parent.mkdir(mode=0o700, exist_ok=True)
        self.token.write_text('{"userId":"fixture-account","micoapi":["fixture-key","fixture-token"]}', encoding="utf-8")
        self.token.chmod(0o600)

    def simulate_xiaomi(self, *speakers):
        client = create_autospec(XiaomiClient, instance=True)
        client.player_stop = AsyncMock()
        client.list_speakers.return_value = list(speakers)
        client.conversation.return_value = []
        self.enterContext(patch("xiaoai_lan_bridge.panel.XiaomiClient", return_value=client))
        return client

    async def test_demo_click_flow_uses_memory_only(self):
        for name in ("load_config", "XiaomiClient", "ChatGateway", "BridgeRuntime"):
            self.enterContext(patch(f"xiaoai_lan_bridge.panel.{name}", side_effect=AssertionError(name)))
        self.enterContext(patch("xiaoai_lan_bridge.routing.resolve_voice_gateway", side_effect=AssertionError("network")))
        await self.serve(demo=True)
        initial = await self.state()
        self.assertEqual((initial["mode"], initial["phase"]), ("demo", "ready"))
        devices = initial["devices"]
        self.assertEqual(len({d["id"] for d in devices}), 3)
        self.assertFalse(any(d["verified"] or d["tested"] for d in devices))
        first = devices[0]["id"]
        self.assertEqual(await self.post("refresh"), initial)
        self.assertEqual(await self.post("start", expect=409), initial)
        self.assertEqual(await self.post("confirm", first, expect=409), initial)
        tested = await self.post("test", first)
        self.assertEqual(await self.post("test", first), tested)
        self.assertTrue(tested["devices"][0]["tested"])
        self.assertFalse(tested["devices"][0]["verified"])
        confirmed = await self.post("confirm", first)
        self.assertEqual(await self.post("confirm", first), confirmed)
        self.assertTrue(confirmed["devices"][0]["verified"])
        running = await self.post("start")
        self.assertEqual(running["phase"], "running")
        self.assertEqual(await self.post("start"), running)
        paused = await self.post("pause")
        self.assertEqual(paused["phase"], "paused")
        self.assertEqual(await self.post("pause"), paused)
        self.assertEqual(await self.post("start"), running)

    async def test_quiet_and_reject_are_idempotent_and_only_affect_selected_room(self):
        await self.serve(demo=True)
        first, second, *_ = [d['id'] for d in (await self.state())['devices']]
        for room in (first, second):
            await self.post('test', room)
            await self.post('confirm', room)
        running = await self.post('start')
        for room in (first, second):
            quiet = await self.post('quiet', room)
            self.assertEqual(await self.post('quiet', room), quiet)
            self.assertEqual([d['id'] for d in quiet['devices'] if d['quiet']], [room])
            self.assertEqual(await self.post('resume_room', room), running)
        await self.post('pause')
        rejected = await self.post('reject', first)
        self.assertEqual(await self.post('reject', first), rejected)
        self.assertEqual([d['id'] for d in rejected['devices'] if d['verified']], [second])
        await self.post('confirm', first, expect=409)

    async def test_cli_awaitable_binds_only_loopback_and_releases_listener(self):
        ready = asyncio.get_running_loop().create_future()
        start = web.TCPSite.start

        async def notify(site):
            await start(site)
            ready.set_result(site._runner)

        with patch.object(web.TCPSite, "start", notify):
            serving = asyncio.create_task(serve_panel(self.config, port=0, demo=True))
            try:
                runner = await asyncio.wait_for(ready, timeout=3)
                [(host, port)] = runner.addresses
                self.assertEqual(host, "127.0.0.1")
                async with self.client.get(f"http://{host}:{port}/api/state") as response:
                    self.assertEqual((await response.json())["mode"], "demo")
            finally:
                serving.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await serving
        self.assertEqual(runner.addresses, [])

    async def test_http_rejects_nonlocal_or_untrusted_requests(self):
        await self.serve(demo=True)
        for path, content_type in (("/app.js", "text/javascript"), ("/style.css", "text/css")):
            async with self.client.get(self.origin + path) as response:
                self.assertEqual(response.status, 200)
                self.assertEqual(response.content_type, content_type)
                self.assertNotIn(self.csrf, await response.text())
        async with self.client.get(self.origin + "/web/index.html") as response:
            self.assertEqual(response.status, 404)
        for headers in ({"Host": f"invalid.example:{self.port}"}, {"Host": "localhost"},
                        {"Host": "127.0.0.1:0"}, {"X-Forwarded-Host": "localhost"},
                        {"X-Forwarded": "unused"}, {"Forwarded": "host=localhost"}):
            with self.subTest(headers=headers):
                async with self.client.get(self.origin + "/", headers=headers) as response:
                    self.assertEqual(response.status, 403)
                    self.assertEqual(response.headers["Cache-Control"], "no-store")
                    self.assertNotIn(self.csrf, await response.text())
        localhost = f"localhost:{self.port}"
        good = {"Origin": self.origin, "X-Home-Action": self.csrf}
        for headers in ({}, {"Origin": self.origin}, {"X-Home-Action": self.csrf},
                        good | {"X-Home-Action": "wrong"}, good | {"Origin": "null"},
                        good | {"Origin": "https://outside.example"},
                        good | {"Origin": self.origin + "/"}, good | {"Host": localhost},
                        good | {"X-Forwarded-For": "127.0.0.1"}):
            with self.subTest(headers={key: value for key, value in headers.items() if key != "X-Home-Action"}):
                async with self.client.post(self.origin + "/api/action", headers=headers,
                                            json={"action": "refresh"}) as response:
                    self.assertEqual(response.status, 403)
                    self.assertNotIn("state", await response.json())
        async with self.client.post(self.origin + "/api/action", json={"action": "refresh"},
                                    headers=good | {"Host": localhost, "Origin": "http://" + localhost}) as response:
            self.assertEqual(response.status, 200)
        for content_type, data, expected in (
            ("text/plain", "{}", 415), ("application/json", "{", 400),
            ("application/json", '{"action": []}', 400),
            ("application/json", '{"action":"test","device":"x","text":"ignored"}', 400),
            ("application/json", '{"action":"refresh","device":"' + "a" * 2048 + '"}', 413),
        ):
            with self.subTest(expected=expected):
                async with self.client.post(self.origin + "/api/action", data=data,
                                            headers=good | {"Content-Type": content_type}) as response:
                    self.assertEqual(response.status, expected)
                    self.assertEqual((await response.json())["state"]["phase"], "ready")

    async def test_live_needs_config_and_real_cached_grant_before_discovery(self):
        await self.serve()
        self.assertEqual((await self.state())["phase"], "needs_config")
        self.config.write_text(_CONFIG, encoding="utf-8")
        self.assertEqual((await self.post("refresh", expect=409))["phase"], "needs_login")
        self.token.parent.mkdir(mode=0o700)
        self.token.write_text("{}", encoding="utf-8")
        self.assertEqual((await self.post("refresh", expect=409))["phase"], "needs_login")
        first = Speaker("原厂名称", "L05B", "private-mina-id", "private-miot-did")
        other = Speaker("另一房间", "LX04", "other-mina-id", "other-miot-did")
        listed = self.enterContext(patch.object(XiaomiClient, "list_speakers", return_value=[first, other]))
        spoken = self.enterContext(patch.object(XiaomiClient, "speak"))
        history = self.enterContext(patch.object(XiaomiClient, "conversation"))
        self.write_token()
        state = await self.post("refresh")
        self.assertEqual((state["mode"], state["phase"]), ("live", "ready"))
        self.assertEqual({d["hardware"] for d in state["devices"]}, {"L05B", "LX04"})
        listed.assert_awaited_once()
        spoken.assert_not_awaited()
        history.assert_not_awaited()
        self.assertEqual(self.config.read_text(encoding="utf-8"), _CONFIG)

    async def test_live_uses_existing_selection_and_invalidates_rebound_or_replaced_sessions(self):
        first = Speaker("原厂名称", "L05B", "private-mina-id", "private-miot-did")
        other = Speaker("另一房间", "LX04", "other-mina-id", "other-miot-did")
        xiaomi = self.simulate_xiaomi(first, other)
        text = _CONFIG + '[[speakers]]\nname="房间 private-mina-id"\nhardware="L05B"\ntts_mode="mina"\n'
        self.config.write_text(text, encoding="utf-8")
        self.write_token()
        await self.serve()
        self.assertEqual((await self.state())["phase"], "needs_check")
        xiaomi.list_speakers.assert_not_awaited()
        refreshed = await self.post("refresh")
        self.assertEqual(len(refreshed["devices"]), 1)
        original_id = refreshed["devices"][0]["id"]
        for secret in (first.mina_id, first.miot_did, "fixture-account", "fixture-token"):
            self.assertNotIn(secret, repr(refreshed))
        self.assertEqual(await self.post("test", first.mina_id, expect=409), refreshed)
        clock = self.enterContext(patch("xiaoai_lan_bridge.panel.time"))
        clock.monotonic.return_value = 0
        await self.post("test", original_id)
        confirmed = await self.post("confirm", original_id)
        self.assertEqual(await self.post("refresh"), confirmed)
        xiaomi.speak.assert_awaited_once_with(first, _TEST_PROMPT, "mina")
        await self.post("test", original_id)  # A duplicate cannot revoke or repeat an accepted test.
        xiaomi.speak.assert_awaited_once()

        replacement = Speaker("新房间", "L05B", "new-mina-id", "new-miot-did")
        xiaomi.list_speakers.return_value = [replacement, other]
        rebound = await self.post("refresh")
        rebound_id = rebound["devices"][0]["id"]
        self.assertNotEqual(original_id, rebound_id)
        self.assertFalse(rebound["devices"][0]["verified"] or rebound["devices"][0]["tested"])
        await self.post("confirm", original_id, expect=409)
        await self.post("test", rebound_id, expect=429)
        xiaomi.speak.assert_awaited_once()
        clock.monotonic.return_value = 15
        await self.post("test", rebound_id)
        swap = self.token.with_suffix(".new")
        swap.write_text('{"userId":"another-account","micoapi":["new-key","new-token"]}', encoding="utf-8")
        swap.chmod(0o600)
        os.replace(swap, self.token)
        changed = await self.post("refresh")
        self.assertNotEqual(changed["devices"][0]["id"], rebound_id)
        self.assertFalse(changed["devices"][0]["tested"])
        await self.post("start", expect=409)
        self.assertEqual(self.config.read_text(encoding="utf-8"), text)

    async def test_test_cooldown_covers_failed_and_completed_requests(self):
        xiaomi = self.simulate_xiaomi(Speaker("原厂名称", "L05B", "one-mina-id", "one-miot-did"))
        self.config.write_text(_CONFIG, encoding="utf-8")
        self.write_token()
        await self.serve()
        device_id = (await self.post("refresh"))["devices"][0]["id"]
        clock = self.enterContext(patch("xiaoai_lan_bridge.panel.time"))
        clock.monotonic.return_value = 0
        xiaomi.speak.side_effect = XiaomiError("private exception content")
        unsuccessful = await self.post("test", device_id, expect=502)
        self.assertFalse(unsuccessful["devices"][0]["tested"])
        await self.post("confirm", device_id, expect=409)
        await self.post("test", device_id, expect=429)
        xiaomi.speak.assert_awaited_once()
        xiaomi.speak.side_effect = None
        clock.monotonic.return_value = 15
        first, duplicate = await asyncio.gather(self.post("test", device_id), self.post("test", device_id))
        self.assertEqual(first, duplicate)
        self.assertEqual(xiaomi.speak.await_count, 2)
        await self.post("confirm", device_id)
        clock.monotonic.return_value = 30
        pending = await self.post("test", device_id)
        self.assertTrue(pending["devices"][0]["tested"])
        self.assertFalse(pending["devices"][0]["verified"])
        self.assertEqual(xiaomi.speak.await_count, 3)

    async def test_live_start_only_uses_confirmed_speaker_and_pause_cancels_answer(self):
        target = Speaker("首选房间", "L05B", "first-mina", "first-miot")
        other = Speaker("另一房间", "LX04", "second-mina", "second-miot")
        xiaomi = self.simulate_xiaomi(target, other)
        self.config.write_text(_CONFIG, encoding="utf-8")
        self.write_token()
        entered_answer = asyncio.Event()
        cancelled_answer = asyncio.Event()

        async def conversation(speaker):
            self.assertEqual(speaker, target)
            return [VoiceEvent(speaker.mina_id, "问问人工智能 私人历史问题", time.time_ns() // 1_000_000 + 10, "request")]

        async def answer(*_):
            entered_answer.set()
            try:
                await asyncio.Future()
            finally:
                cancelled_answer.set()

        xiaomi.conversation.side_effect = conversation
        gateway = AsyncMock()
        gateway.__aenter__.return_value = gateway
        gateway.answer.side_effect = answer
        gateway_factory = self.enterContext(patch("xiaoai_lan_bridge.panel.ChatGateway", return_value=gateway))
        resolver = self.enterContext(patch("xiaoai_lan_bridge.routing.resolve_voice_gateway", return_value="resolved-model"))
        await self.serve()
        target_id = (await self.post("refresh"))["devices"][0]["id"]
        await self.post("start", expect=409)
        resolver.assert_not_awaited()
        await self.post("test", target_id)
        await self.post("confirm", target_id)
        first, repeat = await asyncio.gather(self.post("start"), self.post("start"))
        self.assertEqual(first, repeat)
        self.assertEqual(first["phase"], "running")
        resolver.assert_awaited_once()
        self.assertEqual(gateway_factory.call_args.args[1], "resolved-model")
        await asyncio.wait_for(entered_answer.wait(), timeout=3)
        paused = await self.post("pause")
        self.assertTrue(cancelled_answer.is_set())
        self.assertEqual(paused["phase"], "paused")
        self.assertTrue(paused["devices"][0]["verified"])
        self.assertFalse(paused["devices"][1]["verified"])
        self.assertNotIn("私人历史问题", repr(paused))
        gateway.__aexit__.assert_awaited_once()
        await self.post("start")
        self.token.unlink()
        expired = await self.state()
        self.assertEqual(expired["phase"], "needs_login")
        self.assertEqual(expired["devices"], [])
        self.assertEqual(gateway.__aexit__.await_count, 2)
        xiaomi.speak.assert_awaited_once_with(target, _TEST_PROMPT, "auto")
        xiaomi.player_stop.assert_not_awaited()

    async def test_only_latest_unconfirmed_test_can_be_accepted(self):
        await self.serve(demo=True)
        first, second, third = [d["id"] for d in (await self.state())["devices"]]
        await self.post("test", first)
        pending = await self.post("test", second)
        self.assertFalse(pending["devices"][0]["tested"])
        await self.post("confirm", first, expect=409)
        await self.post("confirm", second)
        pending = await self.post("test", third)
        self.assertTrue(pending["devices"][1]["verified"])
        self.assertTrue(pending["devices"][2]["tested"])
        self.assertFalse(pending["devices"][2]["verified"])

    async def test_start_rechecks_ownership_and_gateway_failure_can_be_retried(self):
        first = Speaker("房间", "S12", "one-mina-id", "one-miot-did")
        second = Speaker("其他房间", "S12", "two-mina-id", "two-miot-did")
        xiaomi = self.simulate_xiaomi(first)
        self.config.write_text(_CONFIG, encoding="utf-8")
        self.write_token()
        resolver = self.enterContext(patch("xiaoai_lan_bridge.routing.resolve_voice_gateway"))
        resolver.side_effect = RuntimeError("private gateway route and key")
        await self.serve()
        first_id = (await self.post("refresh"))["devices"][0]["id"]
        await self.post("test", first_id)
        await self.post("confirm", first_id)
        with exclusive_voice(self.token):
            busy = await self.post("start", expect=409)
        self.assertEqual(busy["phase"], "error")
        self.assertTrue(busy["devices"][0]["verified"])
        resolver.assert_not_awaited()
        failed = await self.post("start", expect=503)
        self.assertEqual(failed["phase"], "error")
        self.assertNotIn("private gateway", repr(failed))
        resolver.side_effect = None
        resolver.return_value = "resolved-model"
        self.assertEqual((await self.post("start"))["phase"], "running")
        await self.post("pause")
        xiaomi.list_speakers.return_value = [first, second]
        ambiguous = await self.post("start", expect=409)
        self.assertEqual(ambiguous["phase"], "needs_check")
        self.assertEqual(ambiguous["devices"], [])
        self.assertEqual(resolver.await_count, 2)
        xiaomi.speak.assert_awaited_once()

    async def test_configuration_change_during_gateway_lookup_revokes_old_start(self):
        self.simulate_xiaomi(Speaker("房间", "S12", "one-mina-id", "one-miot-did"))
        self.config.write_text(_CONFIG, encoding="utf-8")
        self.write_token()
        await self.serve()
        device_id = (await self.post("refresh"))["devices"][0]["id"]
        await self.post("test", device_id)
        await self.post("confirm", device_id)

        async def change_config(_):
            self.config.write_text(_CONFIG + '[[speakers]]\nname="另一个房间"\nhardware="LX04"\n', encoding="utf-8")
            return "resolved-model"

        self.enterContext(patch("xiaoai_lan_bridge.routing.resolve_voice_gateway", side_effect=change_config))
        runtime = self.enterContext(patch("xiaoai_lan_bridge.panel.BridgeRuntime"))
        updated = await self.post("start", expect=409)
        self.assertEqual(updated["phase"], "needs_check")
        self.assertEqual(updated["devices"], [])
        runtime.assert_not_called()
        with exclusive_voice(self.token):
            pass  # The rejected start released its lease.

    async def test_runtime_failure_is_redacted_and_refresh_can_recover(self):
        xiaomi = self.simulate_xiaomi(Speaker("原厂名称", "L05B", "one-mina-id", "one-miot-did"))
        self.config.write_text(_CONFIG, encoding="utf-8")
        self.write_token()
        self.enterContext(patch("xiaoai_lan_bridge.routing.resolve_voice_gateway", return_value="resolved-model"))
        runtime = AsyncMock()
        failed = asyncio.Event()

        async def run():
            failed.set()
            raise RuntimeError("private internal exception")

        runtime.run.side_effect = run
        self.enterContext(patch("xiaoai_lan_bridge.panel.BridgeRuntime", return_value=runtime))
        await self.serve()
        device_id = (await self.post("refresh"))["devices"][0]["id"]
        await self.post("test", device_id)
        await self.post("confirm", device_id)
        await self.post("start")
        await asyncio.wait_for(failed.wait(), timeout=3)
        state = await self.state()
        self.assertEqual(state["phase"], "error")
        self.assertEqual(state["devices"], [])
        self.assertNotIn("private internal exception", repr(state))
        recovered = await self.post("refresh")
        self.assertEqual(recovered["phase"], "ready")
        self.assertFalse(recovered["devices"][0]["verified"])
        xiaomi.list_speakers.side_effect = LoginRequired("private expired grant")
        state = await self.post("refresh", expect=409)
        self.assertEqual(state["phase"], "needs_login")
        self.assertNotIn("private expired grant", repr(state))
        xiaomi.close.assert_awaited()
