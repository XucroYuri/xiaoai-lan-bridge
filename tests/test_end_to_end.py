"""Exercise the CLI-to-device flow using a loopback gateway and a fake speaker."""
import argparse
import asyncio
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from aiohttp import web
from aiohttp.test_utils import TestServer

from xiaoai_lan_bridge.cli import _execute
from xiaoai_lan_bridge.config import SpeakerConfig
from xiaoai_lan_bridge.errors import XiaomiError
from xiaoai_lan_bridge.gateway import ChatGateway
from xiaoai_lan_bridge.models import Speaker, VoiceEvent
from xiaoai_lan_bridge.runtime import BridgeRuntime, SelectedSpeaker

from tests.test_runtime import Clock, config


class IntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_voice_question_reaches_gateway_and_only_the_target_speaker(self):
        requests = []
        spoken = []
        heard = asyncio.Event()
        on_close = asyncio.Event()

        async def respond(request):
            requests.append(await request.json())
            return web.json_response({'choices': [{'message': {'content': '测试回答'}}]})

        app = web.Application()
        app.router.add_post('/v1/chat/completions', respond)
        runner = web.AppRunner(app)
        await runner.setup()
        self.addAsyncCleanup(runner.cleanup)
        site = web.TCPSite(runner, '127.0.0.1', 0)
        await site.start()
        port = runner.addresses[0][1]
        device = Speaker('房间', 'L05B', 'mina-fixture', 'miot-fixture')

        class SimulatedXiaomi:
            def __init__(self, token_path):
                self.event = None

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_):
                on_close.set()

            async def list_speakers(self):
                return [device, Speaker('另一间', 'LX04', 'mina-other', 'miot-other')]

            async def conversation(self, speaker):
                if self.event is None:
                    self.event = VoiceEvent(speaker.mina_id, '问问人工智能：蓝色', int(time.time() * 1000) + 1, 'fixture-id')
                return [self.event]

            async def speak(self, speaker, text, tts_mode):
                spoken.append((speaker.mina_id, text, tts_mode))
                heard.set()

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'bridge.toml'
            path.write_text(
                f'[bridge]\npoll_interval_seconds=2\n'
                f'[gateway]\nbase_url="http://127.0.0.1:{port}/v1"\nmodel="fixture-model"\n'
                'allow_external_voice=true\n'
                '[[speakers]]\nname="Play"\nhardware="L05B"\ntts_mode="auto"\n',
                encoding='utf-8',
            )
            args = argparse.Namespace(config=path, command='run', only='Play', dry_run=False)
            with patch('xiaoai_lan_bridge.cli.XiaomiClient', SimulatedXiaomi):
                task = asyncio.create_task(_execute(args))
                try:
                    await asyncio.wait_for(heard.wait(), timeout=5)
                finally:
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)

        self.assertTrue(on_close.is_set())
        self.assertEqual(spoken, [('mina-fixture', '测试回答', 'auto')])
        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0]['model'], 'fixture-model')
        self.assertEqual(requests[0]['messages'][-1], {'role': 'user', 'content': '蓝色'})
        self.assertFalse(requests[0]['stream'])


class DeliveryIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.clock = Clock()
        self.selected = SelectedSpeaker(Speaker('房间', 'L05B', 'mina-fixture', 'miot-fixture'),
                                        SpeakerConfig('房间', 'L05B'))
        self.records = []
        self.spoken = []
        self.requests = []
        self.reply_for = {}
        self.tts_errors = {}
        self.run_worker = None

    async def conversation(self, speaker):
        self.assertEqual(speaker, self.selected.speaker)
        return self.records

    async def speak(self, speaker, text, tts_mode):
        self.assertEqual(speaker, self.selected.speaker)
        self.assertEqual(tts_mode, 'auto')
        if text in self.tts_errors:
            raise self.tts_errors[text]
        self.spoken.append(text)

    async def player_stop(self, *_):
        self.fail('The bridge must leave native audio playback alone')

    async def record_question(self, request):
        messages = (await request.json())['messages']
        self.requests.append(messages)
        return messages[-1]['content']

    def completion(self, question):
        content = self.reply_for.get(question, '答 ' + question)
        return web.json_response({'choices': [{'message': {'content': content}}]})

    async def respond(self, request):
        return self.completion(await self.record_question(request))

    async def start_bridge(self, handler, **gateway_options):
        app = web.Application(handler_args={'handler_cancellation': True})
        app.router.add_post('/v1/chat/completions', handler)
        server = TestServer(app, host='127.0.0.1')
        await server.start_server()
        self.addAsyncCleanup(server.close)
        gateway = ChatGateway(str(server.make_url('/v1')), 'fixture-model', history_turns=2, **gateway_options)
        await gateway.open()
        self.addAsyncCleanup(gateway.close)
        settings = replace(config([self.selected.config]), history_turns=2)
        self.runtime = BridgeRuntime(settings, [self.selected], self, gateway, clock=self.clock)
        self.run_worker = asyncio.create_task(self.runtime._worker(self.selected))
        self.addAsyncCleanup(self.stop_worker)

    async def stop_worker(self):
        self.run_worker.cancel()
        await asyncio.gather(self.run_worker, return_exceptions=True)

    async def publish(self, text):
        self.clock.value += 1
        record = VoiceEvent(self.selected.speaker.mina_id, text, int(self.clock.value * 1000), str(self.clock.value))
        self.records = [record]
        await self.runtime.poll_once(self.selected)

    async def wait_until_idle(self):
        await asyncio.wait_for(self.runtime._queues[self.selected.speaker.mina_id].join(), 2)
        self.assertFalse(self.run_worker.done())

    async def test_next_poll_cancels_real_http_request_and_keeps_worker_alive(self):
        response_started = asyncio.Event()
        release_body = asyncio.Event()
        connection_closed = asyncio.Event()

        async def respond(request):
            question = await self.record_question(request)
            if question == '取消这条':
                response = web.StreamResponse(headers={'Content-Type': 'application/json'})
                await response.prepare(request)
                await response.write(b'{')
                response_started.set()
                try:
                    await release_body.wait()
                except asyncio.CancelledError:
                    connection_closed.set()
                    raise
                return response
            return self.completion(question)

        await self.start_bridge(respond, timeout_seconds=10)
        try:
            await self.publish('问问人工智能取消这条')
            await asyncio.wait_for(response_started.wait(), 2)
            await self.publish('小爱同学，取消回答。')
            await asyncio.wait_for(connection_closed.wait(), 2)
            await self.wait_until_idle()
            self.assertEqual(self.spoken, [])

            await self.publish('问问人工智能新问题')
            await self.wait_until_idle()
            self.assertEqual(self.spoken, ['答 新问题'])
            self.assertEqual(self.requests[-1], [{'role': 'user', 'content': '新问题'}])
        finally:
            release_body.set()

    async def test_tts_failure_timeout_or_blank_reply_does_not_pollute_next_request(self):
        await self.start_bridge(self.respond)
        self.reply_for['无可听文本'] = '<think>私有文本</think>'
        self.tts_errors['答 TTS失败'] = XiaomiError('fixture')
        self.tts_errors['答 TTS超时'] = TimeoutError()
        for question in ('受理', 'TTS失败', '无可听文本', 'TTS超时', '最后'):
            await self.publish('问问人工智能' + question)
            await self.wait_until_idle()

        stable_history = [
            {'role': 'user', 'content': '受理'},
            {'role': 'assistant', 'content': '答 受理'},
        ]
        self.assertEqual(self.spoken, ['答 受理', '答 最后'])
        self.assertEqual(self.requests[-1], [*stable_history, {'role': 'user', 'content': '最后'}])
