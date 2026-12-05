"""Exercise the CLI-to-device flow using a loopback gateway and a fake speaker."""
import argparse
import asyncio
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from aiohttp import web

from xiaoai_lan_bridge.cli import _execute
from xiaoai_lan_bridge.models import Speaker, VoiceEvent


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
