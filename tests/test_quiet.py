import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock

from xiaoai_lan_bridge.config import SpeakerConfig
from xiaoai_lan_bridge.errors import ConfigurationError
from xiaoai_lan_bridge.instance import exclusive_voice
from xiaoai_lan_bridge.models import Speaker, VoiceEvent
from xiaoai_lan_bridge.runtime import BridgeRuntime, SelectedSpeaker
from tests.test_runtime import Clock, config


class QuietTests(unittest.IsolatedAsyncioTestCase):
    async def test_quiet_room_drops_pending_work_skips_cloud_and_restores_only_new_events(self):
        clock = Clock()
        rooms = [SelectedSpeaker(Speaker(name, name, name, name), SpeakerConfig(name, name)) for name in ('A', 'B')]
        xiaomi = AsyncMock()
        xiaomi.conversation.return_value = []
        runtime = BridgeRuntime(config([r.config for r in rooms]), rooms, xiaomi, AsyncMock(), clock=clock)
        clock.value += 1
        event = VoiceEvent('A', '问问人工智能 你好', int(clock() * 1000), 'first')
        self.assertTrue(runtime.accept(rooms[0], event))
        runtime.set_quiet('A', True)
        await runtime.poll_once(rooms[0])
        await runtime.poll_once(rooms[1])
        xiaomi.conversation.assert_awaited_once_with(rooms[1].speaker)
        self.assertTrue(runtime._queues['A'].empty())
        clock.value += 2
        runtime.set_quiet('A', False)
        self.assertFalse(runtime.accept(rooms[0], event))
        clock.value += 1
        self.assertTrue(runtime.accept(rooms[0], VoiceEvent('A', event.text, int(clock() * 1000), 'next')))

    def test_same_local_grant_cannot_run_two_voices(self):
        with tempfile.TemporaryDirectory() as folder:
            grant = Path(folder) / 'grant.json'
            with exclusive_voice(grant):
                with self.assertRaises(ConfigurationError):
                    with exclusive_voice(grant):
                        self.fail('two exclusive voices')
            with exclusive_voice(grant):
                pass
