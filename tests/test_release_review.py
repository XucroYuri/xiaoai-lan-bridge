import argparse
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

from xiaoai_lan_bridge.cli import _execute
from xiaoai_lan_bridge.config import initialize_config, SpeakerConfig
from xiaoai_lan_bridge.errors import ConfigurationError
from xiaoai_lan_bridge.gateway import ChatGateway
from xiaoai_lan_bridge.models import Speaker
from xiaoai_lan_bridge.panel import _Panel, _Device, _ActionError
from xiaoai_lan_bridge.runtime import SelectedSpeaker


class ActivationBoundaryTests(unittest.IsolatedAsyncioTestCase):
    async def test_init_then_live_run_requires_explicit_selection_even_with_only(self):
        with tempfile.TemporaryDirectory() as directory, patch('xiaoai_lan_bridge.cli.XiaomiClient') as client:
            path = Path(directory) / 'bridge.toml'
            initialize_config(path)
            for name in (None, 'Play'):
                with self.subTest(name=name), self.assertRaises(ConfigurationError):
                    await _execute(argparse.Namespace(config=path, command='run', only=name, dry_run=False))
            client.assert_not_called()

    async def test_trial_does_not_speak_if_binding_is_replaced_at_last_check(self):
        panel = _Panel(Path('/unused/config.toml'), demo=False)
        xiaomi = AsyncMock()
        panel.client = xiaomi
        device = _Device(SelectedSpeaker(Speaker('fixture', 'L05B', 'fixture', '1'), SpeakerConfig('Play','L05B')))
        panel.devices[device.id] = device
        async def recheck():
            panel.devices.clear()
        with patch.object(panel, '_check_local', side_effect=recheck), self.assertRaises(_ActionError):
            await panel._test(device, 0)
        xiaomi.speak.assert_not_awaited()

    def test_http_localhost_transport_is_pinned_for_both_gateway_types(self):
        for port in (11434, 3425):
            for host in ('localhost', 'LOCALHOST'):
                with self.subTest(port=port, host=host):
                    gateway = ChatGateway(f'http://{host}:{port}/v1', 'demo', api_key='synthetic')
                    self.assertEqual(gateway._url, f'http://127.0.0.1:{port}/v1/chat/completions')
