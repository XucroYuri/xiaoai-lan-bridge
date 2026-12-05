import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, patch

from xiaoai_lan_bridge.config import initialize_config, load_config, suggested_speakers
from xiaoai_lan_bridge.errors import ConfigurationError, GatewayError
from xiaoai_lan_bridge.routing import resolve_voice_gateway


class SetupTests(unittest.TestCase):
    def test_initial_config_defaults_and_never_overwrites_existing_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'bridge.toml'
            self.assertTrue(initialize_config(path))
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            config = load_config(path, require_speakers=False)
            self.assertEqual(config.gateway_model, 'auto')
            self.assertFalse(config.allow_external_voice)
            path.write_text('[gateway]\nmodel="my-model"\n', encoding='utf-8')
            self.assertFalse(initialize_config(path))
            self.assertEqual(load_config(path, require_speakers=False).gateway_model, 'my-model')

    def test_device_suggestions_are_only_existing_supported_families(self):
        self.assertEqual([item.name for item in suggested_speakers(['s12a', 'L05C', 'LX04', 'S12'])], ['初代', '触屏'])
        self.assertEqual(suggested_speakers([]), ())


class RoutingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / 'bridge.toml'
        initialize_config(path)
        with patch.dict(os.environ, {'XIAOAI_AI_API_KEY': ''}):
            self.config = load_config(path, require_speakers=False)

    async def test_local_auto_ignores_cloud_embedding_and_experimental_models(self):
        async def response(session, url, data=None):
            if url.endswith('/api/tags'):
                return {'models': [
                    {'name': 'zero:latest', 'size': 0},
                    {'name': 'remote:cloud', 'size': 1},
                    {'name': 'distant', 'size': 2, 'remote_host': 'example.invalid'},
                    {'name': 'disguised', 'size': 3},
                    {'name': 'embed:latest', 'size': 4},
                    {'name': 'chat-uncensored:latest', 'size': 5},
                    {'name': 'sensible:latest', 'size': 6},
                ]}
            return {
                'disguised': {'capabilities': ['completion'], 'remote_model': 'hosted'},
                'embed:latest': {'capabilities': ['embedding']},
                'sensible:latest': {'capabilities': ['completion']},
            }[data['model']]

        with patch('xiaoai_lan_bridge.routing._ollama_json', new=AsyncMock(side_effect=response)) as lookup:
            self.assertEqual(await resolve_voice_gateway(self.config), 'sensible:latest')
        self.assertTrue(all(call.args[1].startswith('http://127.0.0.1:11434/') for call in lookup.call_args_list))
        self.assertEqual(lookup.await_count, 4)

    async def test_remote_routes_require_opt_in_and_protect_the_key(self):
        for url, enabled, key, allowed in (
            ('http://127.0.0.1:3425/v1', False, 'synthetic', False),
            ('http://127.0.0.1:3425/v1', True, 'synthetic', True),
            ('https://cloud.example/v1', False, 'synthetic', False),
            ('https://cloud.example/v1', True, 'synthetic', True),
            ('http://192.168.1.8:3425/v1', True, 'synthetic', False),
            ('http://192.168.1.8:11434/v1', True, '', True),
            ('http://example.com/v1', True, '', False),
            ('http://[bad-host/v1', True, '', False),
        ):
            with self.subTest(url=url, enabled=enabled), patch('aiohttp.ClientSession') as outbound:
                config = replace(self.config, gateway_base_url=url, gateway_model='chat',
                                 allow_external_voice=enabled, gateway_api_key=key)
                if allowed:
                    self.assertEqual(await resolve_voice_gateway(config), 'chat')
                else:
                    with self.assertRaises(ConfigurationError):
                        await resolve_voice_gateway(config)
                outbound.assert_not_called()

    async def test_local_outage_does_not_send_to_another_service(self):
        with patch('xiaoai_lan_bridge.routing._ollama_json', new=AsyncMock(side_effect=GatewayError('offline'))) as lookup:
            with self.assertRaises(GatewayError):
                await resolve_voice_gateway(self.config)
        lookup.assert_awaited_once()
        self.assertEqual(lookup.call_args.args[1], 'http://127.0.0.1:11434/api/tags')
