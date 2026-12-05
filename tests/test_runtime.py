import asyncio
import logging
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, Mock

from xiaoai_lan_bridge.config import BridgeConfig, SpeakerConfig, load_config
from xiaoai_lan_bridge.errors import ConfigurationError, XiaomiError
from xiaoai_lan_bridge.models import Speaker, VoiceEvent
from xiaoai_lan_bridge.runtime import BridgeRuntime, SelectedSpeaker, select_speakers


def config(speakers):
    return BridgeConfig(
        token_path=Path('/tmp/unused-token'), speakers=tuple(speakers), trigger='问问人工智能',
        poll_interval=3, event_max_age=30, max_question_chars=1000,
        gateway_base_url='http://127.0.0.1:11434/v1', gateway_model='example',
        gateway_api_key='not-to-be-printed', gateway_timeout=30, system_prompt='test',
        max_reply_chars=100, history_turns=0,
    )


class Clock:
    value = 1000.0

    def __call__(self):
        return self.value


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.devices = [
            Speaker('老音箱', 'S12A', 'mina-a', 'miot-a'),
            Speaker('小爱Play', 'L05B', 'mina-b', 'miot-b'),
            Speaker('触屏音箱', 'LX04', 'mina-c', 'miot-c'),
        ]
        self.configuration = (
            SpeakerConfig('客厅', 'MDZ-25-DA'),
            SpeakerConfig('卧室', 'L05B'),
            SpeakerConfig('书房', 'LX04'),
        )

    def test_three_models_resolve_by_unique_hardware(self):
        result = select_speakers(self.configuration, self.devices)
        self.assertEqual([x.speaker.mina_id for x in result], ['mina-a', 'mina-b', 'mina-c'])

    def test_device_ids_are_constraints_not_list_indexes(self):
        selected = select_speakers((SpeakerConfig('卧室', 'L05B', 'mina-b', 'miot-b'),), self.devices)
        self.assertEqual(selected[0].speaker.mina_id, 'mina-b')
        with self.assertRaises(ConfigurationError):
            select_speakers((SpeakerConfig('卧室', 'L05B', 'mina-a', 'miot-b'),), self.devices)

    def test_unselected_speaker_of_same_hardware_is_still_ambiguous(self):
        duplicate = self.devices + [Speaker('其他', 'L05B', 'mina-other', 'miot-other')]
        with self.assertRaises(ConfigurationError):
            select_speakers((SpeakerConfig('卧室', 'L05B', 'mina-b', 'miot-b'),), duplicate)

    def test_duplicate_miot_did_cannot_be_used_to_target_a_room(self):
        duplicate = self.devices + [Speaker('其他', 'L06A', 'mina-other', 'miot-b')]
        with self.assertRaises(ConfigurationError):
            select_speakers((SpeakerConfig('卧室', 'L05B'),), duplicate)

    def test_mixed_ids_and_alias_cannot_bind_same_device_twice(self):
        with self.assertRaises(ConfigurationError):
            select_speakers((SpeakerConfig('一', 'S12A'), SpeakerConfig('二', 'MDZ-25-DA')), self.devices)


class ConfigTests(unittest.TestCase):
    def test_reject_duplicate_names_and_inline_secrets(self):
        text = '''[gateway]\nmodel = "example"\n[[speakers]]\nname="same"\nhardware="S12"\n[[speakers]]\nname="same"\nhardware="LX04"\n'''
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'bridge.toml'
            path.write_text(text)
            with self.assertRaises(ConfigurationError):
                load_config(path)
            path.write_text('[gateway]\nmodel="x"\napi_key="x"\n')
            with self.assertRaises(ConfigurationError):
                load_config(path, require_speakers=False)

    def test_defaults_are_single_turn_and_secret_repr_is_hidden(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'bridge.toml'
            path.write_text('[gateway]\nmodel="example"\n')
            loaded = load_config(path, require_speakers=False)
            self.assertEqual(loaded.history_turns, 0)
            self.assertNotIn('not-to-be-printed', repr(config([])))


class RuntimeTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.clock = Clock()
        self.speaker = Speaker('卧室', 'L05B', 'mina-b', 'miot-b')
        self.speaker_config = SpeakerConfig('卧室', 'L05B')
        self.selected = SelectedSpeaker(self.speaker, self.speaker_config)
        self.xiaomi = type('Xiaomi', (), {})()
        self.xiaomi.conversation = AsyncMock(return_value=[])
        self.xiaomi.speak = AsyncMock(return_value=None)
        self.xiaomi.player_stop = AsyncMock()
        self.gateway = type('Gateway', (), {})()
        self.gateway.answer = AsyncMock(return_value='人工智能回答')
        self.gateway.commit_turn = Mock()
        self.runtime = BridgeRuntime(config([self.speaker_config]), [self.selected], self.xiaomi, self.gateway, clock=self.clock)
        self.runtime._healthy[self.speaker.mina_id] = True
        self.clock.value = 1001.0

    def event(self, text, timestamp=1001000, request_id='id-1', speaker='mina-b'):
        return VoiceEvent(speaker, text, timestamp, request_id)

    async def process_next(self, selected=None):
        selected = selected or self.selected
        queue = self.runtime._queues[selected.speaker.mina_id]
        event, question = await queue.get()
        try:
            await self.runtime.process_queued(selected, event, question)
        finally:
            queue.task_done()

    async def stop_task(self, task):
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    async def test_no_action_for_original_smarthome_command_or_startup_history(self):
        self.assertFalse(self.runtime.accept(self.selected, self.event('打开客厅灯')))
        self.assertFalse(self.runtime.accept(self.selected, self.event('问问人工智能你好', timestamp=1000000)))
        self.gateway.answer.assert_not_called()
        self.xiaomi.speak.assert_not_called()

    async def test_trigger_normalization_and_dedup_preserve_target(self):
        utterance = self.event('小爱同学，问问人工智能：地球是什么形状')
        self.assertTrue(self.runtime.accept(self.selected, utterance))
        self.assertFalse(self.runtime.accept(self.selected, utterance))
        event, question = self.runtime._queues['mina-b'].get_nowait()
        self.runtime._queues['mina-b'].task_done()
        self.assertEqual(question, '地球是什么形状')
        await self.runtime.process_queued(self.selected, event, question)
        self.gateway.answer.assert_awaited_once_with('mina-b', question)
        self.xiaomi.speak.assert_awaited_once_with(self.speaker, '人工智能回答', 'auto')
        self.xiaomi.conversation.assert_awaited_once_with(self.speaker)

    async def test_expired_future_and_wrong_device_events_are_ignored(self):
        self.clock.value = 1050.0
        self.assertFalse(self.runtime.accept(self.selected, self.event('问问人工智能旧问题')))
        self.assertFalse(self.runtime.accept(self.selected, self.event('问问人工智能未来', timestamp=1070000)))
        self.assertFalse(self.runtime.accept(self.selected, self.event('问问人工智能其他设备', timestamp=1050000, speaker='other')))

    async def test_same_millisecond_records_fail_closed_in_either_batch_order(self):
        ai = self.event('问问人工智能你好')
        native = self.event('打开客厅灯', request_id='id-2')
        another_ai = self.event('问问人工智能另一条', request_id='id-3')
        for records in ([ai, native], [native, ai], [ai, another_ai]):
            with self.subTest(records=records):
                self.clock.value = 1000.0
                self.runtime = BridgeRuntime(config([self.speaker_config]), [self.selected], self.xiaomi,
                                             self.gateway, clock=self.clock)
                self.clock.value = 1001.0
                self.xiaomi.conversation.return_value = records
                await self.runtime.poll_once(self.selected)
                self.assertTrue(self.runtime._queues['mina-b'].empty())
                self.assertFalse(self.runtime.accept(self.selected, ai))
        self.gateway.answer.assert_not_called()
        self.xiaomi.speak.assert_not_called()

    async def test_duplicate_id_different_text_and_late_event_do_not_displace_ai(self):
        original = self.event('问问人工智能你好', timestamp=1001500)
        self.clock.value = 1002.0
        self.assertTrue(self.runtime.accept(self.selected, original))
        for duplicate_ms in (1001500, 1001600):
            self.assertFalse(self.runtime.accept(self.selected, self.event('停止播放', timestamp=duplicate_ms)))
        self.assertFalse(self.runtime.accept(self.selected, self.event('不用回答了', request_id='late')))
        self.assertFalse(self.runtime.accept(self.selected, self.event('问问人工智能迟到', request_id='late')))

        await self.process_next()
        self.gateway.answer.assert_awaited_once_with('mina-b', '你好')
        self.xiaomi.speak.assert_awaited_once_with(self.speaker, '人工智能回答', 'auto')
        self.xiaomi.player_stop.assert_not_called()

    async def test_duplicate_id_cannot_replay_after_many_distinct_records(self):
        native = self.event('关灯')
        self.assertFalse(self.runtime.accept(self.selected, native))
        self.clock.value += 1
        for index in range(1, 257):
            self.assertFalse(self.runtime.accept(self.selected, self.event('打开灯', 1001000 + index, str(index))))
        self.assertFalse(self.runtime.accept(self.selected, self.event('问问人工智能重放', 1002000)))
        self.assertTrue(self.runtime._queues['mina-b'].empty())
        self.gateway.answer.assert_not_called()

    async def test_native_tie_in_later_poll_cancels_running_answer(self):
        entered = asyncio.Event()
        cancelled = asyncio.Event()

        async def slow_answer(*_):
            entered.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                cancelled.set()
                raise

        self.gateway.answer.side_effect = slow_answer
        original = self.event('问问人工智能你好')
        self.xiaomi.conversation.return_value = [original]
        await self.runtime.poll_once(self.selected)
        task = asyncio.create_task(self.process_next())
        self.addAsyncCleanup(self.stop_task, task)
        await asyncio.wait_for(entered.wait(), 1)
        native = self.event('打开客厅灯', request_id='id-2')
        self.xiaomi.conversation.return_value = [original, native]
        await self.runtime.poll_once(self.selected)
        await asyncio.wait_for(cancelled.wait(), 1)
        await asyncio.wait_for(task, 1)
        self.xiaomi.speak.assert_not_called()
        self.xiaomi.player_stop.assert_not_called()

    async def test_refresh_before_speaking_catches_new_command(self):
        original = self.event('问问人工智能你好')
        self.runtime.accept(self.selected, original)
        event, question = self.runtime._queues['mina-b'].get_nowait()
        self.runtime._queues['mina-b'].task_done()
        self.clock.value = 1002.0
        self.xiaomi.conversation.return_value = [self.event('开始播放音乐', timestamp=1002000, request_id='id-2')]
        await self.runtime.process_queued(self.selected, event, question)
        self.xiaomi.speak.assert_not_awaited()

    async def test_refresh_failure_suppresses_and_no_unsafe_retry(self):
        original = self.event('问问人工智能你好')
        self.runtime.accept(self.selected, original)
        event, question = self.runtime._queues['mina-b'].get_nowait()
        self.runtime._queues['mina-b'].task_done()
        self.xiaomi.conversation.side_effect = XiaomiError('network')
        await self.runtime.process_queued(self.selected, event, question)
        self.xiaomi.speak.assert_not_awaited()
        self.assertFalse(self.runtime._healthy['mina-b'])

    async def test_queued_answer_waiting_for_gateway_is_cancelled_by_native_event(self):
        other = SelectedSpeaker(Speaker('客厅', 'S12', 'mina-a', 'miot-a'), SpeakerConfig('客厅', 'S12'))
        self.clock.value = 1000.0
        self.runtime = BridgeRuntime(config([self.speaker_config, other.config]), [self.selected, other],
                                     self.xiaomi, self.gateway, clock=self.clock)
        self.clock.value = 1001.0
        gateway_started = asyncio.Event()
        release_gateway = asyncio.Event()

        async def answer(device_id, question):
            if device_id == other.speaker.mina_id:
                gateway_started.set()
                await release_gateway.wait()
            return question

        self.gateway.answer.side_effect = answer
        self.xiaomi.conversation.return_value = [self.event('问问人工智能客厅', speaker='mina-a')]
        await self.runtime.poll_once(other)
        other_task = asyncio.create_task(self.process_next(other))
        self.addAsyncCleanup(self.stop_task, other_task)
        await asyncio.wait_for(gateway_started.wait(), 1)
        self.xiaomi.conversation.return_value = [self.event('问问人工智能卧室')]
        await self.runtime.poll_once(self.selected)

        waiting_for_gateway = asyncio.Event()
        original_acquire = self.runtime._gateway_lock.acquire

        async def acquire():
            waiting_for_gateway.set()
            return await original_acquire()

        self.runtime._gateway_lock.acquire = acquire
        waiting_task = asyncio.create_task(self.process_next())
        self.addAsyncCleanup(self.stop_task, waiting_task)
        await asyncio.wait_for(waiting_for_gateway.wait(), 1)
        self.clock.value = 1002.0
        self.xiaomi.conversation.return_value = [self.event('关闭卧室灯', 1002000, 'native')]
        await self.runtime.poll_once(self.selected)
        await asyncio.wait_for(waiting_task, 1)
        self.assertFalse(other_task.done())
        self.xiaomi.conversation.return_value = []
        release_gateway.set()
        await asyncio.wait_for(other_task, 1)
        self.gateway.answer.assert_awaited_once_with('mina-a', '客厅')
        self.xiaomi.speak.assert_awaited_once_with(other.speaker, '客厅', 'auto')
        self.xiaomi.player_stop.assert_not_called()

    async def test_a_room_waiting_for_tts_does_not_hold_the_gateway(self):
        other = SelectedSpeaker(Speaker('客厅', 'S12', 'mina-a', 'miot-a'), SpeakerConfig('客厅', 'S12'))
        self.clock.value = 1000.0
        self.runtime = BridgeRuntime(config([other.config, self.speaker_config]), [other, self.selected],
                                     self.xiaomi, self.gateway, clock=self.clock)
        self.clock.value = 1001.0
        other_tts_started = asyncio.Event()

        async def speak(speaker, *_):
            if speaker == other.speaker:
                other_tts_started.set()
                await asyncio.Future()

        self.xiaomi.speak.side_effect = speak
        self.xiaomi.conversation.return_value = [self.event('问问人工智能客厅', speaker='mina-a')]
        await self.runtime.poll_once(other)
        blocked_tts = asyncio.create_task(self.process_next(other))
        self.addAsyncCleanup(self.stop_task, blocked_tts)
        await asyncio.wait_for(other_tts_started.wait(), 1)
        self.xiaomi.conversation.return_value = [self.event('问问人工智能卧室')]
        await self.runtime.poll_once(self.selected)
        await asyncio.wait_for(self.process_next(), 1)
        self.xiaomi.speak.assert_awaited_with(self.speaker, '人工智能回答', 'auto')
        self.assertFalse(blocked_tts.done())

    async def test_cancellation_during_tts_ack_discards_the_turn(self):
        self.runtime.config = replace(self.runtime.config, history_turns=2)
        original = self.event('问问人工智能你好')
        self.assertTrue(self.runtime.accept(self.selected, original))
        tts_started = asyncio.Event()
        tts_cancelled = asyncio.Event()

        async def speak(*_):
            tts_started.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                tts_cancelled.set()
                # A client may return a successful ack while cancellation races.
                return

        self.xiaomi.speak.side_effect = speak
        task = asyncio.create_task(self.process_next())
        self.addAsyncCleanup(self.stop_task, task)
        await asyncio.wait_for(tts_started.wait(), 1)
        self.clock.value = 1002.0
        self.xiaomi.conversation.return_value = [self.event('小爱同学，不用回答了。', 1002000, 'cancel')]
        await asyncio.wait_for(self.runtime.poll_once(self.selected), 1)
        await asyncio.wait_for(tts_cancelled.wait(), 1)
        await asyncio.wait_for(task, 1)
        self.gateway.commit_turn.assert_not_called()
        self.xiaomi.player_stop.assert_not_called()

    async def test_external_shutdown_propagates_cancellation(self):
        entered = asyncio.Event()
        cancelled = asyncio.Event()

        async def answer(*_):
            entered.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                cancelled.set()
                return '返回发生在取消期间'

        self.gateway.answer.side_effect = answer
        self.assertTrue(self.runtime.accept(self.selected, self.event('问问人工智能你好')))
        task = asyncio.create_task(self.process_next())
        self.addAsyncCleanup(self.stop_task, task)
        await asyncio.wait_for(entered.wait(), 1)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(cancelled.is_set())
        self.xiaomi.speak.assert_not_called()

    async def test_expiration_closes_unfinished_model_await(self):
        self.runtime.config = replace(self.runtime.config, event_max_age=0.05)
        cancelled = asyncio.Event()

        async def answer(*_):
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                cancelled.set()
                raise

        self.gateway.answer.side_effect = answer
        self.assertTrue(self.runtime.accept(self.selected, self.event('问问人工智能你好')))
        await asyncio.wait_for(self.process_next(), 1)
        self.assertTrue(cancelled.is_set())
        self.xiaomi.speak.assert_not_called()

    async def test_cancellation_phrases_are_scoped_to_pending_bridge_work(self):
        for index, phrase in enumerate(('取消回答', '小爱同学，不用回答了。', '问问人工智能：取消回答'), 1):
            with self.subTest(phrase=phrase):
                self.clock.value += 1
                timestamp = int(self.clock() * 1000)
                self.assertFalse(self.runtime.accept(self.selected, self.event(phrase, timestamp, f'idle-{index}')))
                self.assertTrue(self.runtime.accept(self.selected, self.event('问问人工智能你好', timestamp + 1, f'ai-{index}')))
                self.assertTrue(self.runtime.accept(self.selected, self.event(phrase, timestamp + 2, f'cancel-{index}')))
                self.assertTrue(self.runtime._queues['mina-b'].empty())
        self.gateway.answer.assert_not_called()
        self.xiaomi.speak.assert_not_called()
        self.xiaomi.player_stop.assert_not_called()

    async def test_cancel_words_are_exact_even_with_an_overlapping_trigger(self):
        self.runtime.config = replace(self.runtime.config, trigger='取消')
        self.assertTrue(self.runtime.accept(self.selected, self.event('取消「取消回答」是什么意思')))
        self.assertTrue(self.runtime.accept(self.selected, self.event('取消回答', 1001001, 'cancel')))
        self.assertTrue(self.runtime._queues['mina-b'].empty())
        self.assertTrue(self.runtime.accept(self.selected, self.event('取消，不用回答了是什么意思', 1001002, 'question')))
        await self.process_next()
        self.gateway.answer.assert_awaited_once_with('mina-b', '不用回答了是什么意思')

    async def test_generic_native_stop_does_not_become_a_bridge_command(self):
        for index, command in enumerate(('停止', '关闭', '停止播放', '打开灯', '取消'), 1):
            with self.subTest(command=command):
                timestamp = 1001000 + 2 * index
                self.assertTrue(self.runtime.accept(self.selected, self.event('问问人工智能你好', timestamp, f'ai-{index}')))
                self.assertFalse(self.runtime.accept(self.selected, self.event(command, timestamp + 1, f'cmd-{index}')))
                self.assertTrue(self.runtime._queues['mina-b'].empty())
        self.gateway.answer.assert_not_called()
        self.xiaomi.speak.assert_not_called()
        self.xiaomi.player_stop.assert_not_called()

    async def test_failed_poll_uses_backoff_and_suspends_answers(self):
        self.xiaomi.conversation.side_effect = XiaomiError('network')
        await self.runtime.poll_once(self.selected)
        self.assertFalse(self.runtime._healthy['mina-b'])
        await self.runtime.poll_once(self.selected)
        self.assertEqual(self.xiaomi.conversation.await_count, 1)
        self.clock.value += 6
        await self.runtime.poll_once(self.selected)
        self.assertEqual(self.xiaomi.conversation.await_count, 2)

    async def test_dry_run_never_requests_ai_or_speaks(self):
        runtime = BridgeRuntime(config([self.speaker_config]), [self.selected], self.xiaomi, self.gateway, dry_run=True, clock=self.clock)
        self.clock.value += 1
        self.assertTrue(runtime.accept(self.selected, self.event('问问人工智能你好', timestamp=1002000)))
        self.assertTrue(runtime._queues['mina-b'].empty())
        self.gateway.answer.assert_not_awaited()
        self.xiaomi.speak.assert_not_awaited()

    async def test_unresponsive_speaker_does_not_block_another_room(self):
        other = SelectedSpeaker(Speaker('初代', 'S12', 'mina-a', 'miot-a'), SpeakerConfig('初代', 'S12'))
        slow_started = asyncio.Event()
        spoken = asyncio.Event()

        async def receive(speaker):
            if speaker == other.speaker:
                slow_started.set()
                await asyncio.Future()
            return [self.event('问问人工智能你好')]

        async def speak(*_):
            spoken.set()

        self.xiaomi.conversation.side_effect = receive
        self.xiaomi.speak.side_effect = speak
        settings = replace(config([other.config, self.speaker_config]), poll_interval=0.1)
        self.clock.value = 1000.0
        runtime = BridgeRuntime(settings, [other, self.selected], self.xiaomi, self.gateway, clock=self.clock)
        self.clock.value = 1001.0
        task = asyncio.create_task(runtime.run())
        try:
            await asyncio.wait_for(slow_started.wait(), timeout=2)
            await asyncio.wait_for(spoken.wait(), timeout=2)
            self.xiaomi.speak.assert_awaited_once_with(self.speaker, '人工智能回答', 'auto')
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def test_timeout_is_not_logged_with_the_user_content(self):
        event = self.event('问问人工智能私人内容')
        self.runtime.accept(self.selected, event)
        event, question = self.runtime._queues['mina-b'].get_nowait()
        self.runtime._queues['mina-b'].task_done()
        self.gateway.answer.side_effect = RuntimeError('gateway returned 私人内容')
        with self.assertLogs(level=logging.ERROR) as logs:
            await self.runtime.process_queued(self.selected, event, question)
        self.assertNotIn('私人内容', '\n'.join(logs.output))
