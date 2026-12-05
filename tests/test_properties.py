"""Invariants across household event sequences and TTS outcomes."""

import asyncio
import itertools
import logging
import unittest
from dataclasses import replace

from xiaoai_lan_bridge.config import SpeakerConfig
from xiaoai_lan_bridge.errors import XiaomiError
from xiaoai_lan_bridge.gateway import ChatGateway
from xiaoai_lan_bridge.models import Speaker, VoiceEvent
from xiaoai_lan_bridge.runtime import BridgeRuntime, SelectedSpeaker

from tests.test_runtime import Clock, config

try:
    from hypothesis import given, settings, strategies as st
except ModuleNotFoundError as exc:
    if exc.name != 'hypothesis':
        raise
    given = None


_ORDER_CASES = ('tie', 'late', 'same_id', 'native')
_DELIVERIES = ('accepted', 'failed', 'timeout', 'silent')


class Household:
    def __init__(self):
        self.clock = Clock()
        self.rooms = [
            SelectedSpeaker(Speaker('甲', 'L05B', '0', 'miot-0'), SpeakerConfig('甲', 'L05B')),
            SelectedSpeaker(Speaker('乙', 'LX04', '1', 'miot-1'), SpeakerConfig('乙', 'LX04')),
        ]
        self.records = {}
        self.accepted = [[], []]
        self.requests = []
        self.gateway = ChatGateway('http://127.0.0.1/v1', 'fixture', history_turns=2)
        self.gateway._request = self.complete
        config_with_history = replace(config([item.config for item in self.rooms]), history_turns=2)
        self.runtime = BridgeRuntime(config_with_history, self.rooms, self, self.gateway, clock=self.clock)

    async def conversation(self, speaker):
        return self.records[speaker.mina_id]

    async def complete(self, messages):
        question = messages[-1]['content']
        room, _, outcome = question.split('/')
        self.requests.append((messages, tuple(self.accepted[int(room)])))
        return '' if outcome == 'silent' else question

    async def speak(self, speaker, question, _):
        outcome = question.rsplit('/', 1)[-1]
        if outcome == 'failed':
            raise XiaomiError('fixture')
        if outcome == 'timeout':
            raise TimeoutError()
        self.accepted[int(speaker.mina_id)].append(question)

    def advance(self):
        self.clock.value += 1
        return int(self.clock.value * 1000)

    async def read(self, room, *records):
        selected = self.rooms[room]
        self.records[selected.speaker.mina_id] = records
        await self.runtime.poll_once(selected)

    async def drain(self):
        for selected in self.rooms:
            queue = self.runtime._queues[selected.speaker.mina_id]
            while not queue.empty():
                event, question = queue.get_nowait()
                try:
                    await self.runtime.process_queued(selected, event, question)
                finally:
                    queue.task_done()


def question_event(room, question, timestamp, request_id):
    return VoiceEvent(str(room), '问问人工智能' + question, timestamp, request_id)


class SequenceProperties(unittest.TestCase):
    async def check_unrelated_records(self, actions):
        home = Household()
        expected = [[], []]
        for index, (room, case, reverse) in enumerate(actions):
            stamp = home.advance()
            question = f'{room}/{index}/accepted'
            request_id = f'candidate-{index}'
            candidate = question_event(room, question, stamp, request_id)
            other = 1 - room
            neighbor_question = f'{other}/{index}/accepted'
            neighbor = question_event(other, neighbor_question, stamp, request_id)
            await home.read(other, neighbor)
            expected[other].append(neighbor_question)

            if case == 'same_id':
                # A revised copy can have new text and a later timestamp.
                await home.read(room, candidate)
                await home.read(room, VoiceEvent(str(room), '停止播放', stamp + 1, request_id))
                expected[room].append(question)
            elif case == 'late':
                await home.read(room, candidate)
                await home.read(room, VoiceEvent(str(room), '取消回答', stamp - 1, f'native-{index}'))
                expected[room].append(question)
            else:
                # The order within one cloud response must not make a tie safe.
                native_at = stamp if case == 'tie' else stamp + 1
                native_id = f'native-{index}' if index % 2 else ''
                native = VoiceEvent(str(room), '打开灯', native_at, native_id)
                records = (native, candidate) if reverse else (candidate, native)
                await home.read(room, *records)

            await home.drain()
            # Polling the same records again cannot create a second turn.
            await home.read(room, candidate)
            await home.read(other, neighbor)
            await home.drain()
            self.assertEqual(home.accepted, expected)
            self.assertCountEqual(
                [messages[-1]['content'] for messages, _ in home.requests],
                expected[0] + expected[1],
            )

    async def check_acknowledged_history(self, actions):
        home = Household()
        expected = [[], []]
        actions = [*actions, (0, 'accepted'), (1, 'accepted')]
        for index, (room, outcome) in enumerate(actions):
            question = f'{room}/{index}/{outcome}'
            event = question_event(room, question, home.advance(), str(index))
            await home.read(room, event)
            await home.drain()
            if outcome == 'accepted':
                expected[room].append(question)

        self.assertEqual(home.accepted, expected)
        self.assertEqual(len(home.requests), len(actions))
        for messages, receipts in home.requests:
            # The fake speaker records receipts independently of the gateway.
            expected_history = [
                {'role': role, 'content': spoken}
                for spoken in receipts[-2:]
                for role in ('user', 'assistant')
            ]
            self.assertEqual(messages[:-1], expected_history)

    def test_small_sequences_of_replays_late_records_and_ties(self):
        for first, second in itertools.product(_ORDER_CASES, repeat=2):
            for reverse in (False, True):
                with self.subTest(first=first, second=second, reverse=reverse):
                    asyncio.run(self.check_unrelated_records([(0, first, reverse), (1, second, not reverse)]))

    def test_small_sequences_of_tts_receipts(self):
        with self.assertNoLogs('xiaoai_lan_bridge.runtime', level=logging.ERROR):
            for first, second in itertools.product(_DELIVERIES, repeat=2):
                with self.subTest(first=first, second=second):
                    asyncio.run(self.check_acknowledged_history([(0, 'accepted'), (1, first), (0, second)]))

    if given is None:
        @unittest.skip('Hypothesis is unavailable. The exhaustive small-sequence tests still run.')
        def test_generated_sequences(self):
            pass
    else:
        @settings(max_examples=100, derandomize=True, database=None, deadline=None)
        @given(st.lists(st.tuples(st.integers(0, 1), st.sampled_from(_ORDER_CASES), st.booleans()), min_size=1, max_size=14))
        def test_generated_ordering_sequences(self, actions):
            asyncio.run(self.check_unrelated_records(actions))

        @settings(max_examples=100, derandomize=True, database=None, deadline=None)
        @given(st.lists(st.tuples(st.integers(0, 1), st.sampled_from(_DELIVERIES)), min_size=1, max_size=14))
        def test_generated_history_sequences(self, actions):
            with self.assertNoLogs('xiaoai_lan_bridge.runtime', level=logging.ERROR):
                asyncio.run(self.check_acknowledged_history(actions))
