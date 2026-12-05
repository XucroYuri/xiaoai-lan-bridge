"""Measure local cross-room queuing with fake Xiaomi and model clients."""

import argparse
import asyncio
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter
from contextlib import suppress
from pathlib import Path
from zipfile import ZipFile

SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[1]
SOURCE = "src/xiaoai_lan_bridge"
A_DELAY = 1.0
QUESTIONS = {"A": "模拟问题甲", "B": "模拟问题乙"}


class Fakes:
    def __init__(self):
        self.events = {}
        self.calls = {room: [] for room in QUESTIONS}
        self.answered = set()
        self.finished = {}
        self.ready = asyncio.Event()
        self.a_speaking = asyncio.Event()
        self.both_finished = asyncio.Event()

    async def conversation(self, speaker):
        room = speaker.mina_id
        if room in self.events:
            self.calls[room].append(("pre_tts" if room in self.answered else "delivery",))
            return [self.events[room]]
        self.calls[room].append(("startup",))
        if all(self.calls.values()):
            self.ready.set()
        return []

    async def answer(self, room, question):
        self.calls[room].append(("model", question))
        self.answered.add(room)
        return f"模拟回答：{question}"

    async def speak(self, speaker, text, mode):
        room = speaker.mina_id
        self.calls[room].append(("tts", speaker, text, mode))
        if room == "A":
            self.a_speaking.set()
            await asyncio.sleep(A_DELAY)
        self.finished[room] = time.perf_counter_ns()
        if self.finished.keys() == QUESTIONS.keys():
            self.both_finished.set()


async def run_pair(mock):
    from xiaoai_lan_bridge.config import BridgeConfig, SpeakerConfig
    from xiaoai_lan_bridge.models import Speaker, VoiceEvent
    from xiaoai_lan_bridge.runtime import BridgeRuntime, select_speakers

    devices = [Speaker("A", "L05B", "A", "fixture-did-A"), Speaker("B", "LX04", "B", "fixture-did-B")]
    settings = BridgeConfig(
        token_path=Path("/unused-fixture-token"),
        speakers=tuple(SpeakerConfig(device.name, device.hardware) for device in devices),
        trigger="问问人工智能", poll_interval=60, event_max_age=30, max_question_chars=100,
        gateway_base_url="http://127.0.0.1:1/v1", gateway_model="mock",
        gateway_api_key="", gateway_timeout=5, system_prompt="mock", max_reply_chars=100,
        history_turns=0,
    )
    a, b = select_speakers(settings.speakers, devices)
    events = {
        room: VoiceEvent(room, f"{settings.trigger}：{question}", 1_000_001 + index, f"fixture-{room}")
        for index, (room, question) in enumerate(QUESTIONS.items())
    }
    clock = 1000.0
    bridge = BridgeRuntime(settings, [a, b], mock, mock, clock=lambda: clock)
    clock = 1001.0
    runner = asyncio.create_task(bridge.run())
    try:
        async with asyncio.timeout(5):
            # Let the runner finish its two staggered startup reads. Explicit polls
            # then deliver the events at the chosen instants through the same workers.
            await mock.ready.wait()
            mock.events["A"] = events["A"]
            await bridge.poll_once(a)
            await mock.a_speaking.wait()
            posted = time.perf_counter_ns()
            mock.events["B"] = events["B"]
            await bridge.poll_once(b)
            await mock.both_finished.wait()
    finally:
        runner.cancel()
        with suppress(asyncio.CancelledError):
            await runner

    for device in devices:
        room = device.mina_id
        question = QUESTIONS[room]
        expected = [("startup",), ("delivery",), ("model", question), ("pre_tts",),
                    ("tts", device, f"模拟回答：{question}", "auto")]
        if mock.calls[room] != expected:
            raise ValueError(f"room {room}: expected {expected!r}, got {mock.calls[room]!r}")
    if posted >= mock.finished["A"]:
        raise ValueError("B arrived after A completed TTS")
    return (mock.finished["B"] - posted) / 1_000_000, mock.finished["B"] < mock.finished["A"]


async def measure(pairs):
    samples, failures, b_before_a = [], [], 0
    counts = Counter()
    for number in range(1, pairs + 1):
        mock = Fakes()
        try:
            elapsed_ms, finished_first = await run_pair(mock)
        except Exception as error:
            failures.append(f"pair {number}: {type(error).__name__} {error}".rstrip())
        else:
            samples.append(elapsed_ms)
            b_before_a += finished_first
        for room, calls in mock.calls.items():
            counts.update(call[0] for call in calls)
            counts[room] += calls.count(("pre_tts",))
    return samples, failures, b_before_a, counts


def git(*args):
    env = {
        "PATH": os.environ.get("PATH", os.defpath), "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull, "GIT_ALLOW_PROTOCOL": "", "GIT_NO_LAZY_FETCH": "1",
    }
    return subprocess.check_output(["git", *args], cwd=ROOT, env=env, text=True).strip()


def report(label, source, pairs):
    result = subprocess.check_output([
        sys.executable, "-I", "-S", "-B", str(SCRIPT), "--measure", str(source), "--pairs", str(pairs),
    ], env={})
    samples, failures, b_before_a, observed = json.loads(result)
    counts = Counter(observed)
    ok = len(samples)
    print(f"{label} pairs={ok}/{pairs} failed_pairs={len(failures)} model_calls={counts['model']} "
          f"directed_tts={counts['tts']} startup_reads={counts['startup']} delivery_reads={counts['delivery']} "
          f"pre_tts_checks={counts['pre_tts']} (A={counts['A']}, B={counts['B']}) b_before_a={b_before_a}/{ok}")
    print(f"{label} samples_ms=[{', '.join(f'{sample:.6f}' for sample in samples)}]")
    for error in failures:
        print(f"{label} {error}")
    if not samples:
        return ()
    ordered = sorted(samples)
    p50, p95, maximum = statistics.median(samples), ordered[math.ceil(0.95 * ok) - 1], ordered[-1]
    print(f"{label} p50_ms={p50:.6f} p95_ms={p95:.6f} max_ms={maximum:.6f}")
    return (p50, p95, maximum) if not failures else ()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", default="6405032", help="local Git revision (default: 6405032)")
    parser.add_argument("--pairs", type=int, default=12, help="A/B pairs per version (default: 12)")
    parser.add_argument("--measure", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("--pairs must be positive")
    if args.measure:
        sys.path.insert(0, args.measure)
        print(json.dumps(asyncio.run(measure(args.pairs))))
        return 0

    sha = git("rev-parse", "--verify", "--end-of-options", f"{args.baseline}^{{commit}}")
    head = git("rev-parse", "HEAD")
    with tempfile.TemporaryDirectory(prefix="benchmark-rooms-", dir="/tmp") as scratch:
        base_zip, work_zip = (Path(scratch) / name for name in ("baseline.zip", "worktree.zip"))
        git("archive", "--format=zip", f"--output={base_zip}", sha, "--", SOURCE)
        # Both processes import snapshots directly, independent of local bytecode caches.
        with ZipFile(work_zip, "w") as archive:
            for path in (ROOT / SOURCE).rglob("*.py"):
                archive.write(path, path.relative_to(ROOT))
            runtime_hash = hashlib.sha256(archive.read(f"{SOURCE}/runtime.py")).hexdigest()
        print(f"baseline_sha={sha} current_head={head} current_source=worktree python={platform.python_version()}")
        print(f"current_runtime_sha256={runtime_hash}")
        print(f"pairs_per_version={args.pairs} a_tts_delay_s={A_DELAY:.1f} b_tts_delay_s=0.0 "
              "p50=median p95=nearest_rank", flush=True)
        baseline = report("baseline", base_zip / "src", args.pairs)
        current = report("current", work_zip / "src", args.pairs)
    if not baseline or not current:
        return 1
    p50, p95, maximum = (old / new for old, new in zip(baseline, current))
    print(f"baseline/current p50={p50:.2f}x p95={p95:.2f}x max={maximum:.2f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
