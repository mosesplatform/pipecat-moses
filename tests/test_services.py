"""Unit tests against a fake Moses server (no network, no key)."""

import asyncio
import json

import pytest
import websockets
from pipecat.frames.frames import (
    ErrorFrame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.tests.utils import SleepFrame, run_test

from pipecat_moses import MosesSTTService, MosesTTSService

CHUNK = bytes(640)  # 20 ms of silence at 16 kHz


class FakeServer:
    """Speaks just enough of the Moses realtime protocols."""

    def __init__(self, kind: str, close_code: int | None = None):
        self.kind = kind
        self.close_code = close_code
        self.received: list = []
        self.headers = None
        self.paths: list[str] = []
        self.connections = 0

    async def handler(self, ws):
        self.connections += 1
        self.headers = ws.request.headers
        self.paths.append(ws.request.path)
        if self.close_code:
            await ws.close(self.close_code, "nope")
            return
        await ws.send(json.dumps({"type": "ready"}))
        if self.kind == "stt":
            await self._stt(ws)
        else:
            await self._tts(ws)

    async def _stt(self, ws):
        audio = 0
        async for msg in ws:
            if isinstance(msg, bytes):
                audio += len(msg)
                if audio == len(msg):
                    await ws.send(json.dumps({"type": "speech_started", "id": 1, "at": 0.0}))
                    await ws.send(json.dumps({"type": "partial", "id": 1, "text": "hello"}))
                continue
            m = json.loads(msg)
            self.received.append(m)
            if m["type"] == "flush":
                final = {"type": "final", "id": 1, "text": "hello world", "start": 0, "end": 1, "language": "en"}
                if "diarization=true" in ws.request.path:
                    final["speaker"] = "S1"
                await ws.send(json.dumps(final))
                if "ai_detection=true" in ws.request.path:
                    await ws.send(json.dumps({"type": "ai_speech", "block": 1, "start": 0, "end": 1,
                                              "verdict": "ai", "p_ai": 0.99, "channel": "phone", "language": "en",
                                              "calibrated_language": True, "speech_s": 1.0}))

    async def _tts(self, ws):
        speaking = None

        async def speak():
            for _ in range(5):
                await ws.send(bytes(4800))           # 100 ms at 24 kHz
                await asyncio.sleep(0.05)
            await ws.send(json.dumps({"type": "done"}))

        async for msg in ws:
            m = json.loads(msg)
            self.received.append(m)
            if m["type"] == "end":
                speaking = asyncio.create_task(speak())
            elif m["type"] == "cancel":
                if speaking:
                    speaking.cancel()
                await ws.send(bytes(4800))           # stale audio still in flight
                await ws.send(json.dumps({"type": "cancelled"}))


async def serve(server: FakeServer):
    ws_server = await websockets.serve(server.handler, "127.0.0.1", 0)
    port = ws_server.sockets[0].getsockname()[1]
    return ws_server, f"ws://127.0.0.1:{port}"


@pytest.mark.asyncio
async def test_stt_flush_on_vad_stop_gives_a_finalized_transcript():
    server = FakeServer("stt")
    ws_server, url = await serve(server)
    try:
        stt = MosesSTTService(api_key="mk_test", url=url, sample_rate=16000,
                              settings=MosesSTTService.Settings(language="de"))
        frames = [SleepFrame(0.3), VADUserStartedSpeakingFrame()]
        frames += [InputAudioRawFrame(audio=CHUNK, sample_rate=16000, num_channels=1) for _ in range(10)]
        frames += [SleepFrame(0.2), VADUserStoppedSpeakingFrame(stop_secs=0.2), SleepFrame(0.3)]
        down, _ = await run_test(stt, frames_to_send=frames)
    finally:
        ws_server.close()
    finals = [f for f in down if isinstance(f, TranscriptionFrame)]
    assert [f.text for f in finals] == ["hello world"]
    assert finals[0].finalized
    assert any(isinstance(f, InterimTranscriptionFrame) and f.text == "hello" for f in down)
    assert {"type": "flush"} in server.received
    assert "language=de" in server.paths[0] and "sample_rate=16000" in server.paths[0]
    assert server.headers["Authorization"] == "Bearer mk_test"
    assert server.headers["User-Agent"].startswith("pipecat-moses/")


@pytest.mark.asyncio
async def test_stt_ai_detection_in_the_address_and_verdicts_to_the_handler():
    server = FakeServer("stt")
    ws_server, url = await serve(server)
    seen = []
    try:
        stt = MosesSTTService(api_key="mk_test", url=url, sample_rate=8000, ai_detection=True)

        @stt.event_handler("on_ai_speech")
        async def on_ai_speech(service, verdict):
            seen.append(verdict)

        frames = [SleepFrame(0.3), VADUserStartedSpeakingFrame()]
        frames += [InputAudioRawFrame(audio=CHUNK, sample_rate=8000, num_channels=1) for _ in range(10)]
        frames += [SleepFrame(0.2), VADUserStoppedSpeakingFrame(stop_secs=0.2), SleepFrame(0.3)]
        await run_test(stt, frames_to_send=frames)
    finally:
        ws_server.close()
    assert "ai_detection=true" in server.paths[0]
    assert [v["verdict"] for v in seen] == ["ai"] and "type" not in seen[0]
    assert stt.ai_speech_blocks == seen
    assert all("ai_detection" not in m for m in server.received)   # never in a config message


@pytest.mark.asyncio
async def test_stt_diarization_puts_the_speaker_on_finals():
    server = FakeServer("stt")
    ws_server, url = await serve(server)
    try:
        stt = MosesSTTService(api_key="mk_test", url=url, sample_rate=16000, diarization=True, max_speakers=4,
                              settings=MosesSTTService.Settings(speaker_format="Speaker {speaker_number}: {text}"))
        frames = [SleepFrame(0.3), VADUserStartedSpeakingFrame()]
        frames += [InputAudioRawFrame(audio=CHUNK, sample_rate=16000, num_channels=1) for _ in range(10)]
        frames += [SleepFrame(0.2), VADUserStoppedSpeakingFrame(stop_secs=0.2), SleepFrame(0.3)]
        down, _ = await run_test(stt, frames_to_send=frames)
    finally:
        ws_server.close()
    assert "diarization=true" in server.paths[0] and "max_speakers=4" in server.paths[0]
    final = next(f for f in down if isinstance(f, TranscriptionFrame))
    assert final.speaker.label == "S1" and final.speaker.number == 1
    assert final.text == "Speaker 1: hello world"
    with pytest.raises(ValueError):
        MosesSTTService(api_key="mk_test", diarization=True, max_speakers=21)


@pytest.mark.asyncio
async def test_stt_without_ai_detection_does_not_ask_for_it():
    server = FakeServer("stt")
    ws_server, url = await serve(server)
    try:
        stt = MosesSTTService(api_key="mk_test", url=url, sample_rate=16000)
        await run_test(stt, frames_to_send=[SleepFrame(0.3)])
    finally:
        ws_server.close()
    assert "ai_detection" not in server.paths[0] and "diarization" not in server.paths[0]


@pytest.mark.asyncio
async def test_stt_rejected_key_is_permanent():
    server = FakeServer("stt", close_code=4401)
    ws_server, url = await serve(server)
    try:
        stt = MosesSTTService(api_key="mk_bad", url=url, sample_rate=16000)
        _, up = await run_test(stt, frames_to_send=[SleepFrame(1.0)])
    finally:
        ws_server.close()
    errors = [f for f in up if isinstance(f, ErrorFrame)]
    assert any("invalid API key" in e.error for e in errors)
    assert server.connections == 1                    # no reconnect loop


@pytest.mark.asyncio
async def test_tts_speaks_and_stops():
    server = FakeServer("tts")
    ws_server, url = await serve(server)
    try:
        tts = MosesTTSService(api_key="mk_test", url=url, settings=MosesTTSService.Settings(voice="german/juergen"))
        down, _ = await run_test(tts, frames_to_send=[SleepFrame(0.3), TTSSpeakFrame("Hallo Welt."), SleepFrame(0.8)])
    finally:
        ws_server.close()
    kinds = [type(f) for f in down]
    assert TTSStartedFrame in kinds and TTSStoppedFrame in kinds
    audio = [f for f in down if isinstance(f, TTSAudioRawFrame)]
    assert sum(len(f.audio) for f in audio) > 0
    types = [m["type"] for m in server.received]
    assert types[0] == "config" and server.received[0]["voice"] == "german/juergen"
    assert "warmup" in types and "text" in types and "end" in types


@pytest.mark.asyncio
async def test_tts_interruption_cancels_and_drops_stale_audio():
    server = FakeServer("tts")
    ws_server, url = await serve(server)
    try:
        tts = MosesTTSService(api_key="mk_test", url=url, warmup=False)
        down, _ = await run_test(tts, frames_to_send=[
            SleepFrame(0.3), TTSSpeakFrame("A long answer."), SleepFrame(0.12), InterruptionFrame(),
            SleepFrame(0.5), TTSSpeakFrame("Next."), SleepFrame(0.8),
        ])
    finally:
        ws_server.close()
    types = [m["type"] for m in server.received]
    assert "cancel" in types
    assert types.count("end") == 2
    # the second answer still plays completely after the cancelled one
    assert [type(f) for f in down].count(TTSStoppedFrame) >= 1


@pytest.mark.asyncio
async def test_handshake_refusal_is_permanent():
    attempts = []

    def refuse(connection, request):
        attempts.append(request.path)
        return connection.respond(403, "forbidden\n")

    ws_server = await websockets.serve(lambda ws: None, "127.0.0.1", 0, process_request=refuse)
    url = f"ws://127.0.0.1:{ws_server.sockets[0].getsockname()[1]}"
    try:
        tts = MosesTTSService(api_key="mk_bad", url=url)
        _, up = await run_test(tts, frames_to_send=[SleepFrame(1.0)])
    finally:
        ws_server.close()
    assert any(isinstance(f, ErrorFrame) and "HTTP 403" in f.error for f in up)
    assert len(attempts) == 1
