"""Live check against moses-ai.com (needs MOSES_API_KEY with TTS and STT scopes).

TTS speaks a sentence, then that audio (resampled to 16 kHz) is streamed into STT at real-time pace, followed by
a VAD stop: prints the transcript, the time from the VAD stop to the final, and the time to the first TTS audio.

    MOSES_API_KEY=mk_... python tests/live_check.py
"""

import asyncio
import os
import time

from pipecat.frames.frames import (
    InputAudioRawFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.transcriptions.language import Language
from pipecat.workers.runner import WorkerRunner

from pipecat_moses import MosesSTTService, MosesTTSService

TEXT = "The quick brown fox jumps over the lazy dog, and then it takes a short nap in the sun."


class Collect(FrameProcessor):
    def __init__(self):
        super().__init__()
        self.audio = bytearray()
        self.first_audio = None
        self.finals = []

    async def process_frame(self, frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, TTSAudioRawFrame):
            if self.first_audio is None:
                self.first_audio = time.perf_counter()
            self.audio += frame.audio
        elif isinstance(frame, TranscriptionFrame):
            self.finals.append((time.perf_counter(), frame.text, frame.finalized))
        await self.push_frame(frame, direction)


async def tts_pass(key: str) -> tuple[bytes, float]:
    tts = MosesTTSService(api_key=key, url=os.getenv("MOSES_TTS_WS", "wss://moses-ai.com/tts/realtime"))
    sink = Collect()
    task = PipelineWorker(Pipeline([tts, sink]), params=PipelineParams(audio_out_sample_rate=16000))

    async def drive():
        await asyncio.sleep(1.5)                      # connect + warm-up
        t0 = time.perf_counter()
        await task.queue_frame(TTSSpeakFrame(TEXT))
        for _ in range(100):
            await asyncio.sleep(0.1)
            if sink.audio and time.perf_counter() - (sink.first_audio or t0) > 6:
                break
        await task.stop_when_done()
        return t0

    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(task)
    t0, _ = await asyncio.gather(drive(), runner.run())
    return bytes(sink.audio), (sink.first_audio - t0) if sink.first_audio else float("nan")


async def stt_pass(key: str, pcm16k: bytes) -> None:
    stt = MosesSTTService(api_key=key, url=os.getenv("MOSES_STT_WS", "wss://moses-ai.com/stt/realtime"),
                          settings=MosesSTTService.Settings(language=Language.EN))
    sink = Collect()
    task = PipelineWorker(Pipeline([stt, sink]), params=PipelineParams(audio_in_sample_rate=16000))

    async def drive():
        await asyncio.sleep(1.0)
        await task.queue_frame(VADUserStartedSpeakingFrame())
        chunk = 640                                    # 20 ms
        t = time.perf_counter()
        for i in range(0, len(pcm16k), chunk):
            await task.queue_frame(InputAudioRawFrame(audio=pcm16k[i:i + chunk], sample_rate=16000, num_channels=1))
            t += 0.02
            await asyncio.sleep(max(0, t - time.perf_counter()))
        silence = bytes(chunk)
        for _ in range(10):                            # 0.2 s of silence, as Pipecat's VAD waits
            await task.queue_frame(InputAudioRawFrame(audio=silence, sample_rate=16000, num_channels=1))
            await asyncio.sleep(0.02)
        stop = time.perf_counter()
        await task.queue_frame(VADUserStoppedSpeakingFrame(stop_secs=0.2))
        for _ in range(40):                            # keep audio flowing, as a live transport does
            await task.queue_frame(InputAudioRawFrame(audio=silence, sample_rate=16000, num_channels=1))
            await asyncio.sleep(0.02)
        await task.stop_when_done()
        return stop

    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(task)
    stop, _ = await asyncio.gather(drive(), runner.run())
    for t, text, finalized in sink.finals:
        print(f"final ({'finalized' if finalized else 'server endpoint'}) {1000 * (t - stop):+.0f} ms after the "
              f"VAD stop: {text!r}")


async def main():
    key = os.environ["MOSES_API_KEY"]
    audio, first = await tts_pass(key)
    print(f"TTS: {len(audio) / 32000:.2f} s of audio, first audio {1000 * first:.0f} ms after the speak frame")
    await stt_pass(key, audio)


if __name__ == "__main__":
    asyncio.run(main())
