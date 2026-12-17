#
# Copyright (c) 2026, Moses AI
#
# SPDX-License-Identifier: BSD-2-Clause
#

"""Moses realtime speech-to-text service for Pipecat.

Streams the pipeline's audio to ``wss://moses-ai.com/stt/realtime`` and pushes partial transcripts as
:class:`~pipecat.frames.frames.InterimTranscriptionFrame` and finals as
:class:`~pipecat.frames.frames.TranscriptionFrame`. When Pipecat's VAD decides the user stopped speaking, the
service sends ``flush``, so the final comes at once instead of after the server's own pause detection.

With ``ai_detection=True`` (an add-on, billed on top) the server also judges whether the voice is AI-generated:
an ``on_ai_speech`` event for about every 12 s of speech, with ``verdict`` ``"ai"``, ``"real"`` or ``"uncertain"``.

With ``diarization=True`` (an add-on, billed on top) every final :class:`~pipecat.frames.frames.TranscriptionFrame`
carries ``speaker`` (label ``"S1"``, ``"S2"``, ... in the order people first speak); ``speaker_format`` in the
settings can also write it into the text, e.g. ``"Speaker {speaker_number}: {text}"``.
"""

import asyncio
import json
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlencode

from loguru import logger
from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    ErrorFrame,
    Frame,
    InterimTranscriptionFrame,
    StartFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.settings import STTSettings
from pipecat.services.stt_service import WebsocketSTTService
from pipecat.transcriptions.language import Language
from pipecat.utils.time import time_now_iso8601
from pipecat.utils.tracing.service_decorators import traced_stt
from pipecat.utils.types import NOT_GIVEN, NotGiven
from websockets.exceptions import ConnectionClosed, InvalidStatus
from websockets.protocol import State

from pipecat_moses._common import (
    DEFAULT_STT_URL,
    PERMANENT_CLOSE_CODES,
    STT_LANGUAGES,
    auth_headers,
    base_code,
)

#: P99 from the end of speech to the final transcript with the VAD flush, measured with the Pipecat STT
#: benchmark from Germany (1000 samples: median 0.34 s, P95 0.60 s, P99 1.28 s). Pass ``ttfs_p99_latency``
#: to override it for your deployment.
MOSES_TTFS_P99 = 1.28

#: Audio kept while the connection is opening (seconds at 16 kHz, 16-bit): sent once the server is ready.
_MAX_BUFFER_BYTES = 10 * 16000 * 2


@dataclass
class MosesSTTSettings(STTSettings):
    """Runtime-updatable settings for :class:`MosesSTTService`.

    Parameters:
        language: Language of the speech, or ``None`` to detect it. Setting it is recommended: short
            utterances are then decoded again in that language when they come out as English.
        endpoint_ms: Pause that ends an utterance on the server, 100-3000 ms (server default 300). With
            ``flush_on_vad_stop`` Pipecat's VAD usually ends the utterance first.
        interim_results: Whether to receive partial transcripts while the user speaks.
        speaker_format: With ``diarization``: a format for the text of each final, with ``{speaker}`` (the label,
            ``S1``), ``{speaker_number}`` and ``{text}``, e.g. ``"Speaker {speaker_number}: {text}"``. ``None``
            (default) leaves the text as heard; the speaker is in the frame's ``speaker`` either way. Applied
            locally, without reconnecting.
    """

    endpoint_ms: int | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    interim_results: bool | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    speaker_format: str | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)


class MosesSTTService(WebsocketSTTService):
    """Moses realtime speech-to-text (25 European languages, hosted in Germany, nothing stored).

    Example::

        stt = MosesSTTService(
            api_key=os.getenv("MOSES_API_KEY"),
            settings=MosesSTTService.Settings(language=Language.DE),
            ai_detection=True,                      # optional add-on: is the caller's voice AI-generated?
        )

        @stt.event_handler("on_ai_speech")
        async def on_ai_speech(service, verdict):
            if verdict["verdict"] == "ai":
                ...                                 # e.g. step up verification, hand over to a human
    """

    Settings = MosesSTTSettings
    _settings: Settings

    def __init__(
        self,
        *,
        api_key: str,
        url: str = DEFAULT_STT_URL,
        sample_rate: int | None = None,
        flush_on_vad_stop: bool = True,
        settings: Settings | None = None,
        ttfs_p99_latency: float | None = MOSES_TTFS_P99,
        ai_detection: bool = False,
        diarization: bool = False,
        max_speakers: int | None = None,
        **kwargs,
    ):
        """Initialize the Moses STT service.

        Args:
            api_key: A Moses API key with the STT scope (``mk_...``, from moses-ai.com/console).
            url: The realtime endpoint. Defaults to ``wss://moses-ai.com/stt/realtime``.
            sample_rate: Audio sample rate sent to Moses (8000, 16000, 24000, 32000 or 48000). Defaults to
                the pipeline's input sample rate.
            flush_on_vad_stop: Send ``flush`` when Pipecat's VAD reports the end of speech, so the final
                transcript comes without waiting for the server's pause detection.
            settings: Runtime-updatable settings overriding the defaults.
            ttfs_p99_latency: P99 latency from the end of speech to the final transcript, in seconds.
            ai_detection: AI speech detection (an add-on, billed per second on top of STT): the server judges
                whether the caller's voice is AI-generated and the service calls the ``on_ai_speech`` event
                handler with each verdict (about every 12 s of speech). Fixed for the connection.
            diarization: Speaker labels (an add-on, billed per second on top of STT): every final transcription
                frame carries ``speaker``, without extra delay. Fixed for the connection.
            max_speakers: With ``diarization``: at most this many speakers (1-20).
            **kwargs: Additional arguments passed to :class:`WebsocketSTTService`.
        """
        default_settings = self.Settings(
            model="moses-stt",
            language=None,
            endpoint_ms=None,
            interim_results=True,
            speaker_format=None,
        )
        if settings is not None:
            default_settings.apply_update(settings)

        super().__init__(
            sample_rate=sample_rate,
            settings=default_settings,
            ttfs_p99_latency=ttfs_p99_latency,
            **kwargs,
        )

        self._api_key = api_key
        self._url = url
        self._flush_on_vad_stop = flush_on_vad_stop
        if max_speakers is not None and not 1 <= max_speakers <= 20:
            raise ValueError("max_speakers must be 1-20")
        self._ai_detection = ai_detection
        self._diarization = diarization
        self._max_speakers = max_speakers
        #: With ``diarization``: each speaker's speech time (``[{"speaker", "speech_s"}]``), once ``done`` came.
        self.speakers: list[dict[str, Any]] | None = None
        #: With ``ai_detection``: the verdicts so far, one per block of about 12 s of speech.
        self.ai_speech_blocks: list[dict[str, Any]] = []
        #: With ``ai_detection``: the verdict over the whole stream, once the server sent ``done``.
        self.ai_speech: dict[str, Any] | None = None
        self._register_event_handler("on_ai_speech")

        self._receive_task: asyncio.Task | None = None
        self._ready = asyncio.Event()
        self._pending_audio: list[bytes] = []
        self._pending_bytes = 0
        # The server utterance that is open (speech_started seen, no final yet), so a VAD stop knows
        # whether a flush will produce a final.
        self._open_utterance: int | None = None

    def can_generate_metrics(self) -> bool:
        """Check if this service can generate processing metrics.

        Returns:
            True, as Moses STT supports metrics.
        """
        return True

    def language_to_service_language(self, language: Language) -> str | None:
        """Convert a Pipecat language to a Moses STT language code.

        Args:
            language: The language to convert.

        Returns:
            The two-letter code, or ``None`` (automatic detection) when Moses doesn't support it.
        """
        code = base_code(language)
        if code not in STT_LANGUAGES:
            logger.warning(f"{self}: language {language} isn't supported, detecting the language instead")
            return None
        return code

    async def _update_settings(self, delta: Settings) -> dict[str, Any]:
        """Apply a settings delta: the server takes language, endpoint and interim changes without reconnecting.

        Args:
            delta: The settings that change.

        Returns:
            The changed fields with their previous values.
        """
        changed = await super()._update_settings(delta)
        if changed.keys() & {"language", "endpoint_ms", "interim_results"}:
            await self._send_json({"type": "config", **self._config_fields()})
        return changed

    async def start(self, frame: StartFrame):
        """Start the service and connect with the pipeline's sample rate.

        Args:
            frame: The start frame.
        """
        await super().start(frame)
        await self._connect()

    async def stop(self, frame: EndFrame):
        """Stop the service: send ``end`` so the last final comes, then close.

        Args:
            frame: The end frame.
        """
        await super().stop(frame)
        await self._disconnect()

    async def cancel(self, frame: CancelFrame):
        """Cancel the service and close the connection at once.

        Args:
            frame: The cancel frame.
        """
        await super().cancel(frame)
        await self._disconnect()

    async def cleanup(self):
        """Release the connection and the receive task (idempotent)."""
        await super().cleanup()
        await self._disconnect()

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        """Send audio to Moses; transcripts are pushed from the receive task.

        Args:
            audio: 16-bit mono PCM at :attr:`sample_rate`.

        Yields:
            None: Transcripts arrive asynchronously.
        """
        ws = self._websocket
        if ws is not None and ws.state is State.OPEN and self._ready.is_set():
            try:
                await ws.send(audio)
            except Exception as e:
                logger.debug(f"{self}: send failed ({e}); the receive loop reconnects")
        elif self._pending_bytes < _MAX_BUFFER_BYTES:
            self._pending_audio.append(audio)
            self._pending_bytes += len(audio)
        yield None

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process frames; a VAD stop flushes the open utterance.

        Args:
            frame: The frame to process.
            direction: The direction of frame processing.
        """
        await super().process_frame(frame, direction)
        if (
            isinstance(frame, VADUserStoppedSpeakingFrame)
            and self._flush_on_vad_stop
            and self._open_utterance is not None
        ):
            if await self._send_json({"type": "flush"}):
                self.request_finalize()

    # ------------------------------------------------------------------ connection

    def _config_fields(self) -> dict[str, Any]:
        s = self._settings
        fields: dict[str, Any] = {"language": s.language or "auto", "interim": bool(s.interim_results),
                                  "vad_events": True}
        if s.endpoint_ms:
            fields["endpoint_ms"] = int(s.endpoint_ms)
        return fields

    def _build_url(self) -> str:
        params = {"sample_rate": self.sample_rate}
        for key, value in self._config_fields().items():
            params[key] = str(value).lower() if isinstance(value, bool) else value
        if self._ai_detection:
            params["ai_detection"] = "true"       # only in the address: fixed when the stream opens
        if self._diarization:
            params["diarization"] = "true"        # the same
            if self._max_speakers:
                params["max_speakers"] = int(self._max_speakers)
        return f"{self._url}?{urlencode(params)}"

    async def _connect(self):
        await super()._connect()
        await self._connect_websocket()
        # Started even when the connection failed: the receive loop's reconnect path retries it.
        if not self._receive_task:
            self._receive_task = self.create_task(self._receive_task_handler(self._report_error))

    async def _disconnect(self):
        await super()._disconnect()
        ws = self._websocket
        if ws is not None and ws.state is State.OPEN:
            try:
                await ws.send(json.dumps({"type": "end"}))
            except Exception as e:
                logger.debug(f"{self}: could not send end: {e}")
        if self._receive_task:
            await self.cancel_task(self._receive_task)
            self._receive_task = None
        await self._disconnect_websocket()

    async def _connect_websocket(self):
        try:
            if self._websocket and self._websocket.state is State.OPEN:
                return
            self._ready.clear()
            self._open_utterance = None
            logger.debug(f"{self}: connecting to Moses STT")
            self._websocket = await self._websocket_connect(
                self._build_url(), additional_headers=auth_headers(self._api_key)
            )
            await self._call_event_handler("on_connected")
        except InvalidStatus as e:
            self._websocket = None
            status = e.response.status_code
            reason = {401: "invalid API key", 402: "no credit left: top up at moses-ai.com/console",
                      403: "key refused (wrong key, missing STT scope, allowed websites or blocked)"}.get(status)
            await self._report_error(
                ErrorFrame(f"{self}: Moses refused the connection (HTTP {status}: {reason or e})", exception=e),
                force_treat_as_permanent=reason is not None,
            )
        except Exception as e:
            self._websocket = None
            await self.push_error(error_msg=f"{self}: unable to connect to Moses STT: {e}", exception=e)
            await self._call_event_handler("on_connection_error", f"{e}")

    async def _disconnect_websocket(self):
        try:
            if self._websocket:
                logger.debug(f"{self}: disconnecting from Moses STT")
                await self._websocket.close()
        except Exception as e:
            logger.debug(f"{self}: error closing the connection: {e}")
        finally:
            self._websocket = None
            self._ready.clear()
            self._open_utterance = None
            await self._call_event_handler("on_disconnected")

    async def _send_json(self, message: dict) -> bool:
        ws = self._websocket
        if ws is None or ws.state is not State.OPEN:
            return False
        try:
            await ws.send(json.dumps(message))
            return True
        except Exception as e:
            logger.debug(f"{self}: could not send {message.get('type')}: {e}")
            return False

    async def _receive_messages(self):
        ws = self._websocket
        if ws is None:
            raise ConnectionError("websocket not connected")
        try:
            await self._receive_loop(ws)
        except ConnectionClosed as e:
            code = e.rcvd.code if e.rcvd else None
            if code not in PERMANENT_CLOSE_CODES:
                raise
        code = ws.close_code
        if code in PERMANENT_CLOSE_CODES:
            await self._report_error(
                ErrorFrame(f"{self}: Moses closed the connection ({code}: {PERMANENT_CLOSE_CODES[code]})"),
                force_treat_as_permanent=True,
            )

    async def _receive_loop(self, ws):
        async for message in ws:
            if isinstance(message, bytes):
                continue
            try:
                event = json.loads(message)
            except json.JSONDecodeError:
                logger.warning(f"{self}: non-JSON message from Moses STT")
                continue
            await self._handle_event(event)

    async def _handle_event(self, event: dict[str, Any]):
        kind = event.get("type")
        if kind == "ready":
            self._ready.set()
            await self._send_pending_audio()
        elif kind == "speech_started":
            self._open_utterance = event.get("id")
        elif kind == "partial":
            text = (event.get("text") or "").strip()
            if text:
                self._open_utterance = event.get("id")
                await self.push_frame(
                    InterimTranscriptionFrame(text, self._user_id, time_now_iso8601(),
                                              self._frame_language(event), result=event)
                )
        elif kind == "final":
            if event.get("id") == self._open_utterance:
                self._open_utterance = None
            text = (event.get("text") or "").strip()
            self.confirm_finalize()
            if text:
                await self.emit_stt_usage_metrics()
                # With the VAD flush, the flush's final closes the turn (confirm_finalize above); without it
                # every server final does.
                speaker = self._speaker(event.get("speaker")) if self._diarization else None
                await self._push_transcription_runs(
                    [(speaker, self._apply_speaker_format(text, speaker))], language=self._frame_language(event), result=event,
                    finalized=not self._flush_on_vad_stop,
                )
                await self._handle_transcription(text, True, self._frame_language(event))
            else:
                await self._push_transcription_finalized()
        elif kind == "revision":
            # The final of this utterance read as English although a language was set; the server decoded it
            # again. The final has already gone to the LLM, so the corrected text is only logged.
            logger.debug(f"{self}: revision of utterance {event.get('id')}: {event.get('text')!r}")
        elif kind == "ai_speech":
            verdict = {k: v for k, v in event.items() if k != "type"}
            self.ai_speech_blocks.append(verdict)
            await self._call_event_handler("on_ai_speech", verdict)
        elif kind == "done":
            if isinstance(event.get("ai_speech"), dict):
                self.ai_speech = event["ai_speech"]
            if isinstance(event.get("speakers"), list):
                self.speakers = event["speakers"]
        elif kind == "error":
            await self.push_error(error_msg=f"{self}: Moses STT error {event.get('code')}: {event.get('message')}")
        # speech_ended, config: nothing to do

    async def _send_pending_audio(self):
        pending, self._pending_audio, self._pending_bytes = self._pending_audio, [], 0
        ws = self._websocket
        for chunk in pending:
            if ws is None or ws.state is not State.OPEN:
                return
            await ws.send(chunk)

    def _frame_language(self, event: dict[str, Any]) -> Language | None:
        code = event.get("language") or self._settings.language
        try:
            return Language(code) if code else None
        except ValueError:
            return None

    @traced_stt
    async def _handle_transcription(self, transcript: str, is_final: bool, language: Language | None = None):
        """Record a transcription for tracing."""
        pass
