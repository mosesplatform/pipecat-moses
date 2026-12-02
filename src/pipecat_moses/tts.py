#
# Copyright (c) 2026, Moses AI
#
# SPDX-License-Identifier: BSD-2-Clause
#

"""Moses realtime text-to-speech service for Pipecat.

Streams the LLM's text to ``wss://moses-ai.com/tts/realtime`` as it is generated and plays the audio while the
rest of the answer is still being written. The server cuts the text into clauses and sentences itself, so by
default the LLM tokens are passed straight through (``TextAggregationMode.TOKEN``).

The protocol has one answer at a time per connection: ``text`` messages, then ``end``; audio frames arrive in
order, and ``cancel`` (on an interruption) stops them at once.
"""

import asyncio
import json
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from typing import Any

from loguru import logger
from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    ErrorFrame,
    Frame,
    StartFrame,
    TTSAudioRawFrame,
    TTSStoppedFrame,
)
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TextAggregationMode, WebsocketTTSService
from pipecat.transcriptions.language import Language
from pipecat.utils.tracing.service_decorators import traced_tts
from pipecat.utils.types import NOT_GIVEN, NotGiven
from websockets.exceptions import ConnectionClosed, InvalidStatus
from websockets.protocol import State

from pipecat_moses._common import (
    DEFAULT_TTS_URL,
    PERMANENT_CLOSE_CODES,
    TTS_LANGUAGES,
    auth_headers,
    base_code,
)

#: Moses TTS audio: 16-bit mono PCM at 24 kHz (Pipecat resamples it to the pipeline's rate).
MOSES_TTS_SAMPLE_RATE = 24000

#: Seconds between keepalives while idle: the server closes realtime sessions after 300 s without a message.
_KEEPALIVE_S = 60.0


@dataclass
class MosesTTSSettings(TTSSettings):
    """Runtime-updatable settings for :class:`MosesTTSService`.

    Parameters:
        voice: Voice id: ``alba`` and 20 more English voices, ``german/juergen``, ``french/estelle``, ... or
            your own recorded voice as ``clone:<name>`` (``GET https://moses-ai.com/tts/v1/voices``).
        language: Language of the text (en, de, fr, it, pt, es, nl). A voice without a language prefix then
            speaks that language; ``None`` keeps the voice's own language.
        first_chunk_chars: Minimum length before the first segment of an answer may be cut at a comma
            (server default 30). Lower means earlier first audio.
    """

    first_chunk_chars: int | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)


class MosesTTSService(WebsocketTTSService):
    """Moses realtime text-to-speech (7 languages, own voices, hosted in Germany, nothing stored).

    Example::

        tts = MosesTTSService(
            api_key=os.getenv("MOSES_API_KEY"),
            settings=MosesTTSService.Settings(voice="alba"),
        )
    """

    Settings = MosesTTSSettings
    _settings: Settings

    def __init__(
        self,
        *,
        api_key: str,
        url: str = DEFAULT_TTS_URL,
        warmup: bool = True,
        text_aggregation_mode: TextAggregationMode = TextAggregationMode.TOKEN,
        settings: Settings | None = None,
        **kwargs,
    ):
        """Initialize the Moses TTS service.

        Args:
            api_key: A Moses API key with the TTS scope (``mk_...``, from moses-ai.com/console).
            url: The realtime endpoint. Defaults to ``wss://moses-ai.com/tts/realtime``.
            warmup: Reserve a worker for this connection and load the voice when connecting, for the fastest
                first audio. The server gives the reservation back after a while without speech.
            text_aggregation_mode: ``TOKEN`` (default) streams LLM tokens and lets Moses cut the text;
                ``SENTENCE`` sends whole sentences.
            settings: Runtime-updatable settings overriding the defaults.
            **kwargs: Additional arguments passed to :class:`WebsocketTTSService`.
        """
        default_settings = self.Settings(
            model="moses-tts",
            voice="alba",
            language=None,
            first_chunk_chars=None,
        )
        if settings is not None:
            default_settings.apply_update(settings)

        super().__init__(
            text_aggregation_mode=text_aggregation_mode,
            push_text_frames=True,
            push_stop_frames=True,
            push_start_frame=True,
            pause_frame_processing=True,
            settings=default_settings,
            **kwargs,
        )

        self._api_key = api_key
        self._url = url
        self._warmup = warmup

        self._receive_task: asyncio.Task | None = None
        # The audio context the server is speaking (audio frames carry no id: one answer at a time).
        self._context_id: str | None = None
        # After a cancel, audio of the cancelled answer is dropped until the server confirms "cancelled".
        self._cancelling = False

    def can_generate_metrics(self) -> bool:
        """Check if this service can generate processing metrics.

        Returns:
            True, as Moses TTS supports metrics.
        """
        return True

    def language_to_service_language(self, language: Language) -> str | None:
        """Convert a Pipecat language to a Moses TTS language code.

        Args:
            language: The language to convert.

        Returns:
            The two-letter code, or ``None`` (the voice's own language) when Moses doesn't support it.
        """
        code = base_code(language)
        if code not in TTS_LANGUAGES:
            logger.warning(f"{self}: language {language} isn't supported, using the voice's language")
            return None
        return code

    async def _update_settings(self, delta: TTSSettings) -> dict[str, Any]:
        """Apply a settings delta; voice and language changes apply from the next segment, without reconnecting.

        Args:
            delta: The settings that change.

        Returns:
            The changed fields with their previous values.
        """
        changed = await super()._update_settings(delta)
        if changed.keys() & {"voice", "language", "first_chunk_chars"}:
            await self._send_json({"type": "config", **self._config_fields()})
        return changed

    async def start(self, frame: StartFrame):
        """Start the service and connect.

        Args:
            frame: The start frame.
        """
        await super().start(frame)
        await self._connect()

    async def stop(self, frame: EndFrame):
        """Stop the service after the audio already requested has arrived.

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
        """Release the connection, the receive task and the keepalive (idempotent)."""
        await super().cleanup()
        await self._disconnect()

    # ------------------------------------------------------------------ connection

    def _config_fields(self) -> dict[str, Any]:
        s = self._settings
        fields: dict[str, Any] = {}
        if s.voice:
            fields["voice"] = s.voice
        if s.language:
            fields["language"] = s.language
        if s.first_chunk_chars is not None:
            fields["first_chunk_chars"] = int(s.first_chunk_chars)
        return fields

    async def _connect(self):
        await super()._connect()
        await self._connect_websocket()
        if self._websocket and not self._receive_task:
            self._receive_task = self.create_task(self._receive_task_handler(self._report_error))
        self._create_keepalive_task(_KEEPALIVE_S)

    async def _disconnect(self):
        await super()._disconnect()
        await self._cancel_keepalive_task()
        if self._receive_task:
            await self.cancel_task(self._receive_task)
            self._receive_task = None
        await self._disconnect_websocket()

    async def _connect_websocket(self):
        try:
            if self._websocket and self._websocket.state is State.OPEN:
                return
            logger.debug(f"{self}: connecting to Moses TTS")
            self._websocket = await self._websocket_connect(
                self._url, additional_headers=auth_headers(self._api_key)
            )
            self._context_id = None
            self._cancelling = False
            await self._send_json({"type": "config", **self._config_fields()})
            if self._warmup:
                await self._send_json({"type": "warmup"})
            await self._call_event_handler("on_connected")
        except InvalidStatus as e:
            self._websocket = None
            status = e.response.status_code
            reason = {401: "invalid API key", 402: "no credit left: top up at moses-ai.com/console",
                      403: "key refused (wrong key, missing TTS scope, allowed websites or blocked)"}.get(status)
            await self._report_error(
                ErrorFrame(f"{self}: Moses refused the connection (HTTP {status}: {reason or e})", exception=e),
                force_treat_as_permanent=reason is not None,
            )
        except Exception as e:
            self._websocket = None
            await self.push_error(error_msg=f"{self}: unable to connect to Moses TTS: {e}", exception=e)
            await self._call_event_handler("on_connection_error", f"{e}")

    async def _disconnect_websocket(self):
        try:
            await self.stop_all_metrics()
            ws = self._websocket
            if ws is not None:
                logger.debug(f"{self}: disconnecting from Moses TTS")
                if ws.state is State.OPEN and self._warmup:
                    await ws.send(json.dumps({"type": "release"}))
                await ws.close()
        except Exception as e:
            logger.debug(f"{self}: error closing the connection: {e}")
        finally:
            self._websocket = None
            self._context_id = None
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

    async def _send_keepalive(self):
        # An empty config changes nothing; it only counts as client activity.
        await self._send_json({"type": "config"})

    # ------------------------------------------------------------------ answers

    async def flush_audio(self, context_id: str | None = None):
        """End the current answer: Moses speaks the rest of the text, then sends ``done``.

        Args:
            context_id: The audio context to end (defaults to the active one).
        """
        if (context_id or self.get_active_audio_context_id()) and self._context_id:
            await self._send_json({"type": "end"})

    async def on_audio_context_interrupted(self, context_id: str):
        """Stop the server's audio at once when the user interrupts.

        Args:
            context_id: The interrupted audio context.
        """
        await self.stop_all_metrics()
        if self._context_id is not None:
            self._context_id = None
            self._cancelling = await self._send_json({"type": "cancel"})
        await super().on_audio_context_interrupted(context_id)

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
                ctx = self._context_id
                if self._cancelling or not ctx or not self.audio_context_available(ctx):
                    continue
                await self.append_to_audio_context(
                    ctx,
                    TTSAudioRawFrame(audio=message, sample_rate=MOSES_TTS_SAMPLE_RATE, num_channels=1,
                                     context_id=ctx),
                )
                continue
            try:
                event = json.loads(message)
            except json.JSONDecodeError:
                continue
            await self._handle_event(event)

    async def _handle_event(self, event: dict[str, Any]):
        kind = event.get("type")
        if kind == "done":
            ctx, self._context_id = self._context_id, None
            if ctx and self.audio_context_available(ctx):
                await self.append_to_audio_context(ctx, TTSStoppedFrame(context_id=ctx))
                await self.remove_audio_context(ctx)
            await self.stop_all_metrics()
        elif kind == "cancelled":
            self._cancelling = False
        elif kind == "error":
            message = event.get("message") or event.get("code") or "error"
            ctx = self._context_id
            await self.push_error(error_msg=f"{self}: Moses TTS error: {message}")
            if ctx and self.audio_context_available(ctx):
                # The server keeps the connection; end the answer so the pipeline doesn't wait for audio.
                await self._send_json({"type": "cancel"})
                self._cancelling = True
                self._context_id = None
                await self.append_to_audio_context(ctx, TTSStoppedFrame(context_id=ctx))
                await self.remove_audio_context(ctx)
        elif kind == "lease_expired":
            logger.debug(f"{self}: worker reservation ended ({event.get('reason')}); speech continues")
        # ready, config, segment, segment_end, warmed, released: nothing to do

    @traced_tts
    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
        """Send text of the current answer to Moses; audio arrives on the receive task.

        Args:
            text: Text to speak (an LLM token, or a sentence).
            context_id: The audio context of this answer.

        Yields:
            Frame: An error frame if the text couldn't be sent, otherwise None.
        """
        try:
            if not self._websocket or self._websocket.state is State.CLOSED:
                self._websocket = None
                await self._connect()
            self._context_id = context_id
            if not await self._send_json({"type": "text", "text": text}):
                raise ConnectionError("not connected")
            await self.start_tts_usage_metrics(text)
            yield None
        except Exception as e:
            yield ErrorFrame(error=f"{self}: could not send text to Moses TTS: {e}")
            yield TTSStoppedFrame(context_id=context_id)
