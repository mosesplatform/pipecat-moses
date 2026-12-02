#
# Copyright (c) 2026, Moses AI
#
# SPDX-License-Identifier: BSD-2-Clause
#

"""Shared constants for the Moses Pipecat services."""

from pipecat import version as pipecat_version
from pipecat.transcriptions.language import Language

__version__ = "0.1.0"

DEFAULT_STT_URL = "wss://moses-ai.com/stt/realtime"
DEFAULT_TTS_URL = "wss://moses-ai.com/tts/realtime"

#: Languages of the STT API (``GET /stt/v1/languages``).
STT_LANGUAGES = frozenset(
    "bg cs da de el en es et fi fr hr hu it lt lv mt nl pl pt ro ru sk sl sv uk".split()
)

#: Languages of the TTS API (``GET /tts/v1/languages``).
TTS_LANGUAGES = frozenset("en fr de it pt es nl".split())

#: WebSocket close codes after which reconnecting cannot help (bad key, scope, no credit, bad config).
PERMANENT_CLOSE_CODES = {4400: "bad configuration", 4401: "invalid API key",
                         4402: "no credit left: top up at moses-ai.com/console",
                         4403: "key not allowed (scope, allowed websites or blocked)"}


def client_name() -> str:
    """The client string sent with every connection (``User-Agent`` and ``X-Moses-Client``)."""
    return f"pipecat-moses/{__version__} pipecat/{pipecat_version()}"


def auth_headers(api_key: str) -> dict[str, str]:
    """Headers for the WebSocket handshake."""
    return {"Authorization": f"Bearer {api_key}", "User-Agent": client_name(),
            "X-Moses-Client": client_name()}


def base_code(language: Language | str | None) -> str | None:
    """``Language.DE_AT`` / ``"de-AT"`` -> ``"de"``; ``None`` stays ``None``."""
    if language is None:
        return None
    value = language.value if isinstance(language, Language) else str(language)
    return value.split("-")[0].split("_")[0].lower() or None
