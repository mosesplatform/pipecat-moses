# Changelog

## 0.1.0

- `MosesSTTService`: realtime speech-to-text over `wss://moses-ai.com/stt/realtime`, partial and final
  transcripts, `flush` on Pipecat's VAD stop for a fast final, runtime language and endpoint changes without
  reconnecting.
- `MosesTTSService`: realtime text-to-speech over `wss://moses-ai.com/tts/realtime`, LLM tokens streamed as they
  arrive, worker warm-up, `cancel` on interruptions, voice and language changes without reconnecting.
- Tested with Pipecat 1.17.0.
