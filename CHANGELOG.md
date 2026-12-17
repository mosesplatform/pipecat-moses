# Changelog

## 0.3.0

- `MosesSTTService(diarization=True, max_speakers=None)`: speaker labels, an add-on billed on top of STT. Each
  final `TranscriptionFrame` carries `speaker` (`TranscriptionSpeaker`, label `S1`, `S2`, ...); the new
  `speaker_format` setting writes it into the text; `speakers` holds each speaker's speech time after the stream.
- Tested with Pipecat 1.18.0.

## 0.2.0

- `MosesSTTService(ai_detection=True)`: AI speech detection, an add-on billed on top of STT. The server judges
  whether the voice is AI-generated; each verdict (`ai`, `real` or `uncertain`, about every 12 s of speech) goes
  to the `on_ai_speech` event handler and into `ai_speech_blocks`, the one for the whole stream into `ai_speech`.

## 0.1.0

- `MosesSTTService`: realtime speech-to-text over `wss://moses-ai.com/stt/realtime`, partial and final
  transcripts, `flush` on Pipecat's VAD stop for a fast final, runtime language and endpoint changes without
  reconnecting.
- `MosesTTSService`: realtime text-to-speech over `wss://moses-ai.com/tts/realtime`, LLM tokens streamed as they
  arrive, worker warm-up, `cancel` on interruptions, voice and language changes without reconnecting.
- Tested with Pipecat 1.17.0.
