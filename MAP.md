# JARVIS Mobile Map

- `App.tsx`
  Root app shell for onboarding, voice enrollment, model download, menu routing, and the `Run Agent` entry point.
- `src/screens/RunAgentScreen.tsx`
  Conversation capture and review workflow.
  Handles live recording, replay/test mode, imported-file testing, transcript review, person naming, and submit-to-analysis.
- `src/lib/runAgent.ts`
  Run Agent configuration and storage helpers.
  Defines the live-session limits, local model choices, transcript-sheet helpers, Gemma analysis prompt, and SQLite schema for `people`, `speaker_profiles`, `sessions`, `session_chunks`, `session_turns`, and `person_memories`.
- `src/lib/audioPcm.ts`
  Strict WAV validation and WAV chunk writing helpers.
  Accepts only `RIFF/WAVE`, `16 kHz`, `mono`, `16-bit PCM` audio for the local Run Agent processing path.
- `src/lib/audioTranscode.ts`
  Bridge for imported-audio replay chunking on iPhone.
- `src/lib/speakerEmbedding.ts`
  Primary-user voice enrollment and bundled speaker-model provisioning.

## Run Agent Architecture

- Capture
  Live audio is recorded on iPhone as `16 kHz` mono PCM WAV in rolling `8` second chunks, with an automatic stop at `5` minutes.
- Transcription
  `Run Agent` uses `parakeet-ctc-0.6b` through `cactus-react-native` for local STT.
  The app sends chunk WAV paths directly into Cactus and disables the Whisper-specific default prompt by passing an empty prompt.
- Diarization
  `pyannote/segmentation-3.0` is used per chunk for speaker-activity estimation and bucket assignment.
- Speaker identification
  A bundled WeSpeaker-style speaker embedding model is used to embed each chunk and compare it against locally stored speaker profiles with cosine similarity.
- Review
  Each chunk contributes to one session-wide transcript sheet.
  After capture ends, the user can reject the session, review transcript text, confirm detected people, and fill in missing names.
- Analysis
  The reviewed transcript is sent locally to Gemma 4 through `CactusLM`.
  Gemma returns JSON containing a session summary plus person-level summaries, facts, and follow-ups.
- Storage
  Session metadata, transcript turns, archived chunks, speaker profiles, and extracted memories are stored in local SQLite.

## Test Paths

- `Use last recording`
  Replays archived local session chunks from the latest completed recording.
- `Pick audio file`
  Imports a file from iPhone `Files`, copies it into app storage, and either:
  re-chunks it directly if it is already strict `16 kHz` mono PCM WAV, or
  uses the iPhone-side chunk splitter for other formats.
