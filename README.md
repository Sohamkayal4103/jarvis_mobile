# JARVIS: Your Second Memory

JARVIS is a mobile-first social intelligence agent built for the Gemma 4 + Cactus hackathon. The app is designed to help a user remember people better, recognize recurring voices, review recent conversations, and gradually build a living profile of the people in their life.

## Architecture Diagram

The diagram below shows how audio flows from the microphone, through Cactus on-device models, into the local identity and reasoning layers, and finally into SQLite — which feeds the next conversation and the Answer Mode responses.

```mermaid
flowchart TB
  subgraph User["Primary User"]
    Mic["Microphone"]
    Speaker["Phone speaker"]
  end

  subgraph App["JARVIS Mobile · React Native + Expo"]
    direction TB
    subgraph Screens["Screens"]
      Onboard["Onboarding +<br/>Voice Enrollment"]
      Menu["Menu"]
      RunAgent["Run Agent<br/>Conversation Capture"]
      Answer["Answer Mode<br/>Ask JARVIS"]
      Chars["Characters of<br/>Your Life"]
    end
    subgraph Capture["Audio Capture"]
      Recorder["expo-audio recorder<br/>16 kHz mono PCM WAV<br/>8 s rolling chunks · 5 min cap"]
      WavNorm["audioPcm.ts<br/>canonical WAV rewrite"]
      Import["audioTranscode.ts<br/>imported file splitter"]
    end
  end

  subgraph Cactus["Cactus React Native · on-device inference"]
    STT["CactusSTT<br/>Parakeet CTC 0.6b"]
    Diar["cactus_diarize<br/>Segmentation 3.0"]
    Embed["cactus_embed_speaker<br/>WeSpeaker ResNet34-LM"]
    LM["CactusLM<br/>Gemma 4 e2b-it · int4"]
    TTS["CactusAudio / expo-speech<br/>voice response"]
  end

  subgraph Identity["Identity Layer"]
    Cosine["Cosine similarity<br/>known-profile threshold 0.74<br/>session bucket threshold 0.70"]
    RunMean["Running-mean<br/>L2-normalized embedding"]
  end

  subgraph Reasoning["Reasoning Layer"]
    AnalysisPrompt["buildGemmaAnalysisMessages<br/>transcript + prior memory<br/>→ JSON analysis"]
    AnswerPrompt["buildGemmaResponseMessages<br/>question + prior memory<br/>modes: normal / rizz / joke / roast"]
    Parse["tryParseAnalysisJson<br/>sessionSummary · facts ·<br/>followUps · relationshipSignals"]
  end

  subgraph DB["Local SQLite · expo-sqlite"]
    People["people<br/>id · name · summary<br/>conversation_count"]
    Profiles["speaker_profiles<br/>embedding_json<br/>sample_count"]
    Sessions["sessions<br/>transcript_sheet<br/>analysis_json"]
    Turns["session_turns<br/>speaker → person"]
    Memories["person_memories<br/>fact · follow_up ·<br/>relationship_signal"]
  end

  Mic --> Recorder
  Recorder --> WavNorm
  Import --> WavNorm
  WavNorm --> STT
  WavNorm --> Diar
  WavNorm --> Embed

  Embed --> Cosine
  Profiles --> Cosine
  Cosine --> RunMean
  RunMean --> Profiles

  STT --> RunAgent
  Diar --> RunAgent
  RunAgent --> Turns
  RunAgent --> Sessions

  RunAgent -- reviewed transcript --> AnalysisPrompt
  People -- prior summary --> AnalysisPrompt
  Memories -- facts · follow-ups · signals --> AnalysisPrompt
  AnalysisPrompt --> LM
  LM --> Parse
  Parse -- merged summary --> People
  Parse -- new facts / follow-ups / signals --> Memories

  Answer -- question audio --> STT
  STT --> AnswerPrompt
  People --> AnswerPrompt
  Memories --> AnswerPrompt
  AnswerPrompt --> LM
  LM -- text --> TTS
  TTS --> Speaker

  Chars --> People
  Chars --> Memories
  Chars --> Profiles

  Onboard --> Embed
  Embed -- primary voiceprint --> Profiles
```

The two feedback loops worth highlighting:

- `Identity loop` — every chunk's embedding is matched against `speaker_profiles`, and on confirmed match the stored embedding is replaced by a running mean of existing and new samples, so voiceprints drift-correct over time.
- `Memory loop` — before each Gemma analysis, the app loads the person's prior `summary`, recent `facts`, open `follow_ups`, and last few `relationship_signals` (tone, affinity 1-5, topics) into the prompt. Gemma merges rather than overwrites, so each conversation deepens the character profile instead of replacing it.

## Architecture: How Cactus and Gemma Fit In

JARVIS is designed as a local-first mobile app.

- `React Native + Expo` provides the mobile UI, onboarding flow, and review experience.
- `Cactus React Native` is the on-device inference runtime used inside the app.
- `Gemma 4` is downloaded onto the phone and acts as the local reasoning model for memory extraction, conversation understanding, and future agent responses.
- `WeSpeaker ResNet34-LM` is the small bundled speaker-recognition model used for voice fingerprinting and speaker embeddings.
- `SQLite` stores the primary user profile, voiceprints, session state, and local relationship memory.
- Optional cloud sync can later be added for compact metadata only, while raw audio and embeddings stay on-device.

In practice, the architecture is split into two layers:

1. `On-device identity layer`
   This layer handles voice enrollment, speaker embedding, and future speaker matching.
2. `On-device reasoning layer`
   This layer uses Gemma 4 through Cactus to summarize conversations, extract useful facts, and power the social memory workflow.

## What the Agent Does

JARVIS is meant to feel like a private relationship-memory assistant that lives on the phone.

- Enrolls the primary user with a guided voice recording flow.
- Creates a local voiceprint so the app can later distinguish the user from other people.
- Downloads Gemma 4 onto the device for edge reasoning.
- Prepares the app for post-conversation analysis and people-memory workflows.
- Keeps the product direction centered on low-latency, privacy-preserving, edge-first AI.

## Core Use Cases

### 1. Voice Fingerprinting

The user records a clean onboarding sample, and JARVIS generates a speaker embedding that can later be compared against live speech. This is the foundation for recognizing who is speaking in future conversations.

### 2. Characters of Your Life

JARVIS is intended to maintain a list of people the user has interacted with before, along with:

- their name
- the last time the user spoke with them
- extracted facts and preferences
- open threads or follow-ups

### 3. Post-Conversation Review

After an active session ends, JARVIS should analyze the recent conversation locally and help the user review:

- whether the transcript is mostly correct
- which dialog belonged to the user
- which dialog belonged to the other person
- whether a known person was detected or a new person should be added

### 4. Social Recall

The long-term goal is for JARVIS to help the user remember who someone is, what they talked about previously, and what details matter before the next interaction.

### 5. Professional and Everyday Memory Support

The same flow can support:

- social events
- networking
- interviews
- meetings
- reconnecting with friends

## Current Mobile MVP Status

The current app already includes the local-first onboarding path:

- attractive landing page
- Gemma 4 download screen
- guided voice enrollment
- playback preview for the user recording
- local storage of the enrollment record in SQLite
- bundled speaker-model provisioning
- local speaker embedding generation for the primary user

This repo is the mobile client only. It is intentionally kept separate from the sibling `jarvis/` app and backend experiments.

## Planned App Flow

The intended next-stage product flow is:

1. Finish onboarding
2. Land on a menu page
3. Start a foreground session with `Run Agent`
4. Review recent conversations
5. Confirm speaker identity and dialog ownership
6. Update people profiles and memory locally

## Tech Stack

- `Expo`
- `React Native`
- `TypeScript`
- `Cactus React Native`
- `Gemma 4`
- `WeSpeaker ResNet34-LM`
- `expo-sqlite`
- `expo-audio`
- `expo-file-system`

## Project Structure

- [App.tsx](./App.tsx)
  Main mobile UI and onboarding flow.
- [src/lib/speakerEmbedding.ts](./src/lib/speakerEmbedding.ts)
  Bundled speaker-model provisioning and local voiceprint creation.
- [assets/models](./assets/models)
  Local-only cache for the speaker model. The ~12 MB WeSpeaker zip is gitignored and downloaded on first launch (see `SPEAKER_MODEL_DOWNLOAD_URL` in [src/lib/speakerEmbedding.ts](./src/lib/speakerEmbedding.ts)).
- [ios](./ios)
  Native iOS project for the dev build.
- [android](./android)
  Native Android project scaffold.

## Running the App

Install dependencies:

```bash
git clone <your-repo-url> jarvis-mobile
cd jarvis-mobile
npm install
```

Configure the speaker model. The WeSpeaker matcher (~12 MB) is **not** committed to the repo;
host `wespeaker-voxceleb-resnet34-lm-int4.zip` somewhere public — uploading it as a GitHub
Release asset on this repo is the easiest option — and expose the URL to the app:

```bash
# .env (gitignored)
EXPO_PUBLIC_SPEAKER_MODEL_URL=https://github.com/<you>/<repo>/releases/download/<tag>/wespeaker-voxceleb-resnet34-lm-int4.zip
```

(Or hardcode `SPEAKER_MODEL_DOWNLOAD_URL` in [src/lib/speakerEmbedding.ts](./src/lib/speakerEmbedding.ts).)
The app downloads and unzips it on first launch; speaker enrollment shows a clear error until this is set.

For the native Cactus workflow, use the development client:

```bash
npx expo start --dev-client --tunnel
```

If the native app needs to be rebuilt onto the device:

```bash
npx expo run:ios --device
```

## Notes

- `Expo Go` is not enough for the native Cactus voiceprint flow.
- Gemma 4 is intended to run locally on the device, not as a cloud-only dependency.
