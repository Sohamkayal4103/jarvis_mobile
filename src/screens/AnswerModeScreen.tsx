import { CactusAudio, CactusLM, CactusSTT } from "cactus-react-native";
import {
  AudioQuality,
  IOSOutputFormat,
  RecordingPresets,
  requestRecordingPermissionsAsync,
  setAudioModeAsync,
  useAudioRecorder,
  useAudioRecorderState,
} from "expo-audio";
import * as Speech from "expo-speech";
import * as FileSystem from "expo-file-system/legacy";
import * as SQLite from "expo-sqlite";
import { useCallback, useEffect, useRef, useState } from "react";
import { Platform, Pressable, ScrollView, StyleSheet, Text, TextInput, View } from "react-native";
import { parsePcm16Mono16kWav, writePcm16Mono16kWav } from "../lib/audioPcm";
import { transcodeAudioToMono16kWav } from "../lib/audioTranscode";
import {
  type AgentSessionTurn,
  type AgentSpeakerBucket,
  type AnswerResponseMode,
  averageEmbeddings,
  buildGemmaAnalysisMessages,
  buildGemmaResponseMessages,
  buildTranscriptSheet,
  cosineSimilarity,
  ensureRunAgentTables,
  type KnownSpeakerProfile,
  type PriorPersonContext,
  provisionDownloadedGemmaRuntime,
  RUN_AGENT_CHUNK_DIR,
  RUN_AGENT_STT_MODEL,
  RUN_AGENT_STT_MODEL_LABEL,
  RUN_AGENT_STT_OPTIONS,
  tryParseAnalysisJson,
} from "../lib/runAgent";
import {
  BUNDLED_SPEAKER_MODEL_LABEL,
  BUNDLED_SPEAKER_MODEL_SLUG,
  provisionBundledSpeakerModel,
} from "../lib/speakerEmbedding";

type PrimaryVoiceRecord = {
  displayName: string;
  embedding: number[] | null;
  embeddingModel: string | null;
};

type AnswerModeScreenProps = {
  db: SQLite.SQLiteDatabase | null;
  dbReady: boolean;
  gemmaZipUri: string | null;
  primaryVoiceRecord: PrimaryVoiceRecord | null;
  onBack: () => void;
  registerBackHandler: (handler: (() => void) | null) => void;
};

type SpeakerProfileJoinRow = {
  person_id: string;
  display_name: string;
  embedding_json: string;
  is_primary_user: number;
};

type PersonRow = {
  id: string;
  display_name: string;
  summary: string | null;
  is_primary_user: number;
  conversation_count?: number | null;
};

const KNOWN_PROFILE_THRESHOLD = 0.74;
const SESSION_BUCKET_THRESHOLD = 0.7;
const MAX_CHARACTERS = 25;
const MAX_ANSWER_RECORDING_SECONDS = 5 * 60;
const AUTO_STOP_MIN_QUESTION_MS = 900;
const AUTO_STOP_SILENCE_MS = 1400;
const AUTO_STOP_SPEECH_THRESHOLD_DB = -42;
const AGENT_TURN_BUCKET_KEY = "jarvis_agent";
const AGENT_TURN_LABEL = "JARVIS";
const ANSWER_MODES: Array<{ key: AnswerResponseMode; label: string }> = [
  { key: "normal", label: "Normal" },
  { key: "rizz", label: "Rizz" },
  { key: "joke", label: "Joke" },
  { key: "roast", label: "Roast" },
];
const ANSWER_RECORDING_OPTIONS = {
  ...RecordingPresets.HIGH_QUALITY,
  isMeteringEnabled: true,
  extension: Platform.OS === "ios" ? ".wav" : ".m4a",
  sampleRate: Platform.OS === "ios" ? 16_000 : 44_100,
  numberOfChannels: 1,
  bitRate: Platform.OS === "ios" ? 256_000 : 128_000,
  android: {
    ...RecordingPresets.HIGH_QUALITY.android,
    extension: ".m4a",
    audioSource: "voice_recognition" as const,
  },
  ios: {
    outputFormat: IOSOutputFormat.LINEARPCM,
    audioQuality: AudioQuality.MAX,
    linearPCMBitDepth: 16,
    linearPCMIsBigEndian: false,
    linearPCMIsFloat: false,
  },
  web: RecordingPresets.HIGH_QUALITY.web,
};

function sanitizeSpokenAnswer(rawText: string): string {
  return rawText
    .replace(/\*\*(.*?)\*\*/g, "$1")
    .replace(/\*(.*?)\*/g, "$1")
    .replace(/`([^`]+)`/g, "$1")
    .replace(/\s+/g, " ")
    .trim();
}

function buildSpeakerLabel(profile: KnownSpeakerProfile | null): string {
  if (!profile) {
    return "Unknown speaker";
  }
  return profile.isPrimaryUser ? `${profile.displayName} (you)` : profile.displayName;
}

function buildBucketLabel(bucket: AgentSpeakerBucket): string {
  return bucket.matchedPersonName?.trim() || bucket.displayName;
}

export default function AnswerModeScreen({
  db,
  dbReady,
  gemmaZipUri,
  primaryVoiceRecord,
  onBack,
  registerBackHandler,
}: AnswerModeScreenProps) {
  const [workflowStage, setWorkflowStage] = useState<"live" | "review">("live");
  const [isPreparing, setIsPreparing] = useState(true);
  const [preparationStatus, setPreparationStatus] = useState("Preparing Answering Mode...");
  const [preparationProgress, setPreparationProgress] = useState<number | null>(null);
  const [status, setStatus] = useState("Press record when you want JARVIS to listen and answer.");
  const [isRecordingQuestion, setIsRecordingQuestion] = useState(false);
  const [isAnswering, setIsAnswering] = useState(false);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [responseMode, setResponseMode] = useState<AnswerResponseMode>("normal");
  const [latestTranscript, setLatestTranscript] = useState("");
  const [latestAnswer, setLatestAnswer] = useState("");
  const [detectedSpeakerLabel, setDetectedSpeakerLabel] = useState("No speaker detected yet");
  const [knownProfiles, setKnownProfiles] = useState<KnownSpeakerProfile[]>([]);
  const [currentSessionId, setCurrentSessionId] = useState<string | null>(null);
  const [speakerBuckets, setSpeakerBuckets] = useState<Record<string, AgentSpeakerBucket>>({});
  const [sessionTurns, setSessionTurns] = useState<AgentSessionTurn[]>([]);
  const [bucketNameInputs, setBucketNameInputs] = useState<Record<string, string>>({});
  const [turnTextInputs, setTurnTextInputs] = useState<Record<string, string>>({});

  const questionRecorder = useAudioRecorder(ANSWER_RECORDING_OPTIONS);
  const recorderState = useAudioRecorderState(questionRecorder, 100);

  const knownProfilesRef = useRef<KnownSpeakerProfile[]>([]);
  const speakerBucketsRef = useRef<Record<string, AgentSpeakerBucket>>({});
  const sessionTurnsRef = useRef<AgentSessionTurn[]>([]);
  const recorderPreparedRef = useRef(false);
  const recorderRunningRef = useRef(false);
  const stopInFlightRef = useRef(false);
  const discardCurrentRecordingRef = useRef(false);
  const shouldResumeListeningAfterSpeechRef = useRef(false);
  const reviewRequestedRef = useRef(false);
  const sessionStartedAtRef = useRef(0);
  const sessionIdRef = useRef<string | null>(null);
  const speechDetectedRef = useRef(false);
  const silenceStartedAtMsRef = useRef<number | null>(null);
  const currentQuestionUriRef = useRef<string | null>(null);
  const backPressHandlerRef = useRef<() => Promise<void>>(async () => {});

  const sttRef = useRef<CactusSTT | null>(null);
  const speakerMatcherRef = useRef<CactusAudio | null>(null);
  const gemmaRef = useRef<CactusLM | null>(null);

  if (!sttRef.current) {
    sttRef.current = new CactusSTT({
      model: RUN_AGENT_STT_MODEL,
      options: { quantization: "int8", pro: false },
    });
  }

  useEffect(() => {
    knownProfilesRef.current = knownProfiles;
  }, [knownProfiles]);

  useEffect(() => {
    speakerBucketsRef.current = speakerBuckets;
  }, [speakerBuckets]);

  useEffect(() => {
    sessionTurnsRef.current = sessionTurns;
  }, [sessionTurns]);

  useEffect(() => {
    sessionIdRef.current = currentSessionId;
  }, [currentSessionId]);

  async function deleteFileIfPresent(uri: string | null | undefined): Promise<void> {
    if (!uri) {
      return;
    }

    try {
      const info = await FileSystem.getInfoAsync(uri);
      if (info.exists) {
        await FileSystem.deleteAsync(uri, { idempotent: true });
      }
    } catch {
      // Best-effort cleanup.
    }
  }

  async function loadKnownProfiles(database: SQLite.SQLiteDatabase): Promise<KnownSpeakerProfile[]> {
    const rows = await database.getAllAsync<SpeakerProfileJoinRow>(
      `
        SELECT
          speaker_profiles.person_id,
          people.display_name,
          speaker_profiles.embedding_json,
          people.is_primary_user
        FROM speaker_profiles
        JOIN people ON people.id = speaker_profiles.person_id
      `
    );

    return rows.flatMap((row) => {
      try {
        const embedding = JSON.parse(row.embedding_json) as number[];
        return [
          {
            personId: row.person_id,
            displayName: row.display_name,
            embedding,
            isPrimaryUser: row.is_primary_user === 1,
          },
        ];
      } catch {
        return [];
      }
    });
  }

  async function syncPrimaryUserProfile(
    database: SQLite.SQLiteDatabase,
    voiceRecord: PrimaryVoiceRecord | null
  ): Promise<void> {
    if (!voiceRecord?.embedding?.length) {
      return;
    }

    const timestamp = new Date().toISOString();
    const existingPrimary = await database.getFirstAsync<{ id: string }>(
      `SELECT id FROM people WHERE is_primary_user = 1 LIMIT 1`
    );
    const primaryPersonId = existingPrimary?.id ?? `person_primary_${Date.now()}`;

    if (existingPrimary) {
      await database.runAsync(
        `
          UPDATE people
          SET display_name = ?, updated_at = ?
          WHERE id = ?
        `,
        [voiceRecord.displayName || "You", timestamp, primaryPersonId]
      );
    } else {
      await database.runAsync(
        `
          INSERT INTO people (
            id,
            display_name,
            summary,
            created_at,
            updated_at,
            last_conversation_at,
            is_primary_user
          ) VALUES (?, ?, ?, ?, ?, ?, ?)
        `,
        [primaryPersonId, voiceRecord.displayName || "You", null, timestamp, timestamp, null, 1]
      );
    }

    const existingProfile = await database.getFirstAsync<{ id: string }>(
      `SELECT id FROM speaker_profiles WHERE source_key = ? LIMIT 1`,
      ["primary_user"]
    );

    if (existingProfile) {
      await database.runAsync(
        `
          UPDATE speaker_profiles
          SET person_id = ?, embedding_json = ?, embedding_model = ?, updated_at = ?, sample_count = sample_count + 1
          WHERE id = ?
        `,
        [
          primaryPersonId,
          JSON.stringify(voiceRecord.embedding),
          voiceRecord.embeddingModel ?? BUNDLED_SPEAKER_MODEL_SLUG,
          timestamp,
          existingProfile.id,
        ]
      );
    } else {
      await database.runAsync(
        `
          INSERT INTO speaker_profiles (
            id,
            person_id,
            source_key,
            embedding_json,
            embedding_model,
            sample_count,
            updated_at
          ) VALUES (?, ?, ?, ?, ?, ?, ?)
        `,
        [
          `speaker_primary_${Date.now()}`,
          primaryPersonId,
          "primary_user",
          JSON.stringify(voiceRecord.embedding),
          voiceRecord.embeddingModel ?? BUNDLED_SPEAKER_MODEL_SLUG,
          1,
          timestamp,
        ]
      );
    }
  }

  async function createSessionRecord(sessionId: string): Promise<void> {
    if (!db) {
      throw new Error("The local database is not ready yet.");
    }

    const startedAt = new Date().toISOString();
    await db.runAsync(
      `
        INSERT INTO sessions (
          id,
          started_at,
          ended_at,
          status,
          capture_mode,
          source_session_id,
          review_outcome,
          transcript_sheet,
          summary,
          analysis_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
      `,
      [sessionId, startedAt, null, "recording", "answer_mode", null, null, "", null, null]
    );
  }

  async function updateSessionSheet(sessionId: string, turns: AgentSessionTurn[]): Promise<void> {
    if (!db) {
      return;
    }

    await db.runAsync(`UPDATE sessions SET transcript_sheet = ? WHERE id = ?`, [buildTranscriptSheet(turns), sessionId]);
  }

  function resetDraftSessionState(nextSessionId: string | null = null): void {
    setWorkflowStage("live");
    setCurrentSessionId(nextSessionId);
    sessionIdRef.current = nextSessionId;
    setSpeakerBuckets({});
    speakerBucketsRef.current = {};
    setSessionTurns([]);
    sessionTurnsRef.current = [];
    setBucketNameInputs({});
    setTurnTextInputs({});
    reviewRequestedRef.current = false;
    sessionStartedAtRef.current = nextSessionId ? Date.now() : 0;
  }

  async function ensureActiveSessionId(): Promise<string> {
    const existingSessionId = sessionIdRef.current;
    if (existingSessionId) {
      return existingSessionId;
    }

    const nextSessionId = `answer_session_${Date.now()}`;
    resetDraftSessionState(nextSessionId);
    await createSessionRecord(nextSessionId);
    return nextSessionId;
  }

  function findBestKnownSpeakerMatch(embedding: number[] | null): KnownSpeakerProfile | null {
    if (!embedding?.length) {
      return null;
    }

    let matchedProfile: KnownSpeakerProfile | null = null;
    let matchedProfileScore = -1;

    for (const profile of knownProfilesRef.current) {
      const score = cosineSimilarity(embedding, profile.embedding);
      if (score > matchedProfileScore) {
        matchedProfile = profile;
        matchedProfileScore = score;
      }
    }

    if (!matchedProfile || matchedProfileScore < KNOWN_PROFILE_THRESHOLD) {
      return null;
    }

    return matchedProfile;
  }

  function updateBucket(bucket: AgentSpeakerBucket): void {
    const nextBuckets = {
      ...speakerBucketsRef.current,
      [bucket.key]: bucket,
    };
    speakerBucketsRef.current = nextBuckets;
    setSpeakerBuckets(nextBuckets);
    setBucketNameInputs((current) => ({
      ...current,
      [bucket.key]: current[bucket.key] ?? buildBucketLabel(bucket),
    }));
  }

  function resolveBucketForTurn(embedding: number[] | null): AgentSpeakerBucket {
    const currentBuckets = speakerBucketsRef.current;
    const profiles = knownProfilesRef.current;

    let matchedProfile: KnownSpeakerProfile | null = null;
    let matchedProfileScore = -1;
    for (const profile of profiles) {
      const score = cosineSimilarity(embedding, profile.embedding);
      if (score > matchedProfileScore) {
        matchedProfile = profile;
        matchedProfileScore = score;
      }
    }

    if (matchedProfile && matchedProfileScore >= KNOWN_PROFILE_THRESHOLD) {
      const existingBucket = Object.values(currentBuckets).find((bucket) => bucket.matchedPersonId === matchedProfile!.personId);
      if (existingBucket) {
        const mergedBucket: AgentSpeakerBucket = {
          ...existingBucket,
          chunkCount: existingBucket.chunkCount + 1,
          detectedSpeakerCount: Math.max(existingBucket.detectedSpeakerCount, 1),
          embedding: embedding ?? existingBucket.embedding,
          confidence: matchedProfileScore,
        };
        updateBucket(mergedBucket);
        return mergedBucket;
      }

      const detectedBucket: AgentSpeakerBucket = {
        key: `bucket_${Object.keys(currentBuckets).length + 1}`,
        displayName: matchedProfile.displayName,
        matchedPersonId: matchedProfile.personId,
        matchedPersonName: matchedProfile.displayName,
        detected: true,
        embedding,
        confidence: matchedProfileScore,
        chunkCount: 1,
        detectedSpeakerCount: 1,
      };
      updateBucket(detectedBucket);
      return detectedBucket;
    }

    let matchedBucket: AgentSpeakerBucket | null = null;
    let matchedBucketScore = -1;
    for (const bucket of Object.values(currentBuckets)) {
      const score = cosineSimilarity(embedding, bucket.embedding);
      if (score > matchedBucketScore) {
        matchedBucket = bucket;
        matchedBucketScore = score;
      }
    }

    if (matchedBucket && matchedBucketScore >= SESSION_BUCKET_THRESHOLD) {
      const mergedBucket: AgentSpeakerBucket = {
        ...matchedBucket,
        chunkCount: matchedBucket.chunkCount + 1,
        detectedSpeakerCount: Math.max(matchedBucket.detectedSpeakerCount, 1),
        embedding: embedding ?? matchedBucket.embedding,
        confidence: matchedBucket.confidence ?? matchedBucketScore,
      };
      updateBucket(mergedBucket);
      return mergedBucket;
    }

    const unknownSpeakerCount = Object.values(currentBuckets).filter((bucket) => !bucket.detected).length;
    const createdBucket: AgentSpeakerBucket = {
      key: `bucket_${Object.keys(currentBuckets).length + 1}`,
      displayName: `Speaker ${unknownSpeakerCount + 1}`,
      matchedPersonId: null,
      matchedPersonName: null,
      detected: false,
      embedding,
      confidence: null,
      chunkCount: 1,
      detectedSpeakerCount: 1,
    };
    updateBucket(createdBucket);
    return createdBucket;
  }

  async function loadPriorContext(
    database: SQLite.SQLiteDatabase,
    personId: string,
    displayName: string
  ): Promise<PriorPersonContext> {
    const personRow = await database.getFirstAsync<{
      summary: string | null;
      conversation_count: number | null;
    }>(
      `SELECT summary, conversation_count FROM people WHERE id = ? LIMIT 1`,
      [personId]
    );
    const factRows = await database.getAllAsync<{ content: string }>(
      `
        SELECT content FROM person_memories
        WHERE person_id = ? AND memory_type = 'fact'
        ORDER BY created_at DESC
        LIMIT 10
      `,
      [personId]
    );
    const followUpRows = await database.getAllAsync<{ content: string }>(
      `
        SELECT content FROM person_memories
        WHERE person_id = ? AND memory_type = 'follow_up'
        ORDER BY created_at DESC
        LIMIT 5
      `,
      [personId]
    );
    const signalRows = await database.getAllAsync<{
      content: string;
      source_session_id: string;
      created_at: string;
    }>(
      `
        SELECT content, source_session_id, created_at FROM person_memories
        WHERE person_id = ? AND memory_type = 'relationship_signal'
        ORDER BY created_at DESC
        LIMIT 5
      `,
      [personId]
    );

    const recentSignals = signalRows.flatMap((row) => {
      try {
        const parsed = JSON.parse(row.content) as {
          tone?: string | null;
          affinity?: number | null;
          topics?: string[];
        };
        return [
          {
            tone: parsed.tone ?? null,
            affinity: typeof parsed.affinity === "number" ? parsed.affinity : null,
            topics: Array.isArray(parsed.topics) ? parsed.topics : [],
            sessionId: row.source_session_id,
            createdAt: row.created_at,
          },
        ];
      } catch {
        return [];
      }
    });

    return {
      name: displayName,
      priorSummary: personRow?.summary ?? null,
      priorFacts: factRows.map((row) => row.content),
      openFollowUps: followUpRows.map((row) => row.content),
      conversationCount: personRow?.conversation_count ?? 0,
      recentSignals,
    };
  }

  async function appendTurnToDraftSession(
    database: SQLite.SQLiteDatabase,
    transcript: string,
    bucket: AgentSpeakerBucket
  ): Promise<void> {
    const sessionId = await ensureActiveSessionId();
    const turnIndex = sessionTurnsRef.current.length;
    const turn: AgentSessionTurn = {
      id: `answer_turn_${Date.now()}_${turnIndex}`,
      chunkIndex: turnIndex,
      speakerBucketKey: bucket.key,
      transcript,
      relativeStartMs: Math.max(0, Date.now() - sessionStartedAtRef.current),
      matchedPersonId: bucket.matchedPersonId,
      matchedPersonName: bucket.matchedPersonName ?? null,
      detected: bucket.detected,
      confidence: bucket.confidence,
    };

    const nextTurns = [...sessionTurnsRef.current, turn];
    sessionTurnsRef.current = nextTurns;
    setSessionTurns(nextTurns);
    setTurnTextInputs((current) => ({
      ...current,
      [turn.id]: current[turn.id] ?? turn.transcript,
    }));

    await database.runAsync(
      `
        INSERT INTO session_turns (
          id,
          session_id,
          chunk_index,
          speaker_bucket_key,
          speaker_label,
          matched_person_id,
          transcript,
          relative_start_ms,
          confidence,
          created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
      `,
      [
        turn.id,
        sessionId,
        turn.chunkIndex,
        turn.speakerBucketKey,
        buildBucketLabel(bucket),
        turn.matchedPersonId,
        turn.transcript,
        turn.relativeStartMs,
        turn.confidence,
        new Date().toISOString(),
      ]
    );

    await updateSessionSheet(sessionId, nextTurns);
  }

  async function appendAgentTurnToDraftSession(
    database: SQLite.SQLiteDatabase,
    transcript: string
  ): Promise<void> {
    const sessionId = await ensureActiveSessionId();
    const turnIndex = sessionTurnsRef.current.length;
    const turn: AgentSessionTurn = {
      id: `answer_turn_agent_${Date.now()}_${turnIndex}`,
      chunkIndex: turnIndex,
      speakerBucketKey: AGENT_TURN_BUCKET_KEY,
      transcript,
      relativeStartMs: Math.max(0, Date.now() - sessionStartedAtRef.current),
      matchedPersonId: null,
      matchedPersonName: AGENT_TURN_LABEL,
      detected: true,
      confidence: null,
    };

    const nextTurns = [...sessionTurnsRef.current, turn];
    sessionTurnsRef.current = nextTurns;
    setSessionTurns(nextTurns);
    setTurnTextInputs((current) => ({
      ...current,
      [turn.id]: current[turn.id] ?? turn.transcript,
    }));

    await database.runAsync(
      `
        INSERT INTO session_turns (
          id,
          session_id,
          chunk_index,
          speaker_bucket_key,
          speaker_label,
          matched_person_id,
          transcript,
          relative_start_ms,
          confidence,
          created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
      `,
      [
        turn.id,
        sessionId,
        turn.chunkIndex,
        turn.speakerBucketKey,
        AGENT_TURN_LABEL,
        null,
        turn.transcript,
        turn.relativeStartMs,
        null,
        new Date().toISOString(),
      ]
    );

    await updateSessionSheet(sessionId, nextTurns);
  }

  async function normalizeQuestionAudio(audioUri: string): Promise<string> {
    const questionId = `answer-question-${Date.now()}`;
    const normalizedDir = `${RUN_AGENT_CHUNK_DIR}/${questionId}`;
    const normalizedUri = `${normalizedDir}/question.wav`;

    await FileSystem.makeDirectoryAsync(normalizedDir, { intermediates: true });

    let parsed;
    try {
      parsed = await parsePcm16Mono16kWav(audioUri);
    } catch {
      await transcodeAudioToMono16kWav(audioUri, normalizedUri);
      parsed = await parsePcm16Mono16kWav(normalizedUri);
    }

    await writePcm16Mono16kWav(normalizedUri, parsed.pcmBytes);
    return normalizedUri;
  }

  async function stopAnswerPlayback(): Promise<void> {
    shouldResumeListeningAfterSpeechRef.current = false;
    Speech.stop();
  }

  function resetTurnDetection(): void {
    speechDetectedRef.current = false;
    silenceStartedAtMsRef.current = null;
  }

  async function openReviewStage(): Promise<void> {
    const sessionId = sessionIdRef.current;
    if (!sessionId || sessionTurnsRef.current.length === 0) {
      setStatus("No captured dialog yet.");
      reviewRequestedRef.current = false;
      return;
    }

    if (db) {
      await db.runAsync(`UPDATE sessions SET ended_at = ?, status = ? WHERE id = ?`, [new Date().toISOString(), "review", sessionId]);
    }

    shouldResumeListeningAfterSpeechRef.current = false;
    reviewRequestedRef.current = false;
    setWorkflowStage("review");
    setStatus("Review the transcript, confirm names, and save it to memory.");
  }

  async function requestReview(): Promise<void> {
    if (isSubmitting) {
      return;
    }

    shouldResumeListeningAfterSpeechRef.current = false;
    reviewRequestedRef.current = true;

    if (isAnswering) {
      setStatus("Finishing the reply, then opening review...");
      return;
    }

    if (isRecordingQuestion) {
      if (speechDetectedRef.current || (recorderState.durationMillis ?? 0) >= AUTO_STOP_MIN_QUESTION_MS) {
        setStatus("Finishing this question, then opening review...");
        void stopQuestionRecording({ processingStatus: "Understanding the question..." });
        return;
      }

      discardCurrentRecordingRef.current = true;
      reviewRequestedRef.current = false;
      await stopQuestionRecording({ discard: true });
      await openReviewStage();
      return;
    }

    await openReviewStage();
  }

  const handleBackPress = useCallback(async (): Promise<void> => {
    if (isAnswering) {
      return;
    }

    if (recorderPreparedRef.current || recorderRunningRef.current) {
      discardCurrentRecordingRef.current = true;
      resetTurnDetection();
      try {
        await questionRecorder.stop();
      } catch {}
      recorderPreparedRef.current = false;
      recorderRunningRef.current = false;
      setIsRecordingQuestion(false);
    }

    await stopAnswerPlayback();
    onBack();
  }, [isAnswering, onBack, questionRecorder]);

  useEffect(() => {
    backPressHandlerRef.current = handleBackPress;
  }, [handleBackPress]);

  useEffect(() => {
    registerBackHandler(() => {
      void backPressHandlerRef.current();
    });

    return () => {
      registerBackHandler(null);
    };
  }, [registerBackHandler]);

  useEffect(() => {
    let cancelled = false;

    const prepare = async () => {
      if (!dbReady || !db) {
        return;
      }

      try {
        setIsPreparing(true);
        setPreparationStatus("Preparing local profiles...");
        setPreparationProgress(0.08);

        await ensureRunAgentTables(db);
        await FileSystem.makeDirectoryAsync(RUN_AGENT_CHUNK_DIR, { intermediates: true });
        await syncPrimaryUserProfile(db, primaryVoiceRecord);
        const profiles = await loadKnownProfiles(db);
        if (!cancelled) {
          setKnownProfiles(profiles);
        }

        if (Platform.OS !== "ios") {
          if (!cancelled) {
            setPreparationStatus("Answering Mode currently expects the iPhone WAV audio path.");
          }
          return;
        }

        setPreparationStatus(`Downloading ${RUN_AGENT_STT_MODEL_LABEL}...`);
        setPreparationProgress(0.2);
        await sttRef.current?.download({
          onProgress: (progress) => {
            if (!cancelled) {
              setPreparationProgress(0.2 + progress * 0.2);
            }
          },
        });

        setPreparationStatus("Provisioning speaker matcher...");
        setPreparationProgress(0.46);
        const provisionedSpeakerModel = await provisionBundledSpeakerModel((progress) => {
          if (!cancelled) {
            setPreparationProgress(0.46 + progress * 0.18);
          }
        });

        speakerMatcherRef.current = new CactusAudio({
          model: provisionedSpeakerModel.modelPath,
          options: { quantization: "int4", pro: false },
        });

        if (!gemmaZipUri) {
          throw new Error("Gemma 4 is not downloaded yet. Complete the onboarding download first.");
        }

        setPreparationStatus("Loading Gemma 4...");
        setPreparationProgress(0.68);
        const gemmaModelPath = await provisionDownloadedGemmaRuntime(gemmaZipUri, (progress) => {
          if (!cancelled) {
            setPreparationProgress(0.68 + progress * 0.12);
          }
        });

        gemmaRef.current = new CactusLM({
          model: gemmaModelPath,
          options: { quantization: "int4", pro: false },
        });

        setPreparationStatus("Warming up Answering Mode...");
        setPreparationProgress(0.86);
        await gemmaRef.current.init();

        if (!cancelled) {
          setPreparationProgress(1);
          setPreparationStatus("Answering Mode is ready.");
          setStatus("Press record when you want JARVIS to listen and answer.");
        }
      } catch (error) {
        if (!cancelled) {
          const message = error instanceof Error ? error.message : "Could not prepare Answering Mode.";
          setPreparationStatus(message);
          setStatus(message);
        }
      } finally {
        if (!cancelled) {
          setIsPreparing(false);
        }
      }
    };

    void prepare();

    return () => {
      cancelled = true;
      shouldResumeListeningAfterSpeechRef.current = false;
      Speech.stop();
      if (recorderPreparedRef.current || recorderRunningRef.current) {
        recorderPreparedRef.current = false;
        recorderRunningRef.current = false;
        void questionRecorder.stop().catch(() => {});
      }
      void setAudioModeAsync({
        playsInSilentMode: true,
        allowsRecording: false,
      }).catch(() => {});
      void sttRef.current?.destroy().catch(() => {});
      void speakerMatcherRef.current?.destroy().catch(() => {});
      void gemmaRef.current?.destroy().catch(() => {});
      gemmaRef.current = null;
    };
  }, [db, dbReady, gemmaZipUri, primaryVoiceRecord, questionRecorder]);

  async function startQuestionRecording(): Promise<void> {
    if (workflowStage !== "live") {
      setStatus("Finish the current review before starting another live answer session.");
      return;
    }

    if (!dbReady || !db) {
      setStatus("The local database is still loading.");
      return;
    }

    if (Platform.OS !== "ios") {
      setStatus("Answering Mode currently expects the iPhone audio path.");
      return;
    }

    if (isPreparing || !speakerMatcherRef.current || !gemmaRef.current) {
      setStatus(preparationStatus || "Answering Mode is still preparing.");
      return;
    }

    try {
      const permission = await requestRecordingPermissionsAsync();
      if (!permission.granted) {
        setStatus("Microphone permission denied.");
        return;
      }

      shouldResumeListeningAfterSpeechRef.current = false;
      Speech.stop();
      setLatestTranscript("");
      setLatestAnswer("");
      setDetectedSpeakerLabel("Listening...");
      discardCurrentRecordingRef.current = false;
      stopInFlightRef.current = false;
      resetTurnDetection();

      await setAudioModeAsync({
        playsInSilentMode: true,
        allowsRecording: true,
      });

      await questionRecorder.prepareToRecordAsync();
      recorderPreparedRef.current = true;
      questionRecorder.record({ forDuration: MAX_ANSWER_RECORDING_SECONDS });
      recorderRunningRef.current = true;
      setIsRecordingQuestion(true);
      setStatus("Listening for the question...");
    } catch (error) {
      const message = error instanceof Error ? error.message : "Could not start recording.";
      setStatus(message);
      setIsRecordingQuestion(false);
      recorderPreparedRef.current = false;
      recorderRunningRef.current = false;
      resetTurnDetection();
    }
  }

  async function stopQuestionRecording(options?: {
    discard?: boolean;
    processingStatus?: string;
  }): Promise<void> {
    if (!recorderPreparedRef.current && !recorderRunningRef.current) {
      return;
    }
    if (stopInFlightRef.current) {
      return;
    }

    const database = db;
    if (!database) {
      setStatus("The local database is still loading.");
      return;
    }

    stopInFlightRef.current = true;

    try {
      await questionRecorder.stop();
    } catch (error) {
      const message = error instanceof Error ? error.message : "Could not stop recording.";
      setStatus(message);
    } finally {
      recorderPreparedRef.current = false;
      recorderRunningRef.current = false;
      setIsRecordingQuestion(false);
      currentQuestionUriRef.current = questionRecorder.uri ?? null;
      resetTurnDetection();
      await setAudioModeAsync({
        playsInSilentMode: true,
        allowsRecording: false,
      }).catch(() => {});
    }

    const questionUri = currentQuestionUriRef.current;
    currentQuestionUriRef.current = null;

    if (!questionUri) {
      setStatus("That recording could not be read. Please try again.");
      stopInFlightRef.current = false;
      return;
    }

    if (options?.discard || discardCurrentRecordingRef.current) {
      discardCurrentRecordingRef.current = false;
      await deleteFileIfPresent(questionUri);
      setStatus("Listening cancelled.");
      stopInFlightRef.current = false;
      return;
    }

    let normalizedUri: string | null = null;

    try {
      setIsAnswering(true);
      setStatus(options?.processingStatus ?? "Understanding the question...");

      normalizedUri = await normalizeQuestionAudio(questionUri);

      const [transcriptionResult, embeddingResult] = await Promise.all([
        sttRef.current!.transcribe({
          audio: normalizedUri,
          prompt: "",
          options: RUN_AGENT_STT_OPTIONS,
        }),
        speakerMatcherRef.current!.embedSpeaker({
          audio: normalizedUri,
        }),
      ]);

      const questionText = transcriptionResult.response.trim();
      if (!questionText) {
        throw new Error("I couldn't catch the question. Please try again.");
      }

      setLatestTranscript(questionText);

      const embedding = embeddingResult.success ? embeddingResult.embedding : null;
      const bucket = resolveBucketForTurn(embedding);
      setDetectedSpeakerLabel(buildBucketLabel(bucket));
      await appendTurnToDraftSession(database, questionText, bucket);

      let priorContext: PriorPersonContext[] = [];
      if (bucket.matchedPersonId && bucket.matchedPersonName) {
        setStatus(`Thinking about ${bucket.matchedPersonName}...`);
        priorContext = [await loadPriorContext(database, bucket.matchedPersonId, bucket.matchedPersonName)];
      } else {
        setStatus("Thinking...");
      }

      const completion = await gemmaRef.current!.complete({
        messages: buildGemmaResponseMessages(questionText, bucket.matchedPersonName ?? null, priorContext, responseMode),
        options: {
          maxTokens: 180,
          temperature: 0.2,
        },
      });

      const spokenAnswer = sanitizeSpokenAnswer(completion.response);
      if (!spokenAnswer) {
        throw new Error("I couldn't produce a reply just now. Please try again.");
      }

      await appendAgentTurnToDraftSession(database, spokenAnswer);
      setLatestAnswer(spokenAnswer);
      setStatus("Speaking...");
      shouldResumeListeningAfterSpeechRef.current = false;
      Speech.stop();
      shouldResumeListeningAfterSpeechRef.current = true;
      Speech.speak(spokenAnswer, {
        language: "en-US",
        rate: 1,
        pitch: 1,
        onDone: () => {
          if (reviewRequestedRef.current) {
            void openReviewStage();
            return;
          }
          if (!shouldResumeListeningAfterSpeechRef.current || workflowStage !== "live") {
            return;
          }
          shouldResumeListeningAfterSpeechRef.current = false;
          setStatus("Listening for the next question...");
          void startQuestionRecording();
        },
        onStopped: () => {
          if (reviewRequestedRef.current) {
            void openReviewStage();
            return;
          }
          if (!shouldResumeListeningAfterSpeechRef.current || workflowStage !== "live") {
            return;
          }
          shouldResumeListeningAfterSpeechRef.current = false;
          setStatus("Listening for the next question...");
          void startQuestionRecording();
        },
        onError: () => {
          shouldResumeListeningAfterSpeechRef.current = false;
          setStatus("Answer ready. Playback was interrupted.");
        },
      });
    } catch (error) {
      const message = error instanceof Error ? error.message : "Could not answer that question.";
      shouldResumeListeningAfterSpeechRef.current = false;
      setStatus(message);
      if (reviewRequestedRef.current) {
        await openReviewStage();
      }
    } finally {
      setIsAnswering(false);
      discardCurrentRecordingRef.current = false;
      stopInFlightRef.current = false;
      await deleteFileIfPresent(questionUri);
      await deleteFileIfPresent(normalizedUri);
    }
  }

  async function submitReviewedSession(): Promise<void> {
    const sessionId = sessionIdRef.current;
    if (!db || !sessionId) {
      setStatus("The local session record is missing.");
      return;
    }

    try {
      setIsSubmitting(true);
      setStatus("Saving the reviewed people and transcript locally...");

      const timestamp = new Date().toISOString();
      const bucketPersonMap: Record<string, { personId: string; displayName: string }> = {};
      const currentCharacterCountRow = await db.getFirstAsync<{ count: number | null }>(
        `SELECT COUNT(*) AS count FROM people WHERE COALESCE(is_primary_user, 0) = 0`
      );
      let remainingCharacterSlots = Math.max(0, MAX_CHARACTERS - (currentCharacterCountRow?.count ?? 0));

      for (const bucket of Object.values(speakerBucketsRef.current)) {
        if (bucket.key === AGENT_TURN_BUCKET_KEY) {
          continue;
        }
        const chosenName = (bucketNameInputs[bucket.key] ?? buildBucketLabel(bucket)).trim();
        if (!chosenName) {
          throw new Error("Please name every detected speaker before saving.");
        }

        let person = await db.getFirstAsync<PersonRow>(
          `SELECT id, display_name, summary, is_primary_user, conversation_count FROM people WHERE lower(display_name) = lower(?) LIMIT 1`,
          [chosenName]
        );

        if (!person && bucket.matchedPersonId) {
          person = await db.getFirstAsync<PersonRow>(
            `SELECT id, display_name, summary, is_primary_user, conversation_count FROM people WHERE id = ? LIMIT 1`,
            [bucket.matchedPersonId]
          );
        }

        const personId = person?.id ?? `person_${Date.now()}_${bucket.key}`;
        if (person) {
          await db.runAsync(
            `
              UPDATE people
              SET display_name = ?, updated_at = ?, last_conversation_at = ?
              WHERE id = ?
            `,
            [chosenName, timestamp, timestamp, personId]
          );
        } else {
          if (remainingCharacterSlots <= 0) {
            throw new Error(
              `JARVIS can store up to ${MAX_CHARACTERS} characters in this build. Rename this speaker to an existing person or free up space first.`
            );
          }
          await db.runAsync(
            `
              INSERT INTO people (
                id,
                display_name,
                summary,
                created_at,
                updated_at,
                last_conversation_at,
                is_primary_user
              ) VALUES (?, ?, ?, ?, ?, ?, ?)
            `,
            [personId, chosenName, null, timestamp, timestamp, timestamp, 0]
          );
          remainingCharacterSlots -= 1;
        }

        if (bucket.embedding?.length) {
          const existingProfile = await db.getFirstAsync<{
            id: string;
            embedding_json: string;
            sample_count: number;
          }>(`SELECT id, embedding_json, sample_count FROM speaker_profiles WHERE person_id = ? LIMIT 1`, [personId]);

          if (existingProfile) {
            let existingEmbedding: number[] | null = null;
            try {
              const parsed = JSON.parse(existingProfile.embedding_json);
              if (Array.isArray(parsed)) {
                existingEmbedding = parsed as number[];
              }
            } catch {
              existingEmbedding = null;
            }

            const mergedEmbedding = averageEmbeddings(existingEmbedding, existingProfile.sample_count ?? 0, bucket.embedding);
            await db.runAsync(
              `
                UPDATE speaker_profiles
                SET embedding_json = ?, embedding_model = ?, updated_at = ?, sample_count = sample_count + 1
                WHERE id = ?
              `,
              [JSON.stringify(mergedEmbedding), BUNDLED_SPEAKER_MODEL_SLUG, timestamp, existingProfile.id]
            );
          } else {
            await db.runAsync(
              `
                INSERT INTO speaker_profiles (
                  id,
                  person_id,
                  source_key,
                  embedding_json,
                  embedding_model,
                  sample_count,
                  updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
              `,
              [
                `speaker_profile_${Date.now()}_${bucket.key}`,
                personId,
                `answer_mode_${sessionId}_${bucket.key}`,
                JSON.stringify(bucket.embedding),
                BUNDLED_SPEAKER_MODEL_SLUG,
                1,
                timestamp,
              ]
            );
          }
        }

        bucketPersonMap[bucket.key] = { personId, displayName: chosenName };
      }

      const reviewedTurns = sessionTurnsRef.current.map((turn) => {
        if (turn.speakerBucketKey === AGENT_TURN_BUCKET_KEY) {
          const chosenText = (turnTextInputs[turn.id] ?? turn.transcript).trim();
          return {
            ...turn,
            transcript: chosenText,
            matchedPersonId: null,
            matchedPersonName: AGENT_TURN_LABEL,
          };
        }
        const chosenText = (turnTextInputs[turn.id] ?? turn.transcript).trim();
        const resolvedPerson = bucketPersonMap[turn.speakerBucketKey];
        return {
          ...turn,
          transcript: chosenText,
          matchedPersonId: resolvedPerson.personId,
          matchedPersonName: resolvedPerson.displayName,
        };
      });

      sessionTurnsRef.current = reviewedTurns;
      setSessionTurns(reviewedTurns);

      for (const turn of reviewedTurns) {
        await db.runAsync(
          `
            UPDATE session_turns
            SET speaker_label = ?, matched_person_id = ?, transcript = ?, confidence = ?
            WHERE id = ?
          `,
          [
            turn.speakerBucketKey === AGENT_TURN_BUCKET_KEY ? AGENT_TURN_LABEL : turn.matchedPersonName ?? turn.speakerBucketKey,
            turn.speakerBucketKey === AGENT_TURN_BUCKET_KEY ? null : turn.matchedPersonId,
            turn.transcript,
            turn.confidence,
            turn.id,
          ]
        );
      }

      const reviewedSheet = buildTranscriptSheet(reviewedTurns);
      await db.runAsync(
        `
          UPDATE sessions
          SET transcript_sheet = ?, status = ?, review_outcome = ?
          WHERE id = ?
        `,
        [reviewedSheet, "analyzing", "submitted", sessionId]
      );

      setStatus("Preparing Gemma 4 for local conversation analysis...");
      if (!gemmaZipUri) {
        throw new Error("Gemma 4 is not downloaded yet. Complete the onboarding download first.");
      }

      const gemmaModelPath = await provisionDownloadedGemmaRuntime(gemmaZipUri);
      const gemma = new CactusLM({
        model: gemmaModelPath,
        options: { quantization: "int4", pro: false },
      });

      try {
        const priorContextEntries = await Promise.all(
          Object.values(bucketPersonMap).map((person) => loadPriorContext(db, person.personId, person.displayName))
        );

        setStatus("Analyzing the reviewed conversation with Gemma 4...");
        const analysisResult = await gemma.complete({
          messages: buildGemmaAnalysisMessages(
            reviewedSheet,
            Object.values(bucketPersonMap).map((person) => person.displayName),
            priorContextEntries
          ),
          options: {
            maxTokens: 640,
            temperature: 0.1,
          },
        });

        const parsedAnalysis = tryParseAnalysisJson(analysisResult.response);
        if (parsedAnalysis?.people?.length) {
          for (const personAnalysis of parsedAnalysis.people) {
            const matchingPerson = await db.getFirstAsync<PersonRow>(
              `SELECT id, display_name, summary, is_primary_user, conversation_count FROM people WHERE lower(display_name) = lower(?) LIMIT 1`,
              [personAnalysis.name]
            );

            if (!matchingPerson) {
              continue;
            }

            if (personAnalysis.summary?.trim()) {
              await db.runAsync(
                `
                  UPDATE people
                  SET summary = ?, updated_at = ?, last_conversation_at = ?
                  WHERE id = ?
                `,
                [personAnalysis.summary.trim(), timestamp, timestamp, matchingPerson.id]
              );
            }

            for (const fact of personAnalysis.facts ?? []) {
              if (!fact.trim()) continue;
              await db.runAsync(
                `
                  INSERT INTO person_memories (
                    id,
                    person_id,
                    memory_type,
                    content,
                    source_session_id,
                    created_at
                  ) VALUES (?, ?, ?, ?, ?, ?)
                `,
                [`memory_fact_${Date.now()}_${Math.random()}`, matchingPerson.id, "fact", fact.trim(), sessionId, timestamp]
              );
            }

            for (const followUp of personAnalysis.followUps ?? []) {
              if (!followUp.trim()) continue;
              await db.runAsync(
                `
                  INSERT INTO person_memories (
                    id,
                    person_id,
                    memory_type,
                    content,
                    source_session_id,
                    created_at
                  ) VALUES (?, ?, ?, ?, ?, ?)
                `,
                [
                  `memory_followup_${Date.now()}_${Math.random()}`,
                  matchingPerson.id,
                  "follow_up",
                  followUp.trim(),
                  sessionId,
                  timestamp,
                ]
              );
            }

            const rawSignals = personAnalysis.relationshipSignals;
            if (rawSignals && (rawSignals.tone || typeof rawSignals.affinity === "number" || (rawSignals.topics?.length ?? 0) > 0)) {
              const normalizedSignal = {
                tone: typeof rawSignals.tone === "string" ? rawSignals.tone.trim() || null : null,
                affinity:
                  typeof rawSignals.affinity === "number" && !Number.isNaN(rawSignals.affinity)
                    ? Math.max(1, Math.min(5, rawSignals.affinity))
                    : null,
                topics: Array.isArray(rawSignals.topics)
                  ? rawSignals.topics.map((topic) => topic.trim()).filter((topic) => topic.length > 0).slice(0, 5)
                  : [],
              };
              await db.runAsync(
                `
                  INSERT INTO person_memories (
                    id,
                    person_id,
                    memory_type,
                    content,
                    source_session_id,
                    created_at
                  ) VALUES (?, ?, ?, ?, ?, ?)
                `,
                [
                  `memory_signal_${Date.now()}_${Math.random()}`,
                  matchingPerson.id,
                  "relationship_signal",
                  JSON.stringify(normalizedSignal),
                  sessionId,
                  timestamp,
                ]
              );
            }
          }
        }

        for (const person of Object.values(bucketPersonMap)) {
          await db.runAsync(
            `UPDATE people SET conversation_count = COALESCE(conversation_count, 0) + 1, updated_at = ? WHERE id = ?`,
            [timestamp, person.personId]
          );
        }

        await db.runAsync(
          `
            UPDATE sessions
            SET status = ?, summary = ?, analysis_json = ?, ended_at = ?
            WHERE id = ?
          `,
          [
            "completed",
            parsedAnalysis?.sessionSummary?.trim() || "Conversation analyzed locally.",
            JSON.stringify(parsedAnalysis ?? { rawResponse: analysisResult.response }),
            timestamp,
            sessionId,
          ]
        );
      } finally {
        await gemma.destroy().catch(() => {});
      }

      const refreshedProfiles = await loadKnownProfiles(db);
      setKnownProfiles(refreshedProfiles);
      resetDraftSessionState(null);
      setLatestTranscript("");
      setLatestAnswer("");
      setDetectedSpeakerLabel("No speaker detected yet");
      setStatus("Answering session saved locally. Start listening when you're ready.");
    } catch (error) {
      const message = error instanceof Error ? error.message : "Could not save the reviewed answering session.";
      setStatus(message);
      if (sessionId) {
        await db.runAsync(`UPDATE sessions SET status = ?, summary = ? WHERE id = ?`, ["review_failed", message, sessionId]).catch(
          () => {}
        );
      }
    } finally {
      setIsSubmitting(false);
    }
  }

  useEffect(() => {
    if (!isRecordingQuestion || !recorderRunningRef.current || stopInFlightRef.current) {
      return;
    }

    const durationMs = recorderState.durationMillis ?? 0;
    const metering = typeof recorderState.metering === "number" ? recorderState.metering : null;
    const now = Date.now();
    const hasSpeechNow = metering != null && metering > AUTO_STOP_SPEECH_THRESHOLD_DB;

    if (durationMs >= MAX_ANSWER_RECORDING_SECONDS * 1000 - 250) {
      void stopQuestionRecording({ processingStatus: "Max listen time reached. Understanding the question..." });
      return;
    }

    if (!speechDetectedRef.current && hasSpeechNow) {
      speechDetectedRef.current = true;
      silenceStartedAtMsRef.current = null;
      setStatus("Listening...");
      return;
    }

    if (!speechDetectedRef.current || durationMs < AUTO_STOP_MIN_QUESTION_MS) {
      return;
    }

    if (hasSpeechNow) {
      silenceStartedAtMsRef.current = null;
      return;
    }

    if (silenceStartedAtMsRef.current == null) {
      silenceStartedAtMsRef.current = now;
      setStatus("Question ended. Thinking...");
      return;
    }

    if (now - silenceStartedAtMsRef.current >= AUTO_STOP_SILENCE_MS) {
      void stopQuestionRecording({ processingStatus: "Understanding the question..." });
    }
  }, [isRecordingQuestion, recorderState.durationMillis, recorderState.metering]);

  const actionDisabled = isPreparing || isAnswering;
  const preparationPercent =
    preparationProgress != null ? Math.max(0, Math.min(100, Math.round(preparationProgress * 100))) : null;

  return (
    <View style={styles.screen}>
      <ScrollView contentContainerStyle={styles.shell} showsVerticalScrollIndicator={false}>
        <View style={styles.heroCard}>
          <Text style={styles.eyebrow}>ANSWERING MODE</Text>
          <Text style={styles.title}>Fast private replies.</Text>
          <Text style={styles.body}>
            Tap once. JARVIS listens, detects when the question is over, identifies the speaker, reasons with local memory, and speaks a fast reply into the primary user's earphones.
          </Text>
          <View style={styles.statusCard}>
            <Text style={styles.statusLabel}>Status</Text>
            <Text style={styles.statusValue}>{isPreparing ? preparationStatus : status}</Text>
            {isPreparing && preparationPercent != null ? (
              <>
                <View style={styles.progressTrack}>
                  <View style={[styles.progressFill, { width: `${preparationPercent}%` }]} />
                </View>
                <Text style={styles.progressValue}>{preparationPercent}%</Text>
              </>
            ) : null}
          </View>
        </View>

        {workflowStage === "live" ? (
          <>
            <View style={styles.panel}>
              <Text style={styles.panelTitle}>Reply mode</Text>
              <View style={styles.modeRow}>
                {ANSWER_MODES.map((mode) => (
                  <Pressable
                    key={mode.key}
                    style={[styles.modePill, responseMode === mode.key && styles.modePillActive]}
                    onPress={() => setResponseMode(mode.key)}
                    disabled={isRecordingQuestion || isAnswering || isSubmitting}
                  >
                    <Text style={[styles.modePillLabel, responseMode === mode.key && styles.modePillLabelActive]}>
                      {mode.label}
                    </Text>
                  </Pressable>
                ))}
              </View>
              <Text style={styles.panelHint}>
                {responseMode === "rizz"
                  ? "Bold, smooth comebacks with more edge."
                  : responseMode === "joke"
                    ? "Playful, sarcastic, self-aware humor."
                    : responseMode === "roast"
                      ? "Brutal comeback energy for roasting a friend back."
                    : "Balanced, natural replies for everyday use."}
              </Text>
            </View>

            <View style={styles.panel}>
              <Text style={styles.panelTitle}>Detected speaker</Text>
              <Text style={styles.panelBody}>{detectedSpeakerLabel}</Text>
            </View>

            <View style={styles.panel}>
              <Text style={styles.panelTitle}>Question</Text>
              <Text style={styles.panelBody}>
                {latestTranscript || "Record a short question and the transcript will appear here."}
              </Text>
              {isRecordingQuestion ? (
                <Text style={styles.panelHint}>
                  JARVIS will stop automatically after a short silence or after 5 minutes.
                </Text>
              ) : null}
            </View>

            <View style={styles.panel}>
              <Text style={styles.panelTitle}>Suggested reply</Text>
              <Text style={styles.panelBody}>
                {latestAnswer || "Gemma's spoken answer will appear here after each question."}
              </Text>
            </View>

            <View style={styles.panel}>
              <Text style={styles.panelTitle}>Transcript log</Text>
              {sessionTurns.length > 0 ? (
                sessionTurns.map((turn) => (
                  <View key={turn.id} style={styles.turnCard}>
                    <Text style={styles.turnSpeaker}>
                      {(turn.matchedPersonName?.trim() || `Speaker ${turn.speakerBucketKey.replace("bucket_", "")}`) +
                        (turn.detected ? " (detected)" : "")}
                    </Text>
                    <Text style={styles.turnText}>{turn.transcript}</Text>
                  </View>
                ))
              ) : (
                <Text style={styles.panelBody}>Each answered question will be added here for later review and saving.</Text>
              )}
            </View>

            <Pressable
              style={[
                styles.recordButton,
                isRecordingQuestion && styles.recordButtonActive,
                actionDisabled && !isRecordingQuestion && styles.recordButtonDisabled,
              ]}
              disabled={actionDisabled && !isRecordingQuestion}
              onPress={() => {
                void (isRecordingQuestion ? stopQuestionRecording() : startQuestionRecording());
              }}
            >
              <Text style={styles.recordButtonLabel}>
                {isRecordingQuestion ? "Finish now" : isAnswering ? "Answering..." : "Start listening"}
              </Text>
            </Pressable>

            {sessionTurns.length > 0 ? (
              <Pressable
                style={[styles.secondaryActionButton, isSubmitting && styles.recordButtonDisabled]}
                onPress={() => {
                  void requestReview();
                }}
                disabled={isSubmitting}
              >
                <Text style={styles.secondaryActionLabel}>Review and save transcript</Text>
              </Pressable>
            ) : null}
          </>
        ) : (
          <>
            <View style={styles.panel}>
              <Text style={styles.panelTitle}>Speaker names</Text>
              {Object.values(speakerBuckets)
                .filter((bucket) => bucket.key !== AGENT_TURN_BUCKET_KEY)
                .map((bucket) => (
                <View key={bucket.key} style={styles.inputCard}>
                  <Text style={styles.inputLabel}>{bucket.detected ? "Detected speaker" : "Name this speaker"}</Text>
                  <TextInput
                    value={bucketNameInputs[bucket.key] ?? buildBucketLabel(bucket)}
                    onChangeText={(value) =>
                      setBucketNameInputs((current) => ({
                        ...current,
                        [bucket.key]: value,
                      }))
                    }
                    placeholder="Enter the person's name"
                    placeholderTextColor="#64748B"
                    style={styles.textInput}
                  />
                </View>
              ))}
            </View>

            <View style={styles.panel}>
              <Text style={styles.panelTitle}>Review transcript</Text>
              {sessionTurns.map((turn) => (
                <View key={turn.id} style={styles.inputCard}>
                  <Text style={styles.inputLabel}>
                    {turn.speakerBucketKey === AGENT_TURN_BUCKET_KEY
                      ? AGENT_TURN_LABEL
                      : (bucketNameInputs[turn.speakerBucketKey] ?? turn.matchedPersonName ?? turn.speakerBucketKey).trim()}
                  </Text>
                  <TextInput
                    multiline
                    value={turnTextInputs[turn.id] ?? turn.transcript}
                    onChangeText={(value) =>
                      setTurnTextInputs((current) => ({
                        ...current,
                        [turn.id]: value,
                      }))
                    }
                    placeholder="Edit this line if needed"
                    placeholderTextColor="#64748B"
                    style={[styles.textInput, styles.textArea]}
                  />
                </View>
              ))}
            </View>

            <Pressable
              style={[styles.recordButton, (isSubmitting || isPreparing) && styles.recordButtonDisabled]}
              disabled={isSubmitting || isPreparing}
              onPress={() => {
                void submitReviewedSession();
              }}
            >
              <Text style={styles.recordButtonLabel}>{isSubmitting ? "Saving..." : "Save to memory"}</Text>
            </Pressable>

            <Pressable
              style={[styles.secondaryActionButton, isSubmitting && styles.recordButtonDisabled]}
              disabled={isSubmitting}
              onPress={() => {
                reviewRequestedRef.current = false;
                setWorkflowStage("live");
                setStatus("Review paused. Start listening whenever you're ready.");
              }}
            >
              <Text style={styles.secondaryActionLabel}>Back to answering</Text>
            </Pressable>
          </>
        )}

        <Pressable style={styles.backLink} onPress={() => void handleBackPress()}>
          <Text style={styles.backLinkLabel}>Back to menu</Text>
        </Pressable>
      </ScrollView>
    </View>
  );
}

const styles = StyleSheet.create({
  screen: {
    flex: 1,
  },
  shell: {
    paddingHorizontal: 24,
    paddingTop: 118,
    paddingBottom: 120,
    gap: 18,
  },
  heroCard: {
    borderRadius: 28,
    backgroundColor: "rgba(9, 25, 39, 0.96)",
    borderWidth: 1,
    borderColor: "#204463",
    padding: 22,
    gap: 12,
  },
  eyebrow: {
    color: "#7DD3FC",
    fontSize: 11,
    fontWeight: "800",
    letterSpacing: 1.8,
    textTransform: "uppercase",
  },
  title: {
    color: "#F8FAFC",
    fontSize: 30,
    fontWeight: "800",
    lineHeight: 36,
  },
  body: {
    color: "#CBD5E1",
    fontSize: 15,
    lineHeight: 23,
  },
  statusCard: {
    borderRadius: 18,
    backgroundColor: "#0A1624",
    borderWidth: 1,
    borderColor: "#1C3147",
    padding: 14,
    gap: 6,
  },
  statusLabel: {
    color: "#67E8F9",
    fontSize: 12,
    fontWeight: "800",
    letterSpacing: 1.2,
    textTransform: "uppercase",
  },
  statusValue: {
    color: "#E2E8F0",
    fontSize: 14,
    lineHeight: 21,
  },
  progressTrack: {
    height: 10,
    borderRadius: 999,
    backgroundColor: "#102235",
    borderWidth: 1,
    borderColor: "#1C3147",
    overflow: "hidden",
    marginTop: 2,
  },
  progressFill: {
    height: "100%",
    borderRadius: 999,
    backgroundColor: "#38BDF8",
  },
  progressValue: {
    color: "#CFFAFE",
    fontSize: 12,
    fontWeight: "800",
  },
  panel: {
    borderRadius: 24,
    backgroundColor: "rgba(10, 24, 40, 0.96)",
    borderWidth: 1,
    borderColor: "#1E3A56",
    padding: 18,
    gap: 10,
  },
  panelTitle: {
    color: "#F8FAFC",
    fontSize: 20,
    fontWeight: "800",
  },
  panelBody: {
    color: "#CBD5E1",
    fontSize: 14,
    lineHeight: 22,
  },
  panelHint: {
    color: "#7DD3FC",
    fontSize: 12,
    lineHeight: 18,
  },
  modeRow: {
    flexDirection: "row",
    flexWrap: "wrap",
    gap: 10,
  },
  modePill: {
    borderRadius: 999,
    paddingHorizontal: 16,
    paddingVertical: 10,
    backgroundColor: "#0A1624",
    borderWidth: 1,
    borderColor: "#23405D",
  },
  modePillActive: {
    backgroundColor: "#38BDF8",
    borderColor: "#38BDF8",
  },
  modePillLabel: {
    color: "#CFFAFE",
    fontSize: 14,
    fontWeight: "800",
  },
  modePillLabelActive: {
    color: "#082F49",
  },
  turnCard: {
    borderRadius: 16,
    backgroundColor: "#0A1624",
    borderWidth: 1,
    borderColor: "#1C3147",
    padding: 14,
    gap: 6,
  },
  turnSpeaker: {
    color: "#7DD3FC",
    fontSize: 13,
    fontWeight: "800",
    textTransform: "uppercase",
    letterSpacing: 1,
  },
  turnText: {
    color: "#E2E8F0",
    fontSize: 14,
    lineHeight: 21,
  },
  inputCard: {
    borderRadius: 18,
    backgroundColor: "#0A1624",
    borderWidth: 1,
    borderColor: "#1C3147",
    padding: 14,
    gap: 10,
  },
  inputLabel: {
    color: "#CFFAFE",
    fontSize: 12,
    fontWeight: "800",
    letterSpacing: 1.1,
    textTransform: "uppercase",
  },
  textInput: {
    borderRadius: 16,
    backgroundColor: "#07111A",
    borderWidth: 1,
    borderColor: "#23405D",
    paddingHorizontal: 14,
    paddingVertical: 12,
    color: "#F8FAFC",
    fontSize: 15,
  },
  textArea: {
    minHeight: 110,
    textAlignVertical: "top",
  },
  recordButton: {
    width: "100%",
    borderRadius: 999,
    backgroundColor: "#38BDF8",
    paddingVertical: 18,
    alignItems: "center",
  },
  secondaryActionButton: {
    width: "100%",
    borderRadius: 999,
    borderWidth: 1,
    borderColor: "#23405D",
    backgroundColor: "#0A1624",
    paddingVertical: 16,
    alignItems: "center",
  },
  secondaryActionLabel: {
    color: "#CFFAFE",
    fontSize: 15,
    fontWeight: "800",
  },
  recordButtonActive: {
    backgroundColor: "#F97316",
  },
  recordButtonDisabled: {
    opacity: 0.7,
  },
  recordButtonLabel: {
    color: "#082F49",
    fontSize: 16,
    fontWeight: "900",
  },
  backLink: {
    alignSelf: "center",
    paddingVertical: 10,
    paddingHorizontal: 14,
  },
  backLinkLabel: {
    color: "#7DD3FC",
    fontSize: 14,
    fontWeight: "800",
  },
});
