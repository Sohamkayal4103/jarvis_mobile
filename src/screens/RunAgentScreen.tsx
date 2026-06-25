import { CactusAudio, CactusLM, CactusSTT } from "cactus-react-native";
import {
  AudioQuality,
  IOSOutputFormat,
  RecordingPresets,
  requestRecordingPermissionsAsync,
  setAudioModeAsync,
  useAudioRecorder,
} from "expo-audio";
import { File as PickedFile } from "expo-file-system";
import * as FileSystem from "expo-file-system/legacy";
import * as SQLite from "expo-sqlite";
import { useCallback, useEffect, useRef, useState } from "react";
import { Platform, Pressable, ScrollView, StyleSheet, Switch, Text, TextInput, View } from "react-native";
import { parsePcm16Mono16kWav, writePcm16Mono16kWav } from "../lib/audioPcm";
import { splitImportedAudioIntoReplayChunks, transcodeAudioToMono16kWav } from "../lib/audioTranscode";
import {
  type AgentSessionTurn,
  type AgentSpeakerBucket,
  type KnownSpeakerProfile,
  RUN_AGENT_ARCHIVE_DIR,
  RUN_AGENT_CHUNK_SECONDS,
  RUN_AGENT_CHUNK_DIR,
  RUN_AGENT_DIARIZATION_MODEL,
  RUN_AGENT_DIARIZATION_MODEL_DOWNLOAD_ID,
  RUN_AGENT_DIARIZATION_MODEL_LABEL,
  RUN_AGENT_IMPORTED_DIR,
  RUN_AGENT_MAX_SECONDS,
  RUN_AGENT_STT_MODEL,
  RUN_AGENT_STT_MODEL_DOWNLOAD_ID,
  RUN_AGENT_STT_MODEL_LABEL,
  RUN_AGENT_STT_OPTIONS,
  averageEmbeddings,
  buildGemmaAnalysisMessages,
  buildTranscriptSheet,
  cosineSimilarity,
  ensureRunAgentTables,
  provisionDownloadedGemmaRuntime,
  summarizeDiarization,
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

type RunAgentScreenProps = {
  db: SQLite.SQLiteDatabase | null;
  dbReady: boolean;
  gemmaZipUri: string | null;
  primaryVoiceRecord: PrimaryVoiceRecord | null;
  onBack: () => void;
  onComplete: (successMessage?: string) => void;
  registerBackHandler: (handler: (() => void) | null) => void;
};

type WorkflowStage = "capture" | "review" | "identify";

type PersonRow = {
  id: string;
  display_name: string;
  summary: string | null;
  is_primary_user: number;
};

type SpeakerProfileJoinRow = {
  person_id: string;
  display_name: string;
  embedding_json: string;
  is_primary_user: number;
};

type ReplaySourceSessionRow = {
  session_id: string;
  started_at: string;
};

type ReplaySourceChunkRow = {
  chunk_index: number;
  relative_start_ms: number;
  audio_uri: string | null;
};

type ReplayChunkSource = {
  chunkIndex: number;
  relativeStartMs: number;
  audioUri: string;
};

type ReplaySource = {
  sessionId: string;
  startedAt: string;
  chunks: ReplayChunkSource[];
};

type ImportedTestAudio = {
  uri: string;
  name: string;
  mode: "chunked_wav" | "needs_native_chunking";
  chunkCount: number | null;
};

const RUN_AGENT_RECORDING_OPTIONS = {
  ...RecordingPresets.HIGH_QUALITY,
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

const KNOWN_PROFILE_THRESHOLD = 0.74;
const SESSION_BUCKET_THRESHOLD = 0.7;
const MAX_CHARACTERS = 25;

function buildBucketLabel(bucket: AgentSpeakerBucket): string {
  return bucket.matchedPersonName?.trim() || bucket.displayName;
}

export default function RunAgentScreen({
  db,
  dbReady,
  gemmaZipUri,
  primaryVoiceRecord,
  onBack,
  onComplete,
  registerBackHandler,
}: RunAgentScreenProps) {
  const [isPreparing, setIsPreparing] = useState(true);
  const [preparationStatus, setPreparationStatus] = useState("Preparing local conversation tools...");
  const [preparationProgress, setPreparationProgress] = useState<number | null>(null);
  const [preparationModelName, setPreparationModelName] = useState<string | null>(null);
  const [workflowStage, setWorkflowStage] = useState<WorkflowStage>("capture");
  const [sessionStatus, setSessionStatus] = useState("Preparing the local agent workspace...");
  const [isRecordingSession, setIsRecordingSession] = useState(false);
  const [isWaitingForProcessing, setIsWaitingForProcessing] = useState(false);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [currentSessionId, setCurrentSessionId] = useState<string | null>(null);
  const [knownProfiles, setKnownProfiles] = useState<KnownSpeakerProfile[]>([]);
  const [speakerBuckets, setSpeakerBuckets] = useState<Record<string, AgentSpeakerBucket>>({});
  const [sessionTurns, setSessionTurns] = useState<AgentSessionTurn[]>([]);
  const [bucketNameInputs, setBucketNameInputs] = useState<Record<string, string>>({});
  const [turnTextInputs, setTurnTextInputs] = useState<Record<string, string>>({});
  const [isTestMode, setIsTestMode] = useState(false);
  const [latestReplaySource, setLatestReplaySource] = useState<ReplaySource | null>(null);
  const [selectedImportedTestAudio, setSelectedImportedTestAudio] = useState<ImportedTestAudio | null>(null);
  const [isPickingTestAudio, setIsPickingTestAudio] = useState(false);

  const sessionRecorder = useAudioRecorder(RUN_AGENT_RECORDING_OPTIONS);

  const knownProfilesRef = useRef<KnownSpeakerProfile[]>([]);
  const speakerBucketsRef = useRef<Record<string, AgentSpeakerBucket>>({});
  const sessionTurnsRef = useRef<AgentSessionTurn[]>([]);
  const processingChainRef = useRef<Promise<void>>(Promise.resolve());
  const chunkTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const maxTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const chunkTransitionPromiseRef = useRef<Promise<void> | null>(null);
  const stopRequestedRef = useRef(false);
  const sessionStartAtRef = useRef(0);
  const chunkStartAtRef = useRef(0);
  const chunkIndexRef = useRef(0);
  const sessionIdRef = useRef<string | null>(null);
  const recorderPreparedRef = useRef(false);
  const recorderRunningRef = useRef(false);
  const backPressHandlerRef = useRef<() => Promise<void>>(async () => {});

  const sttRef = useRef<CactusSTT | null>(null);
  const diarizationRef = useRef<CactusAudio | null>(null);
  const speakerMatcherRef = useRef<CactusAudio | null>(null);

  if (!sttRef.current) {
    sttRef.current = new CactusSTT({
      model: RUN_AGENT_STT_MODEL,
      options: { quantization: "int8", pro: false },
    });
  }

  if (!diarizationRef.current) {
    diarizationRef.current = new CactusAudio({
      model: RUN_AGENT_DIARIZATION_MODEL,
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

  useEffect(() => {
    let cancelled = false;

    const updatePreparation = (
      status: string,
      progress?: number | null,
      modelName?: string | null
    ) => {
      if (cancelled) {
        return;
      }

      setPreparationStatus(status);
      setPreparationProgress(progress ?? null);
      setPreparationModelName(modelName ?? null);
    };

    const prepare = async () => {
      if (!dbReady || !db) {
        return;
      }

      try {
        setIsPreparing(true);
        updatePreparation("Preparing the local database...", 0.04);
        await ensureRunAgentTables(db);
        await FileSystem.makeDirectoryAsync(RUN_AGENT_ARCHIVE_DIR, { intermediates: true });
        await FileSystem.makeDirectoryAsync(RUN_AGENT_IMPORTED_DIR, { intermediates: true });
        await syncPrimaryUserProfile(db, primaryVoiceRecord);
        const loadedProfiles = await loadKnownProfiles(db);
        const replaySource = await loadLatestReplaySource(db);
        if (!cancelled) {
          setKnownProfiles(loadedProfiles);
          setLatestReplaySource(replaySource);
        }

        if (Platform.OS !== "ios") {
          if (!cancelled) {
            updatePreparation("Run Agent currently expects the iPhone WAV recording path.", null, null);
          }
          return;
        }

        updatePreparation(
          `Downloading the local transcription model (${RUN_AGENT_STT_MODEL_LABEL})...`,
          0.08,
          RUN_AGENT_STT_MODEL_DOWNLOAD_ID
        );
        await sttRef.current?.download({
          onProgress: (progress) => {
            updatePreparation(
              `Downloading the local transcription model (${RUN_AGENT_STT_MODEL_LABEL})...`,
              0.08 + progress * 0.46,
              RUN_AGENT_STT_MODEL_DOWNLOAD_ID
            );
          },
        });
        updatePreparation(
          `Downloading the local diarization model (${RUN_AGENT_DIARIZATION_MODEL_LABEL})...`,
          0.56,
          RUN_AGENT_DIARIZATION_MODEL_DOWNLOAD_ID
        );
        await diarizationRef.current?.download({
          onProgress: (progress) => {
            updatePreparation(
              `Downloading the local diarization model (${RUN_AGENT_DIARIZATION_MODEL_LABEL})...`,
              0.56 + progress * 0.24,
              RUN_AGENT_DIARIZATION_MODEL_DOWNLOAD_ID
            );
          },
        });
        updatePreparation("Provisioning the bundled speaker matcher...", 0.82, BUNDLED_SPEAKER_MODEL_LABEL);
        const provisionedSpeakerModel = await provisionBundledSpeakerModel((progress) => {
          updatePreparation(
            "Provisioning the bundled speaker matcher...",
            0.82 + progress * 0.14,
            BUNDLED_SPEAKER_MODEL_LABEL
          );
        });
        speakerMatcherRef.current = new CactusAudio({
          model: provisionedSpeakerModel.modelPath,
          options: { quantization: "int4", pro: false },
        });

        if (!cancelled) {
          updatePreparation("Run Agent is ready.", 1, RUN_AGENT_STT_MODEL_DOWNLOAD_ID);
          setSessionStatus("Start a recording whenever you want JARVIS to capture the conversation.");
        }
      } catch (error) {
        if (!cancelled) {
          const message = error instanceof Error ? error.message : "Could not prepare the Run Agent workflow.";
          updatePreparation(message, null, preparationModelName);
          setSessionStatus(message);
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
      clearTimers();
      if (recorderPreparedRef.current || recorderRunningRef.current) {
        recorderPreparedRef.current = false;
        recorderRunningRef.current = false;
        void sessionRecorder.stop().catch(() => {});
      }
      void setAudioModeAsync({
        playsInSilentMode: true,
        allowsRecording: false,
      }).catch(() => {});
      void sttRef.current?.destroy().catch(() => {});
      void diarizationRef.current?.destroy().catch(() => {});
      void speakerMatcherRef.current?.destroy().catch(() => {});
    };
  }, [db, dbReady, primaryVoiceRecord?.displayName, primaryVoiceRecord?.embedding]);

  function clearTimers() {
    if (chunkTimerRef.current) {
      clearTimeout(chunkTimerRef.current);
      chunkTimerRef.current = null;
    }
    if (maxTimerRef.current) {
      clearTimeout(maxTimerRef.current);
      maxTimerRef.current = null;
    }
  }

  function getPreparationBlockReason(): string {
    if (isPreparing) {
      return preparationStatus;
    }

    if (!speakerMatcherRef.current) {
      return preparationStatus || "The local conversation tools are not ready yet.";
    }

    return "The local conversation tools are still preparing.";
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
      [
        sessionId,
        startedAt,
        null,
        "recording",
        "live",
        null,
        null,
        "",
        null,
        null,
      ]
    );
  }

  async function createReplaySessionRecord(sessionId: string, sourceSessionId: string): Promise<void> {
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
      [
        sessionId,
        startedAt,
        null,
        "recording",
        "replay",
        sourceSessionId,
        null,
        "",
        null,
        null,
      ]
    );
  }

  async function createImportedSessionRecord(sessionId: string, sourceLabel: string): Promise<void> {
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
      [
        sessionId,
        startedAt,
        null,
        "recording",
        "imported",
        sourceLabel,
        null,
        "",
        null,
        null,
      ]
    );
  }

  async function updateSessionSheet(sessionId: string, turns: AgentSessionTurn[]): Promise<void> {
    if (!db) {
      return;
    }

    await db.runAsync(
      `UPDATE sessions SET transcript_sheet = ? WHERE id = ?`,
      [buildTranscriptSheet(turns), sessionId]
    );
  }

  async function loadLatestReplaySource(database: SQLite.SQLiteDatabase): Promise<ReplaySource | null> {
    const latestSession = await database.getFirstAsync<ReplaySourceSessionRow>(
      `
        SELECT sessions.id AS session_id, sessions.started_at
        FROM sessions
        JOIN session_chunks ON session_chunks.session_id = sessions.id
        WHERE session_chunks.audio_uri IS NOT NULL AND session_chunks.audio_uri != ''
        ORDER BY sessions.started_at DESC
        LIMIT 1
      `
    );

    if (!latestSession) {
      return null;
    }

    const chunkRows = await database.getAllAsync<ReplaySourceChunkRow>(
      `
        SELECT chunk_index, relative_start_ms, audio_uri
        FROM session_chunks
        WHERE session_id = ? AND audio_uri IS NOT NULL AND audio_uri != ''
        ORDER BY chunk_index ASC
      `,
      [latestSession.session_id]
    );

    const chunks: ReplayChunkSource[] = [];
    for (const row of chunkRows) {
      if (!row.audio_uri) {
        continue;
      }

      try {
        const info = await FileSystem.getInfoAsync(row.audio_uri);
        if (info.exists) {
          chunks.push({
            chunkIndex: row.chunk_index,
            relativeStartMs: row.relative_start_ms,
            audioUri: row.audio_uri,
          });
        }
      } catch {
        // Skip stale archived chunks.
      }
    }

    if (chunks.length === 0) {
      return null;
    }

    return {
      sessionId: latestSession.session_id,
      startedAt: latestSession.started_at,
      chunks,
    };
  }

  function resetDraftSessionState(sessionId: string) {
    setWorkflowStage("capture");
    setBucketNameInputs({});
    setTurnTextInputs({});
    setSpeakerBuckets({});
    setSessionTurns([]);
    speakerBucketsRef.current = {};
    sessionTurnsRef.current = [];
    setCurrentSessionId(sessionId);
    sessionIdRef.current = sessionId;
    stopRequestedRef.current = false;
    chunkIndexRef.current = 0;
    recorderPreparedRef.current = false;
    recorderRunningRef.current = false;
    processingChainRef.current = Promise.resolve();
    sessionStartAtRef.current = Date.now();
  }

  async function startSessionRecording(): Promise<void> {
    if (!dbReady || !db) {
      setSessionStatus("The local database is still loading.");
      return;
    }

    if (Platform.OS !== "ios") {
      setSessionStatus("Run Agent currently expects the iPhone WAV recording path.");
      return;
    }

    if (isPreparing || !speakerMatcherRef.current) {
      setSessionStatus(getPreparationBlockReason());
      return;
    }

    try {
      const permission = await requestRecordingPermissionsAsync();
      if (!permission.granted) {
        setSessionStatus("Microphone permission denied.");
        return;
      }

      const sessionId = `session_${Date.now()}`;
      resetDraftSessionState(sessionId);
      await createSessionRecord(sessionId);

      await setAudioModeAsync({
        playsInSilentMode: true,
        allowsRecording: true,
      });

      setSessionStatus(
        `Recording the conversation. JARVIS is sending rolling ${RUN_AGENT_CHUNK_SECONDS}-second WAV chunks to ${RUN_AGENT_STT_MODEL_LABEL} while diarization and speaker matching run locally.`
      );
      setIsRecordingSession(true);
      setIsWaitingForProcessing(false);
      await beginNextChunk();

      maxTimerRef.current = setTimeout(() => {
        void stopSessionRecording("Recording finished. The session reached the current automatic capture window.");
      }, RUN_AGENT_MAX_SECONDS * 1000);
    } catch (error) {
      const message = error instanceof Error ? error.message : "Could not start the Run Agent recording.";
      setSessionStatus(message);
      setIsRecordingSession(false);
    }
  }

  async function startReplaySession(): Promise<void> {
    if (!dbReady || !db) {
      setSessionStatus("The local database is still loading.");
      return;
    }

    if (isPreparing || !speakerMatcherRef.current) {
      setSessionStatus(getPreparationBlockReason());
      return;
    }

    if (!latestReplaySource) {
      setSessionStatus("There is no saved recording to reuse yet. Record one live session first.");
      return;
    }

    const sessionId = `session_${Date.now()}`;
    resetDraftSessionState(sessionId);
    setIsRecordingSession(false);
    setIsWaitingForProcessing(true);
    setSessionStatus("Using the last saved recording for a local replay run.");

    try {
      await createReplaySessionRecord(sessionId, latestReplaySource.sessionId);

      for (const [index, chunk] of latestReplaySource.chunks.entries()) {
        setSessionStatus(
          `Replaying saved recording chunk ${index + 1} of ${latestReplaySource.chunks.length}...`
        );
        await processChunk(chunk.audioUri, chunk.chunkIndex, chunk.relativeStartMs, {
          deleteAfterProcessing: false,
          archivedAudioUri: chunk.audioUri,
        });
      }

      await db.runAsync(
        `UPDATE sessions SET ended_at = ?, status = ? WHERE id = ?`,
        [new Date().toISOString(), sessionTurnsRef.current.length > 0 ? "review" : "empty", sessionId]
      );

      if (sessionTurnsRef.current.length === 0) {
        setSessionStatus("The saved recording did not produce any transcript lines.");
        return;
      }

      setSessionStatus("Review the transcript and confirm the detected people.");
      setWorkflowStage("review");
    } catch (error) {
      const message = error instanceof Error ? error.message : "Could not process the saved recording.";
      setSessionStatus(message);
    } finally {
      setIsWaitingForProcessing(false);
    }
  }

  async function pickImportedTestAudio(): Promise<void> {
    if (isPickingTestAudio || isPreparing || isWaitingForProcessing || isSubmitting) {
      return;
    }

    try {
      setIsPickingTestAudio(true);
      const pickedResult = await PickedFile.pickFileAsync();
      const pickedFile = Array.isArray(pickedResult) ? pickedResult[0] : pickedResult;
      const sourceUri = (pickedFile as { uri: string }).uri;
      const pickedFileRecord = pickedFile as unknown as { name?: unknown; uri: string };
      const sourceName =
        (typeof pickedFileRecord.name === "string" ? pickedFileRecord.name : "") ||
        `imported-audio-${Date.now()}`;
      const extensionMatch = sourceName.match(/\.[A-Za-z0-9]+$/);
      const extension = extensionMatch?.[0]?.toLowerCase() ?? ".wav";
      const localUri = `${RUN_AGENT_IMPORTED_DIR}/picked-${Date.now()}${extension}`;

      await FileSystem.makeDirectoryAsync(RUN_AGENT_IMPORTED_DIR, { intermediates: true });
      await FileSystem.copyAsync({
        from: sourceUri,
        to: localUri,
      });

      let importedMode: ImportedTestAudio["mode"] = "needs_native_chunking";
      let chunkCount: number | null = null;
      try {
        const parsedAudio = await parsePcm16Mono16kWav(localUri);
        const bytesPerChunk = RUN_AGENT_CHUNK_SECONDS * 16_000 * 2;
        chunkCount = Math.max(1, Math.ceil(parsedAudio.pcmBytes.length / bytesPerChunk));
        importedMode = "chunked_wav";
      } catch {
        importedMode = "needs_native_chunking";
      }

      setSelectedImportedTestAudio({
        uri: localUri,
        name: sourceName,
        mode: importedMode,
        chunkCount,
      });
      setSessionStatus(
        importedMode === "chunked_wav"
          ? `Selected ${sourceName}. JARVIS can replay it in ${chunkCount ?? 1} rolling chunks.`
          : `Selected ${sourceName}. JARVIS will split it into native replay chunks before running the test session.`
      );
    } catch (error) {
      const message = error instanceof Error ? error.message : "Could not pick the audio file.";
      if (!/cancel/i.test(message)) {
        setSessionStatus(message);
      }
    } finally {
      setIsPickingTestAudio(false);
    }
  }

  async function buildImportedChunkFiles(sessionId: string, sourceUri: string): Promise<ReplayChunkSource[]> {
    const parsedAudio = await parsePcm16Mono16kWav(sourceUri);
    const bytesPerChunk = RUN_AGENT_CHUNK_SECONDS * 16_000 * 2;
    const chunks: ReplayChunkSource[] = [];
    const targetDir = `${RUN_AGENT_IMPORTED_DIR}/${sessionId}`;

    await FileSystem.makeDirectoryAsync(targetDir, { intermediates: true });
    for (let offset = 0; offset < parsedAudio.pcmBytes.length; offset += bytesPerChunk) {
      const chunkIndex = Math.floor(offset / bytesPerChunk);
      const chunkPcm = parsedAudio.pcmBytes.slice(offset, offset + bytesPerChunk);
      const chunkUri = `${targetDir}/chunk-${String(chunkIndex).padStart(4, "0")}.wav`;
      await writePcm16Mono16kWav(chunkUri, chunkPcm);
      const chunkInfo = await FileSystem.getInfoAsync(chunkUri);
      if (!chunkInfo.exists) {
        throw new Error(`Could not create imported replay chunk ${chunkIndex + 1}.`);
      }
      chunks.push({
        chunkIndex,
        relativeStartMs: chunkIndex * RUN_AGENT_CHUNK_SECONDS * 1000,
        audioUri: chunkUri,
      });
    }

    return chunks;
  }

  async function startImportedTestAudioSession(): Promise<void> {
    if (!dbReady || !db) {
      setSessionStatus("The local database is still loading.");
      return;
    }

    if (isPreparing || !speakerMatcherRef.current) {
      setSessionStatus(getPreparationBlockReason());
      return;
    }

    if (!selectedImportedTestAudio) {
      setSessionStatus("Pick a test audio file first.");
      return;
    }

    const sessionId = `session_${Date.now()}`;
    resetDraftSessionState(sessionId);
    setIsRecordingSession(false);
    setIsWaitingForProcessing(true);
    setSessionStatus(`Preparing ${selectedImportedTestAudio.name} for a test replay...`);

    try {
      await createImportedSessionRecord(sessionId, selectedImportedTestAudio.name);

      const importedChunks =
        selectedImportedTestAudio.mode === "chunked_wav"
          ? await buildImportedChunkFiles(sessionId, selectedImportedTestAudio.uri)
          : (
              await splitImportedAudioIntoReplayChunks(
                selectedImportedTestAudio.uri,
                `${RUN_AGENT_IMPORTED_DIR}/${sessionId}`,
                RUN_AGENT_CHUNK_SECONDS
              )
            ).map((chunk, index) => ({
              chunkIndex: index,
              relativeStartMs: chunk.relativeStartMs,
              audioUri: chunk.uri,
            }));

      for (const [index, chunk] of importedChunks.entries()) {
        setSessionStatus(
          `Streaming ${selectedImportedTestAudio.name}: chunk ${index + 1} of ${importedChunks.length}...`
        );
        await processChunk(chunk.audioUri, chunk.chunkIndex, chunk.relativeStartMs, {
          deleteAfterProcessing: false,
          archivedAudioUri: chunk.audioUri,
        });
      }

      await db.runAsync(
        `UPDATE sessions SET ended_at = ?, status = ? WHERE id = ?`,
        [new Date().toISOString(), sessionTurnsRef.current.length > 0 ? "review" : "empty", sessionId]
      );

      const replaySource = await loadLatestReplaySource(db);
      setLatestReplaySource(replaySource);

      if (sessionTurnsRef.current.length === 0) {
        setSessionStatus("The selected test audio did not produce any transcript lines.");
        return;
      }

      setSessionStatus("Review the transcript and confirm the detected people.");
      setWorkflowStage("review");
    } catch (error) {
      const message = error instanceof Error ? error.message : "Could not process the selected test audio.";
      setSessionStatus(message);
    } finally {
      setIsWaitingForProcessing(false);
    }
  }

  async function beginNextChunk(): Promise<void> {
    chunkStartAtRef.current = Date.now();
    await sessionRecorder.prepareToRecordAsync();
    recorderPreparedRef.current = true;
    sessionRecorder.record();
    recorderRunningRef.current = true;
    chunkTimerRef.current = setTimeout(() => {
      void finalizeCurrentChunk(true);
    }, RUN_AGENT_CHUNK_SECONDS * 1000);
  }

  async function finalizeCurrentChunk(continueRecording: boolean): Promise<void> {
    if (chunkTransitionPromiseRef.current) {
      await chunkTransitionPromiseRef.current;
      return;
    }

    chunkTransitionPromiseRef.current = (async () => {
      clearTimers();

      const chunkIndex = chunkIndexRef.current;
      const relativeStartMs = Math.max(0, chunkStartAtRef.current - sessionStartAtRef.current);

      let chunkUri: string | null = null;
      if (recorderPreparedRef.current || recorderRunningRef.current) {
        try {
          await sessionRecorder.stop();
        } catch (error) {
          const message = error instanceof Error ? error.message : "Could not close the current chunk.";
          setSessionStatus(message);
        } finally {
          recorderPreparedRef.current = false;
          recorderRunningRef.current = false;
        }

        try {
          chunkUri = sessionRecorder.uri ?? null;
        } catch {
          chunkUri = null;
        }
      }

      if (chunkUri) {
        const sessionId = sessionIdRef.current;
        if (sessionId) {
          const snapshotDir = `${RUN_AGENT_CHUNK_DIR}/${sessionId}`;
          const snapshotUri = `${snapshotDir}/raw-${String(chunkIndex).padStart(4, "0")}.wav`;
          try {
            await FileSystem.makeDirectoryAsync(snapshotDir, { intermediates: true });
            await FileSystem.copyAsync({ from: chunkUri, to: snapshotUri });
            const rawInfo = await FileSystem.getInfoAsync(snapshotUri);
            console.log(`[RunAgent] chunk ${chunkIndex} snapshot bytes:`, rawInfo.exists ? rawInfo.size : "missing");
            queueChunkProcessing(snapshotUri, chunkIndex, relativeStartMs);
          } catch (error) {
            const message = error instanceof Error ? error.message : "Could not copy chunk for processing.";
            setSessionStatus(message);
          }
        }
      }

      if (continueRecording && !stopRequestedRef.current) {
        chunkIndexRef.current += 1;
        await beginNextChunk();
      }
    })().finally(() => {
      chunkTransitionPromiseRef.current = null;
    });

    await chunkTransitionPromiseRef.current;
  }

  function queueChunkProcessing(chunkUri: string, chunkIndex: number, relativeStartMs: number) {
    processingChainRef.current = processingChainRef.current
      .then(async () => {
        await processChunk(chunkUri, chunkIndex, relativeStartMs);
      })
      .catch((error) => {
        const message = error instanceof Error ? error.message : "Chunk processing failed.";
        setSessionStatus(message);
      });
  }

  async function archiveChunkForReplay(sessionId: string, chunkIndex: number, sourceUri: string): Promise<string | null> {
    const archiveSessionDir = `${RUN_AGENT_ARCHIVE_DIR}/${sessionId}`;
    const archiveUri = `${archiveSessionDir}/chunk-${String(chunkIndex).padStart(4, "0")}.wav`;

    try {
      await FileSystem.makeDirectoryAsync(archiveSessionDir, { intermediates: true });
      await FileSystem.copyAsync({
        from: sourceUri,
        to: archiveUri,
      });
      return archiveUri;
    } catch {
      return null;
    }
  }

  async function normalizeChunkForLocalProcessing(sessionId: string, chunkIndex: number, sourceUri: string): Promise<string> {
    const normalizedDir = `${RUN_AGENT_CHUNK_DIR}/${sessionId}`;
    const normalizedUri = `${normalizedDir}/normalized-${String(chunkIndex).padStart(4, "0")}.wav`;
    await FileSystem.makeDirectoryAsync(normalizedDir, { intermediates: true });

    let parsed;
    try {
      parsed = await parsePcm16Mono16kWav(sourceUri);
    } catch {
      await transcodeAudioToMono16kWav(sourceUri, normalizedUri);
      parsed = await parsePcm16Mono16kWav(normalizedUri);
    }

    await writePcm16Mono16kWav(normalizedUri, parsed.pcmBytes);
    return normalizedUri;
  }

  async function processChunk(
    chunkUri: string,
    chunkIndex: number,
    relativeStartMs: number,
    options?: { deleteAfterProcessing?: boolean; archivedAudioUri?: string | null }
  ): Promise<void> {
    const sessionId = sessionIdRef.current;
    if (!db || !sessionId) {
      if (options?.deleteAfterProcessing ?? true) {
        await deleteFileIfPresent(chunkUri);
      }
      return;
    }

    let processingAudioUri = chunkUri;
    let normalizedAudioUri: string | null = null;

    try {
      processingAudioUri = await normalizeChunkForLocalProcessing(sessionId, chunkIndex, chunkUri);
      normalizedAudioUri = processingAudioUri !== chunkUri ? processingAudioUri : null;

      const archivedAudioUri =
        options?.archivedAudioUri ??
        (options?.deleteAfterProcessing ?? true
          ? await archiveChunkForReplay(sessionId, chunkIndex, processingAudioUri)
          : null);

      let audioInput: string | number[] = processingAudioUri;
      let durationMs = 0;
      try {
        const parsedAudio = await parsePcm16Mono16kWav(processingAudioUri);
        durationMs = parsedAudio.durationMs;
      } catch {
        const audioInfo = await FileSystem.getInfoAsync(processingAudioUri);
        durationMs = 0;
        if (!audioInfo.exists) {
          throw new Error("The selected audio file is no longer available.");
        }
      }

      const [transcriptionResult, diarizationResult, embeddingResult] = await Promise.all([
        sttRef.current!.transcribe({
          audio: audioInput,
          prompt: "",
          options: RUN_AGENT_STT_OPTIONS,
        }),
        diarizationRef.current!.diarize({
          audio: audioInput,
          options: {
            minSpeakers: 1,
            maxSpeakers: 4,
            stepMs: 500,
          },
        }),
        speakerMatcherRef.current!.embedSpeaker({
          audio: audioInput,
        }),
      ]);

      const transcriptText = transcriptionResult.response.trim();
      if (!transcriptText) {
        return;
      }

      const diarizationSummary =
        diarizationResult.success && Array.isArray(diarizationResult.scores)
          ? summarizeDiarization(diarizationResult.scores, diarizationResult.numSpeakers)
          : { dominantSpeakerIndex: 0, detectedSpeakerCount: 1 };

      const bucket = resolveBucketForChunk(
        embeddingResult.success ? embeddingResult.embedding : null,
        diarizationSummary.detectedSpeakerCount
      );

      const turn: AgentSessionTurn = {
        id: `turn_${Date.now()}_${chunkIndex}`,
        chunkIndex,
        speakerBucketKey: bucket.key,
        transcript: transcriptText,
        relativeStartMs,
        matchedPersonId: bucket.matchedPersonId,
        matchedPersonName: buildBucketLabel(bucket),
        detected: bucket.detected,
        confidence: bucket.confidence,
      };

      const nextTurns = [...sessionTurnsRef.current, turn].sort(
        (left, right) => left.relativeStartMs - right.relativeStartMs
      );
      sessionTurnsRef.current = nextTurns;
      setSessionTurns(nextTurns);
      setTurnTextInputs((current) => ({
        ...current,
        [turn.id]: turn.transcript,
      }));

      await db.runAsync(
        `
          INSERT INTO session_chunks (
            id,
            session_id,
            chunk_index,
            relative_start_ms,
            duration_ms,
            audio_uri,
            transcript_text,
            speaker_bucket_key,
            created_at
          ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        `,
        [
          `chunk_${sessionId}_${chunkIndex}`,
          sessionId,
          chunkIndex,
          relativeStartMs,
          Math.round(durationMs),
          archivedAudioUri,
          transcriptText,
          bucket.key,
          new Date().toISOString(),
        ]
      );

      await db.runAsync(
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
          chunkIndex,
          turn.speakerBucketKey,
          turn.matchedPersonName ?? turn.speakerBucketKey,
          turn.matchedPersonId,
          turn.transcript,
          turn.relativeStartMs,
          turn.confidence,
          new Date().toISOString(),
        ]
      );

      await updateSessionSheet(sessionId, nextTurns);
    } finally {
      if (options?.deleteAfterProcessing ?? true) {
        await deleteFileIfPresent(chunkUri);
        if (normalizedAudioUri && normalizedAudioUri !== chunkUri) {
          await deleteFileIfPresent(normalizedAudioUri);
        }
      }
    }
  }

  function resolveBucketForChunk(
    embedding: number[] | null,
    detectedSpeakerCount: number
  ): AgentSpeakerBucket {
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
      const existingBucket = Object.values(currentBuckets).find(
        (bucket) => bucket.matchedPersonId === matchedProfile!.personId
      );
      if (existingBucket) {
        const mergedBucket: AgentSpeakerBucket = {
          ...existingBucket,
          chunkCount: existingBucket.chunkCount + 1,
          detectedSpeakerCount: Math.max(existingBucket.detectedSpeakerCount, detectedSpeakerCount),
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
        detectedSpeakerCount,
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
        detectedSpeakerCount: Math.max(matchedBucket.detectedSpeakerCount, detectedSpeakerCount),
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
      detectedSpeakerCount,
    };
    updateBucket(createdBucket);
    return createdBucket;
  }

  function updateBucket(bucket: AgentSpeakerBucket) {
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

  async function stopSessionRecording(reason: string): Promise<void> {
    if (stopRequestedRef.current) {
      return;
    }

    stopRequestedRef.current = true;
    clearTimers();
    setIsWaitingForProcessing(true);
    setSessionStatus(reason);

    try {
      if (isRecordingSession || recorderPreparedRef.current || recorderRunningRef.current) {
        await finalizeCurrentChunk(false);
      }

      await processingChainRef.current;
      const sessionId = sessionIdRef.current;
      if (db && sessionId) {
        await db.runAsync(
          `UPDATE sessions SET ended_at = ?, status = ? WHERE id = ?`,
          [new Date().toISOString(), sessionTurnsRef.current.length > 0 ? "review" : "empty", sessionId]
        );
        const replaySource = await loadLatestReplaySource(db);
        setLatestReplaySource(replaySource);
      }

      if (sessionTurnsRef.current.length === 0) {
        setSessionStatus("No dialog was captured from that recording.");
        onBack();
        return;
      }

      setSessionStatus("Review the transcript and confirm the detected people.");
      setWorkflowStage("review");
    } catch (error) {
      const message = error instanceof Error ? error.message : "Could not finish the session.";
      setSessionStatus(message);
    } finally {
      setIsRecordingSession(false);
      setIsWaitingForProcessing(false);
      await setAudioModeAsync({
        playsInSilentMode: true,
        allowsRecording: false,
      }).catch(() => {});
    }
  }

  async function rejectWorkflow(): Promise<void> {
    const sessionId = sessionIdRef.current;
    if (db && sessionId) {
      await db.runAsync(
        `UPDATE sessions SET status = ?, review_outcome = ? WHERE id = ?`,
        ["dismissed", "rejected", sessionId]
      );
    }
    onBack();
  }

  async function continueToIdentityReview(): Promise<void> {
    const sessionId = sessionIdRef.current;
    if (db && sessionId) {
      await db.runAsync(
        `UPDATE sessions SET status = ?, review_outcome = ? WHERE id = ?`,
        ["identity_review", "accepted", sessionId]
      );
    }
    setSessionStatus("Fill in the missing names and adjust anything that needs correction.");
    setWorkflowStage("identify");
  }

  async function submitReviewedSession(): Promise<void> {
    const sessionId = sessionIdRef.current;
    console.log("[Submit] submitReviewedSession called", {
      hasDb: Boolean(db),
      sessionId,
      bucketCount: Object.keys(speakerBucketsRef.current).length,
      turnCount: sessionTurnsRef.current.length,
      gemmaZipUriPresent: Boolean(gemmaZipUri),
    });
    if (!db || !sessionId) {
      console.warn("[Submit] Aborting: missing db or sessionId", { hasDb: Boolean(db), sessionId });
      setSessionStatus("The local session record is missing.");
      return;
    }

    const unresolvedBucket = Object.values(speakerBucketsRef.current).find((bucket) => {
      const nextName = bucketNameInputs[bucket.key]?.trim() ?? "";
      return nextName.length === 0;
    });
    if (unresolvedBucket) {
      console.warn("[Submit] Aborting: unresolved bucket name", { bucketKey: unresolvedBucket.key });
      setSessionStatus("Please name every detected speaker before submitting.");
      return;
    }

    try {
      setIsSubmitting(true);
      setSessionStatus("Saving the reviewed people and transcript locally...");
      console.log("[Submit] Step 1: saving reviewed people and transcript");

      const timestamp = new Date().toISOString();
      const bucketPersonMap: Record<string, { personId: string; displayName: string }> = {};
      const currentCharacterCountRow = await db.getFirstAsync<{ count: number | null }>(
        `SELECT COUNT(*) AS count FROM people WHERE COALESCE(is_primary_user, 0) = 0`
      );
      let remainingCharacterSlots = Math.max(0, MAX_CHARACTERS - (currentCharacterCountRow?.count ?? 0));

      for (const bucket of Object.values(speakerBucketsRef.current)) {
        const chosenName = (bucketNameInputs[bucket.key] ?? buildBucketLabel(bucket)).trim();
        let person = await db.getFirstAsync<PersonRow>(
          `SELECT id, display_name, summary, is_primary_user FROM people WHERE lower(display_name) = lower(?) LIMIT 1`,
          [chosenName]
        );

        if (!person && bucket.matchedPersonId) {
          person = await db.getFirstAsync<PersonRow>(
            `SELECT id, display_name, summary, is_primary_user FROM people WHERE id = ? LIMIT 1`,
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
          }>(
            `SELECT id, embedding_json, sample_count FROM speaker_profiles WHERE person_id = ? LIMIT 1`,
            [personId]
          );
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
            const mergedEmbedding = averageEmbeddings(
              existingEmbedding,
              existingProfile.sample_count ?? 0,
              bucket.embedding
            );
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
                `session_${sessionId}_${bucket.key}`,
                JSON.stringify(bucket.embedding),
                BUNDLED_SPEAKER_MODEL_SLUG,
                1,
                timestamp,
              ]
            );
          }
        }

        bucketPersonMap[bucket.key] = {
          personId,
          displayName: chosenName,
        };
      }

      const reviewedTurns = sessionTurnsRef.current.map((turn) => {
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
          [turn.matchedPersonName ?? turn.speakerBucketKey, turn.matchedPersonId, turn.transcript, turn.confidence, turn.id]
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

      setSessionStatus("Preparing Gemma 4 for local conversation analysis...");
      console.log("[Submit] Step 2: preparing Gemma runtime", { gemmaZipUri });
      if (!gemmaZipUri) {
        console.error("[Submit] Gemma zip URI is null — onboarding download did not complete");
        throw new Error("Gemma 4 is not downloaded yet. Complete the onboarding download first.");
      }

      const gemmaModelPath = await provisionDownloadedGemmaRuntime(gemmaZipUri);
      console.log("[Submit] Gemma runtime provisioned", { gemmaModelPath });
      const gemma = new CactusLM({
        model: gemmaModelPath,
        options: { quantization: "int4", pro: false },
      });
      console.log("[Submit] CactusLM instance created");

      try {
        setSessionStatus("Loading prior memory for detected people...");
        console.log("[Submit] Step 3: loading prior memory for", Object.keys(bucketPersonMap).length, "people");
        const priorContextEntries = await Promise.all(
          Object.values(bucketPersonMap).map(async (person) => {
            const personRow = await db.getFirstAsync<{
              summary: string | null;
              conversation_count: number | null;
            }>(
              `SELECT summary, conversation_count FROM people WHERE id = ? LIMIT 1`,
              [person.personId]
            );
            const factRows = await db.getAllAsync<{ content: string }>(
              `
                SELECT content FROM person_memories
                WHERE person_id = ? AND memory_type = 'fact'
                ORDER BY created_at DESC
                LIMIT 10
              `,
              [person.personId]
            );
            const followUpRows = await db.getAllAsync<{ content: string }>(
              `
                SELECT content FROM person_memories
                WHERE person_id = ? AND memory_type = 'follow_up'
                ORDER BY created_at DESC
                LIMIT 5
              `,
              [person.personId]
            );
            const signalRows = await db.getAllAsync<{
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
              [person.personId]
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
              name: person.displayName,
              priorSummary: personRow?.summary ?? null,
              priorFacts: factRows.map((row) => row.content),
              openFollowUps: followUpRows.map((row) => row.content),
              conversationCount: personRow?.conversation_count ?? 0,
              recentSignals,
            };
          })
        );

        setSessionStatus("Analyzing the reviewed conversation with Gemma 4...");
        const gemmaMessages = buildGemmaAnalysisMessages(
          reviewedSheet,
          Object.values(bucketPersonMap).map((person) => person.displayName),
          priorContextEntries
        );
        console.log("[Submit] Step 4: calling gemma.complete", {
          messageCount: gemmaMessages.length,
          transcriptChars: reviewedSheet.length,
          priorContextPeople: priorContextEntries.length,
        });
        const gemmaStartedAt = Date.now();
        const analysisResult = await gemma.complete({
          messages: gemmaMessages,
          options: {
            maxTokens: 640,
            temperature: 0.1,
          },
        });
        console.log("[Submit] gemma.complete returned", {
          elapsedMs: Date.now() - gemmaStartedAt,
          responseChars: analysisResult.response?.length ?? 0,
          responsePreview: (analysisResult.response ?? "").slice(0, 200),
        });

        setSessionStatus("Gemma finished reasoning. Writing facts, follow-ups, and relationship signals...");
        const parsedAnalysis = tryParseAnalysisJson(analysisResult.response);
        console.log("[Submit] Step 5: parsed analysis", {
          parsed: Boolean(parsedAnalysis),
          peopleCount: parsedAnalysis?.people?.length ?? 0,
          hasSessionSummary: Boolean(parsedAnalysis?.sessionSummary),
        });
        if (parsedAnalysis?.people?.length) {
          for (const personAnalysis of parsedAnalysis.people) {
            const matchingPerson = await db.getFirstAsync<PersonRow>(
              `SELECT id, display_name, summary, is_primary_user FROM people WHERE lower(display_name) = lower(?) LIMIT 1`,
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

        setSessionStatus("Updating character profiles with new memories...");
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
        console.log("[Submit] destroying CactusLM instance");
        await gemma.destroy().catch((err) => {
          console.warn("[Submit] gemma.destroy threw (ignored)", err);
        });
      }

      setSessionStatus("Analysis complete. Taking you back to the menu...");
      console.log("[Submit] Step 6: refreshing profiles + replay source");
      const refreshedProfiles = await loadKnownProfiles(db);
      const replaySource = await loadLatestReplaySource(db);
      setKnownProfiles(refreshedProfiles);
      setLatestReplaySource(replaySource);
      console.log("[Submit] scheduling redirect to menu in 400ms");
      setTimeout(() => {
        console.log("[Submit] invoking onComplete — redirecting to menu with success banner");
        onComplete("Conversation analyzed locally. Character profiles will reflect the new memory soon.");
      }, 400);
    } catch (error) {
      const message = error instanceof Error ? error.message : "Could not submit the reviewed session.";
      console.error("[Submit] submitReviewedSession threw", {
        message,
        name: error instanceof Error ? error.name : undefined,
        stack: error instanceof Error ? error.stack : undefined,
        raw: error,
      });
      setSessionStatus(message);
      if (db && currentSessionId) {
        const failedSessionId = sessionIdRef.current;
        if (!failedSessionId) {
          return;
        }
        await db.runAsync(
          `UPDATE sessions SET status = ?, summary = ? WHERE id = ?`,
          ["review_failed", message, failedSessionId]
        );
      }
    } finally {
      console.log("[Submit] finally block — setIsSubmitting(false)");
      setIsSubmitting(false);
    }
  }

  const handleBackPress = useCallback(async (): Promise<void> => {
    if (isSubmitting || isWaitingForProcessing) {
      return;
    }

    if (isRecordingSession) {
      await stopSessionRecording("Recording finished. Returning to the menu now.");
      await rejectWorkflow();
      return;
    }

    if (currentSessionId) {
      await rejectWorkflow();
      return;
    }

    onBack();
  }, [currentSessionId, isRecordingSession, isSubmitting, isWaitingForProcessing, onBack]);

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
      // Best-effort chunk cleanup.
    }
  }

  const transcriptSheet = buildTranscriptSheet(sessionTurns);
  const captureButtonLabel = isRecordingSession
    ? "Stop recording"
    : isPreparing
      ? "Preparing models..."
      : "Start recording";
  const canUseTestMode = Boolean(latestReplaySource);
  const toolsReady = !isPreparing && !!speakerMatcherRef.current;
  const captureDisabled = !toolsReady || isWaitingForProcessing || isSubmitting;
  const replayDisabled = !toolsReady || isWaitingForProcessing || isSubmitting || !canUseTestMode;
  const importedReplayDisabled =
    !toolsReady || isWaitingForProcessing || isSubmitting || isPickingTestAudio || !selectedImportedTestAudio;
  const latestReplayLabel = latestReplaySource
    ? new Date(latestReplaySource.startedAt).toLocaleString()
    : null;
  const preparationPercent =
    preparationProgress != null ? Math.max(0, Math.min(100, Math.round(preparationProgress * 100))) : null;

  return (
    <View style={styles.screen}>
      <ScrollView contentContainerStyle={styles.shell} showsVerticalScrollIndicator={false}>
        <View style={styles.heroCard}>
          <Text style={styles.eyebrow}>RUN AGENT</Text>
          <Text style={styles.title}>
            {workflowStage === "capture"
              ? "Capture the conversation."
              : workflowStage === "review"
                ? "Review the transcript."
                : "Resolve the people and submit it."}
          </Text>
          <Text style={styles.body}>
            {workflowStage === "capture"
              ? "JARVIS records short rolling chunks, processes them locally, and keeps a single transcript sheet for the session."
              : workflowStage === "review"
                ? "Matched speakers are marked for you first. If this transcript is not worth keeping, end the workflow here."
                : "Fill in any missing speaker names, edit any lines that need correction, and then send the reviewed transcript to Gemma 4."}
          </Text>
          <View style={styles.statusCard}>
            <Text style={styles.statusLabel}>Status</Text>
            <Text style={styles.statusValue}>{isPreparing ? preparationStatus : sessionStatus}</Text>
            {isPreparing && preparationModelName ? (
              <Text style={styles.statusDetail}>Model: {preparationModelName}</Text>
            ) : null}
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

        {workflowStage === "capture" ? (
          <>
            <View style={styles.panel}>
              <View style={styles.testModeHeader}>
                <View style={styles.testModeCopy}>
                  <Text style={styles.panelTitle}>Test mode</Text>
                  <Text style={styles.panelBody}>
                    {canUseTestMode
                      ? `Reuse the latest saved conversation instead of recording a new one. Last saved: ${latestReplayLabel}.`
                      : "Record one full conversation first, then you can replay that saved recording here for testing."}
                  </Text>
                </View>
                <Switch
                  value={isTestMode}
                  onValueChange={(value) => {
                    setIsTestMode(value);
                    if (value && !canUseTestMode) {
                      setSessionStatus("No saved recording is available yet. Record one live conversation first.");
                    }
                    if (!value && !isPreparing) {
                      setSessionStatus("Start a recording whenever you want JARVIS to capture the conversation.");
                    }
                  }}
                  disabled={isRecordingSession || isWaitingForProcessing || isSubmitting}
                  trackColor={{ false: "#1E293B", true: "#60A5FA" }}
                  thumbColor={isTestMode ? "#F8FAFC" : "#CBD5E1"}
                />
              </View>
              <Text style={styles.testModeHint}>
                {isTestMode
                  ? "The main action still records live. You can also replay the last saved session or import a file from your iPhone for testing."
                  : "The main action will use the microphone and capture a fresh conversation."}
              </Text>
              {isTestMode ? (
                <>
                  <Pressable
                    style={[styles.secondaryTestButton, isPickingTestAudio && styles.captureButtonDisabled]}
                    disabled={isPickingTestAudio || isWaitingForProcessing || isSubmitting}
                    onPress={() => {
                      void pickImportedTestAudio();
                    }}
                  >
                    <Text style={styles.secondaryTestButtonLabel}>
                      {isPickingTestAudio ? "Opening file picker..." : "Pick audio file"}
                    </Text>
                  </Pressable>
                  <Text style={styles.helperText}>
                    {selectedImportedTestAudio
                      ? `${selectedImportedTestAudio.name} selected. ${
                          selectedImportedTestAudio.mode === "chunked_wav"
                            ? `It will replay in ${selectedImportedTestAudio.chunkCount ?? 1} rolling chunks.`
                            : "It will be split locally into replay chunks before analysis."
                        }`
                      : "Best results come from a 16 kHz mono WAV, but Voice Memos `.m4a` files can now be split locally into replay chunks too."}
                  </Text>
                </>
              ) : null}
            </View>

            <View style={styles.panel}>
              <Text style={styles.panelTitle}>Live transcript sheet</Text>
              <Text style={styles.panelBody}>
                {sessionTurns.length > 0
                  ? "JARVIS keeps adding reviewed chunk text into one running sheet while the recording is active."
                  : "No transcript lines yet. Start the session and the sheet will fill as chunks finish processing."}
              </Text>
              <View style={styles.transcriptCard}>
                <Text style={styles.transcriptText}>
                  {transcriptSheet || "The conversation transcript will appear here as chunks are processed."}
                </Text>
              </View>
              <View style={styles.metaRow}>
                <Text style={styles.metaText}>{sessionTurns.length} transcript lines</Text>
                <Text style={styles.metaText}>{Object.keys(speakerBuckets).length} speaker buckets</Text>
              </View>
              {isWaitingForProcessing ? (
                <Text style={styles.processingNote}>Finishing the last chunk and preparing the transcript for review...</Text>
              ) : null}
            </View>

            <View style={styles.captureFooter}>
              <Pressable
                style={[
                  styles.captureButton,
                  isRecordingSession && styles.captureButtonActive,
                  captureDisabled && styles.captureButtonDisabled,
                ]}
                disabled={captureDisabled}
                onPress={() => {
                  void (isRecordingSession
                    ? stopSessionRecording("Recording finished. Reviewing the transcript now.")
                    : startSessionRecording());
                }}
              >
                <Text style={styles.captureButtonLabel}>{captureButtonLabel}</Text>
              </Pressable>
              {isTestMode ? (
                <>
                  <Pressable
                    style={[styles.replayButton, replayDisabled && styles.captureButtonDisabled]}
                    disabled={replayDisabled}
                    onPress={() => {
                      void startReplaySession();
                    }}
                  >
                    <Text style={styles.replayButtonLabel}>Use last recording</Text>
                  </Pressable>
                  <Pressable
                    style={[styles.secondaryTestButton, importedReplayDisabled && styles.captureButtonDisabled]}
                    disabled={importedReplayDisabled}
                    onPress={() => {
                      void startImportedTestAudioSession();
                    }}
                  >
                    <Text style={styles.secondaryTestButtonLabel}>Use selected file</Text>
                  </Pressable>
                </>
              ) : null}
            </View>
          </>
        ) : workflowStage === "review" ? (
          <>
            <View style={styles.panel}>
              <Text style={styles.panelTitle}>Transcript sheet</Text>
              {sessionTurns.map((turn) => (
                <View key={turn.id} style={styles.turnCard}>
                  <Text style={styles.turnSpeaker}>
                    {(turn.matchedPersonName?.trim() || `Speaker ${turn.speakerBucketKey.replace("bucket_", "")}`) +
                      (turn.detected ? " (detected)" : "")}
                  </Text>
                  <Text style={styles.turnText}>{turn.transcript}</Text>
                </View>
              ))}
            </View>

            <View style={styles.reviewActions}>
              <Pressable style={styles.rejectButton} onPress={() => void rejectWorkflow()}>
                <Text style={styles.rejectButtonLabel}>X</Text>
              </Pressable>
              <Pressable style={styles.approveButton} onPress={() => void continueToIdentityReview()}>
                <Text style={styles.approveButtonLabel}>Check</Text>
              </Pressable>
            </View>
          </>
        ) : (
          <>
            <View style={styles.panel}>
              <Text style={styles.panelTitle}>Speaker names</Text>
              {Object.values(speakerBuckets).map((bucket) => (
                <View key={bucket.key} style={styles.inputCard}>
                  <Text style={styles.inputLabel}>
                    {bucket.detected ? "Detected speaker" : "Name this speaker"}
                  </Text>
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
                  <Text style={styles.helperText}>
                    {bucket.detected
                      ? "You can keep the detected name or replace it."
                      : "This speaker stayed bucketed across the session. Name them now if you know who they are."}
                  </Text>
                </View>
              ))}
            </View>

            <View style={styles.panel}>
              <Text style={styles.panelTitle}>Review and edit the transcript</Text>
              {sessionTurns.map((turn) => (
                <View key={turn.id} style={styles.inputCard}>
                  <Text style={styles.inputLabel}>
                    {(bucketNameInputs[turn.speakerBucketKey] ?? turn.matchedPersonName ?? turn.speakerBucketKey).trim()}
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
              style={[styles.submitButton, isSubmitting && styles.captureButtonDisabled]}
              disabled={isSubmitting}
              onPress={() => {
                console.log("[Submit] Submit button pressed", { isSubmitting });
                void submitReviewedSession();
              }}
            >
              <Text style={styles.submitButtonLabel}>
                {isSubmitting ? "Submitting to Gemma..." : "Submit"}
              </Text>
            </Pressable>
          </>
        )}

        <Pressable
          style={styles.backLink}
          onPress={() => {
            void handleBackPress();
          }}
        >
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
    paddingBottom: 140,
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
  statusDetail: {
    color: "#93C5FD",
    fontSize: 12,
    lineHeight: 18,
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
    gap: 12,
  },
  panelTitle: {
    color: "#F8FAFC",
    fontSize: 20,
    fontWeight: "800",
  },
  testModeHeader: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
    gap: 16,
  },
  testModeCopy: {
    flex: 1,
    gap: 8,
  },
  panelBody: {
    color: "#CBD5E1",
    fontSize: 14,
    lineHeight: 22,
  },
  testModeHint: {
    color: "#93C5FD",
    fontSize: 13,
    lineHeight: 20,
  },
  transcriptCard: {
    borderRadius: 18,
    backgroundColor: "#08131E",
    borderWidth: 1,
    borderColor: "#17304A",
    padding: 16,
    minHeight: 180,
  },
  transcriptText: {
    color: "#D9F4FF",
    fontSize: 14,
    lineHeight: 22,
  },
  metaRow: {
    flexDirection: "row",
    justifyContent: "space-between",
    gap: 12,
  },
  metaText: {
    color: "#94A3B8",
    fontSize: 12,
    fontWeight: "700",
  },
  processingNote: {
    color: "#D1FAE5",
    fontSize: 13,
    lineHeight: 20,
  },
  captureFooter: {
    paddingTop: 6,
    alignItems: "center",
    gap: 12,
  },
  captureButton: {
    width: "100%",
    borderRadius: 999,
    backgroundColor: "#38BDF8",
    paddingVertical: 18,
    alignItems: "center",
  },
  captureButtonActive: {
    backgroundColor: "#F97316",
  },
  captureButtonDisabled: {
    opacity: 0.7,
  },
  captureButtonLabel: {
    color: "#082F49",
    fontSize: 16,
    fontWeight: "900",
  },
  replayButton: {
    width: "100%",
    borderRadius: 999,
    backgroundColor: "#1D4ED8",
    paddingVertical: 18,
    alignItems: "center",
  },
  replayButtonLabel: {
    color: "#DBEAFE",
    fontSize: 16,
    fontWeight: "900",
  },
  secondaryTestButton: {
    width: "100%",
    borderRadius: 999,
    backgroundColor: "#0F766E",
    paddingVertical: 18,
    alignItems: "center",
  },
  secondaryTestButtonLabel: {
    color: "#CCFBF1",
    fontSize: 15,
    fontWeight: "900",
  },
  turnCard: {
    borderRadius: 18,
    backgroundColor: "#08131E",
    borderWidth: 1,
    borderColor: "#17304A",
    padding: 14,
    gap: 8,
  },
  turnSpeaker: {
    color: "#7DD3FC",
    fontSize: 13,
    fontWeight: "800",
  },
  turnText: {
    color: "#E2E8F0",
    fontSize: 14,
    lineHeight: 22,
  },
  reviewActions: {
    flexDirection: "row",
    gap: 12,
    justifyContent: "space-between",
  },
  rejectButton: {
    flex: 1,
    borderRadius: 999,
    backgroundColor: "#3B1120",
    paddingVertical: 16,
    alignItems: "center",
  },
  rejectButtonLabel: {
    color: "#FECACA",
    fontSize: 16,
    fontWeight: "900",
  },
  approveButton: {
    flex: 1.4,
    borderRadius: 999,
    backgroundColor: "#14532D",
    paddingVertical: 16,
    alignItems: "center",
  },
  approveButtonLabel: {
    color: "#DCFCE7",
    fontSize: 16,
    fontWeight: "900",
  },
  inputCard: {
    borderRadius: 18,
    backgroundColor: "#08131E",
    borderWidth: 1,
    borderColor: "#17304A",
    padding: 14,
    gap: 8,
  },
  inputLabel: {
    color: "#CFFAFE",
    fontSize: 13,
    fontWeight: "800",
  },
  textInput: {
    borderRadius: 16,
    backgroundColor: "#0A1624",
    borderWidth: 1,
    borderColor: "#1C3147",
    paddingHorizontal: 14,
    paddingVertical: 14,
    color: "#F8FAFC",
    fontSize: 15,
  },
  textArea: {
    minHeight: 96,
    textAlignVertical: "top",
  },
  helperText: {
    color: "#94A3B8",
    fontSize: 12,
    lineHeight: 18,
  },
  submitButton: {
    borderRadius: 999,
    backgroundColor: "#2DD4BF",
    paddingVertical: 16,
    alignItems: "center",
  },
  submitButtonLabel: {
    color: "#062C30",
    fontSize: 16,
    fontWeight: "900",
  },
  backLink: {
    alignItems: "center",
    paddingVertical: 10,
  },
  backLinkLabel: {
    color: "#93C5FD",
    fontSize: 14,
    fontWeight: "700",
  },
});
