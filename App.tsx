import AsyncStorage from "@react-native-async-storage/async-storage";
import {
  AudioQuality,
  IOSOutputFormat,
  RecordingPresets,
  requestRecordingPermissionsAsync,
  setAudioModeAsync,
  useAudioRecorder,
  useAudioRecorderState,
} from "expo-audio";
import { StatusBar } from "expo-status-bar";
import * as FileSystem from "expo-file-system/legacy";
import * as SQLite from "expo-sqlite";
import { useCallback, useEffect, useRef, useState } from "react";
import { Platform, Pressable, ScrollView, StyleSheet, Text, TextInput, View } from "react-native";
import { useAudioPlayer, useAudioPlayerStatus } from "expo-audio";
import {
  BUNDLED_SPEAKER_MODEL_LABEL,
  BUNDLED_SPEAKER_MODEL_SIZE_LABEL,
  BUNDLED_SPEAKER_MODEL_SLUG,
  buildSpeakerEmbeddingFromAudio,
  provisionBundledSpeakerModel,
} from "./src/lib/speakerEmbedding";
import AnswerModeScreen from "./src/screens/AnswerModeScreen";
import CharactersScreen from "./src/screens/CharactersScreen";
import RunAgentScreen from "./src/screens/RunAgentScreen";

const GEMMA_MODEL_SIZE_BYTES = 4_679_429_616;
const GEMMA_MODEL_SIZE_LABEL = "4.36 GB";
const GEMMA_MODELS_DIR = `${FileSystem.documentDirectory ?? ""}models`;
const GEMMA_FILE_NAME =
  Platform.OS === "ios" ? "gemma-4-e2b-it-int4-apple.zip" : "gemma-4-e2b-it-int4.zip";
const GEMMA_DOWNLOAD_URL =
  Platform.OS === "ios"
    ? "https://huggingface.co/Cactus-Compute/gemma-4-e2b-it/resolve/main/weights/gemma-4-e2b-it-int4-apple.zip"
    : "https://huggingface.co/Cactus-Compute/gemma-4-e2b-it/resolve/main/weights/gemma-4-e2b-it-int4.zip";
const GEMMA_FILE_URI = `${GEMMA_MODELS_DIR}/${GEMMA_FILE_NAME}`;

const VOICEPRINTS_DIR = `${FileSystem.documentDirectory ?? ""}voiceprints`;
const VOICE_ENROLLMENT_BASENAME = "primary-user-voice";
const DEFAULT_VOICE_ENROLLMENT_EXTENSION = Platform.OS === "ios" ? ".wav" : ".m4a";
const DEFAULT_VOICE_ENROLLMENT_FILE_URI = `${VOICEPRINTS_DIR}/${VOICE_ENROLLMENT_BASENAME}${DEFAULT_VOICE_ENROLLMENT_EXTENSION}`;
const LEGACY_IOS_VOICE_ENROLLMENT_FILE_URI = `${VOICEPRINTS_DIR}/${VOICE_ENROLLMENT_BASENAME}.m4a`;
const VOICE_PROFILE_KEY = "primary_user";
const ONBOARDING_COMPLETED_KEY = "jarvis.primary_user.onboarding_completed";
const TARGET_RECORDING_SECONDS = 25;
const MIN_SUBMIT_SECONDS = 20;
const ENROLLMENT_PROMPT =
  "Hi, I am recording my voice for JARVIS so it can recognize me later. I speak at a natural pace, and my voice may change a little when I am excited, relaxed, or tired. Today I am talking about ordinary things like work, coffee, friends, music, and plans for the week. I might speak in short sentences or longer ones, and I may pause between ideas. This sample helps JARVIS learn how I sound in everyday conversation.";
const ENROLLMENT_RECORDING_OPTIONS = {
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

const features = [
  {
    title: "Voice Fingerprinting",
    body: "JARVIS learns who is speaking from their voice and gets sharper with every conversation.",
  },
  {
    title: "Persistent Memory",
    body: "It remembers names, facts, unfinished threads, and the details that make follow-ups feel real.",
  },
  {
    title: "Live Coaching",
    body: "It surfaces fast, contextual prompts so you know what to ask, what to remember, and what to say next.",
  },
];

const useCases = [
  {
    label: "Social Mode",
    title: "Meet people without forgetting the details.",
    body: "Perfect for friends, parties, and reconnecting with people you have not seen in a while.",
  },
  {
    label: "Recall Mode",
    title: "Ask what you know about someone on demand.",
    body: "Get a compact memory brief before you reply, follow up, or walk into the next conversation.",
  },
  {
    label: "Professional Mode",
    title: "Stay composed in meetings, interviews, and networking.",
    body: "Keep track of preferences, past context, and open loops without breaking eye contact.",
  },
];

const capabilities = [
  "Remember names, interests, and unfinished stories",
  "Suggest follow-up questions that feel personal",
  "Help you recover context in seconds",
  "Build a more natural, low-latency voice assistant experience",
];

type Screen = "home" | "onboarding" | "voiceEnrollment" | "speakerEmbedding" | "menu" | "runAgent" | "answerMode";
type MenuTab = "overview" | "agent" | "people" | "inbox";

type VoiceEnrollmentRecord = {
  id: string;
  displayName: string;
  uri: string;
  createdAt: string;
  durationSeconds: number;
  fileSizeBytes: number;
  processingStatus: string;
  promptText: string;
  embedding: number[] | null;
  embeddingModel: string | null;
  embeddingCreatedAt: string | null;
};

type PendingRecording = {
  uri: string;
  durationSeconds: number;
  fileSizeBytes: number;
};

type VoiceEnrollmentRow = {
  id: string;
  display_name: string;
  audio_uri: string;
  created_at: string;
  duration_seconds: number;
  file_size_bytes: number;
  processing_status: string;
  prompt_text: string;
  embedding_json: string | null;
  embedding_model: string | null;
  embedding_dim: number | null;
  embedding_created_at: string | null;
};

function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 MB";
  const gb = bytes / 1024 / 1024 / 1024;
  if (gb >= 1) return `${gb.toFixed(2)} GB`;
  const mb = bytes / 1024 / 1024;
  return `${mb.toFixed(0)} MB`;
}

function mapRowToVoiceRecord(row: VoiceEnrollmentRow): VoiceEnrollmentRecord {
  return {
    id: row.id,
    displayName: row.display_name,
    uri: row.audio_uri,
    createdAt: row.created_at,
    durationSeconds: row.duration_seconds,
    fileSizeBytes: row.file_size_bytes,
    processingStatus: row.processing_status,
    promptText: row.prompt_text,
    embedding: row.embedding_json ? (JSON.parse(row.embedding_json) as number[]) : null,
    embeddingModel: row.embedding_model,
    embeddingCreatedAt: row.embedding_created_at,
  };
}

function getVoiceEnrollmentFileUri(sourceUri?: string): string {
  const extensionMatch = sourceUri?.match(/\.[A-Za-z0-9]+(?=$|\?)/);
  const extension = extensionMatch?.[0]?.toLowerCase() ?? DEFAULT_VOICE_ENROLLMENT_EXTENSION;
  return `${VOICEPRINTS_DIR}/${VOICE_ENROLLMENT_BASENAME}${extension}`;
}

function isCactusReadyEnrollmentUri(uri: string): boolean {
  return Platform.OS !== "ios" || uri.toLowerCase().endsWith(".wav");
}

async function deleteFileIfPresent(uri: string | null | undefined): Promise<void> {
  if (!uri) return;

  try {
    const info = await FileSystem.getInfoAsync(uri);
    if (info.exists) {
      await FileSystem.deleteAsync(uri, { idempotent: true });
    }
  } catch {
    // Best-effort cleanup for replaced local recordings.
  }
}

export default function App() {
  const [screen, setScreen] = useState<Screen>("home");
  const [isOnboardingComplete, setIsOnboardingComplete] = useState(false);
  const [downloadStatus, setDownloadStatus] = useState("Not downloaded");
  const [downloadProgress, setDownloadProgress] = useState(0);
  const [isDownloading, setIsDownloading] = useState(false);
  const [downloadedBytes, setDownloadedBytes] = useState(0);
  const [downloadedUri, setDownloadedUri] = useState<string | null>(null);
  const [voiceEnrollmentStatus, setVoiceEnrollmentStatus] = useState("Not recorded");
  const [voiceRecord, setVoiceRecord] = useState<VoiceEnrollmentRecord | null>(null);
  const [pendingRecording, setPendingRecording] = useState<PendingRecording | null>(null);
  const [isSubmittingEnrollment, setIsSubmittingEnrollment] = useState(false);
  const [dbReady, setDbReady] = useState(false);
  const [userName, setUserName] = useState("");
  const [speakerModelStatus, setSpeakerModelStatus] = useState("Bundled model not provisioned");
  const [speakerModelProgress, setSpeakerModelProgress] = useState(0);
  const [speakerModelPath, setSpeakerModelPath] = useState<string | null>(null);
  const [isPreparingSpeakerModel, setIsPreparingSpeakerModel] = useState(false);
  const [isEmbeddingVoice, setIsEmbeddingVoice] = useState(false);
  const [voiceprintStatus, setVoiceprintStatus] = useState(
    "JARVIS will reuse your latest saved recording for local voiceprint creation."
  );
  const [voiceprintProgress, setVoiceprintProgress] = useState(0);
  const [embeddingRuntimeStats, setEmbeddingRuntimeStats] = useState<{ totalTimeMs: number; ramUsageMb: number } | null>(
    null
  );
  const [activeMenuTab, setActiveMenuTab] = useState<MenuTab>("overview");
  const [runAgentBackHandler, setRunAgentBackHandler] = useState<(() => void) | null>(null);
  const [menuSuccessBanner, setMenuSuccessBanner] = useState<string | null>(null);
  const [charactersRefreshToken, setCharactersRefreshToken] = useState(0);

  const downloadRef = useRef<FileSystem.DownloadResumable | null>(null);
  const dbRef = useRef<SQLite.SQLiteDatabase | null>(null);

  const audioRecorder = useAudioRecorder(ENROLLMENT_RECORDING_OPTIONS);
  const recorderState = useAudioRecorderState(audioRecorder);
  const liveRecordingSeconds = (recorderState.durationMillis ?? 0) / 1000;
  const activeRecordingSeconds = pendingRecording?.durationSeconds ?? liveRecordingSeconds;
  const enrollmentProgress = Math.min(activeRecordingSeconds / TARGET_RECORDING_SECONDS, 1);
  const secondsRemaining = Math.max(MIN_SUBMIT_SECONDS - activeRecordingSeconds, 0);
  const modelReady = downloadProgress >= 1 || downloadStatus === "Downloaded";
  const previewUri = pendingRecording?.uri ?? voiceRecord?.uri;
  const previewPlayer = useAudioPlayer(previewUri);
  const previewPlayerStatus = useAudioPlayerStatus(previewPlayer);
  const hasValidPendingRecording = pendingRecording !== null && pendingRecording.durationSeconds >= MIN_SUBMIT_SECONDS;
  const canSubmitEnrollment = Boolean(userName.trim()) && hasValidPendingRecording && !isSubmittingEnrollment;
  const canCreateEmbedding = Boolean(voiceRecord?.uri) && !isPreparingSpeakerModel && !isEmbeddingVoice;
  const savedRecordingReadyForCactus = voiceRecord ? isCactusReadyEnrollmentUri(voiceRecord.uri) : false;
  const menuIsReady = modelReady && Boolean(voiceRecord?.embedding?.length);
  const handleRegisterRunAgentBackHandler = useCallback((handler: (() => void) | null) => {
    setRunAgentBackHandler(() => handler);
  }, []);
  const handleOpenMenuFromRunAgent = useCallback(() => {
    setScreen("menu");
  }, []);
  const handleCompleteRunAgent = useCallback((successMessage?: string) => {
    setActiveMenuTab("overview");
    setScreen("menu");
    setCharactersRefreshToken((current) => current + 1);
    if (successMessage) {
      setMenuSuccessBanner(successMessage);
    }
  }, []);

  useEffect(() => {
    if (!menuSuccessBanner) {
      return;
    }
    const timer = setTimeout(() => {
      setMenuSuccessBanner(null);
    }, 8000);
    return () => {
      clearTimeout(timer);
    };
  }, [menuSuccessBanner]);
  const primaryUserName = voiceRecord?.displayName?.trim() || userName.trim() || "there";
  const menuLead =
    activeMenuTab === "agent"
      ? "Start a live session whenever you want JARVIS to listen, remember, and help in the moment."
      : activeMenuTab === "people"
        ? "Browse the people JARVIS knows, along with the details and threads that matter."
        : activeMenuTab === "inbox"
          ? "Review newly captured conversations, unknown speakers, and memory updates that need your confirmation."
          : "Everything important is ready on this phone. JARVIS can now move from setup into real conversation workflows.";
  const menuHint =
    activeMenuTab === "agent"
      ? "Next build: start a foreground session, record locally, and prep the conversation for review."
      : activeMenuTab === "people"
        ? "Next build: open the people list and show last-seen, memory cards, and relationship context."
        : activeMenuTab === "inbox"
          ? "Next build: surface recent conversations and let you confirm speakers, turns, and extracted memory."
          : "Your primary user setup is complete. The next milestone is turning this home screen into the live agent workflow.";

  useEffect(() => {
    const initializeLocalState = async () => {
      if (!FileSystem.documentDirectory) {
        setDownloadStatus("Local storage unavailable");
        return;
      }

      try {
        const storedOnboardingFlag = await AsyncStorage.getItem(ONBOARDING_COMPLETED_KEY);
        const onboardingWasCompleted = storedOnboardingFlag === "true";

        await FileSystem.makeDirectoryAsync(GEMMA_MODELS_DIR, { intermediates: true });
        const modelInfo = await FileSystem.getInfoAsync(GEMMA_FILE_URI);
        if (modelInfo.exists) {
          const currentBytes = typeof modelInfo.size === "number" ? modelInfo.size : 0;
          setDownloadedUri(modelInfo.uri);
          setDownloadedBytes(currentBytes);
          if (currentBytes >= GEMMA_MODEL_SIZE_BYTES) {
            setDownloadProgress(1);
            setDownloadStatus("Downloaded");
          } else {
            setDownloadProgress(currentBytes / GEMMA_MODEL_SIZE_BYTES);
            setDownloadStatus("Partial download found");
          }
        }

        const db = await SQLite.openDatabaseAsync("jarvis.db");
        dbRef.current = db;
        await db.execAsync(`
          CREATE TABLE IF NOT EXISTS voice_enrollments (
            id TEXT PRIMARY KEY NOT NULL,
            profile_key TEXT NOT NULL,
            display_name TEXT NOT NULL DEFAULT '',
            audio_uri TEXT NOT NULL,
            prompt_text TEXT NOT NULL,
            duration_seconds REAL NOT NULL,
            file_size_bytes INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            processing_status TEXT NOT NULL,
            embedding_json TEXT,
            embedding_model TEXT,
            embedding_dim INTEGER,
            embedding_created_at TEXT
          );
        `);
        try {
          await db.execAsync(`ALTER TABLE voice_enrollments ADD COLUMN display_name TEXT NOT NULL DEFAULT '';`);
        } catch {}
        try {
          await db.execAsync(`ALTER TABLE voice_enrollments ADD COLUMN embedding_model TEXT;`);
        } catch {}
        try {
          await db.execAsync(`ALTER TABLE voice_enrollments ADD COLUMN embedding_dim INTEGER;`);
        } catch {}
        try {
          await db.execAsync(`ALTER TABLE voice_enrollments ADD COLUMN embedding_created_at TEXT;`);
        } catch {}

        const row = await db.getFirstAsync<VoiceEnrollmentRow>(
          `
            SELECT
              id,
              display_name,
              audio_uri,
              created_at,
              duration_seconds,
              file_size_bytes,
              processing_status,
              prompt_text,
              embedding_json,
              embedding_model,
              embedding_dim,
              embedding_created_at
            FROM voice_enrollments
            WHERE profile_key = ?
            ORDER BY created_at DESC
            LIMIT 1
          `,
          [VOICE_PROFILE_KEY]
        );

        if (row) {
          const record = mapRowToVoiceRecord(row);
          const audioInfo = await FileSystem.getInfoAsync(record.uri);
          if (audioInfo.exists) {
            setVoiceRecord(record);
            setUserName(record.displayName);
            setVoiceEnrollmentStatus(
              !isCactusReadyEnrollmentUri(record.uri)
                ? "Saved locally. Re-record once to upgrade this enrollment to WAV for Cactus voiceprint creation."
                : "Saved locally"
            );
            setVoiceprintStatus(
              isCactusReadyEnrollmentUri(record.uri)
                ? "Latest saved recording is ready. You can reuse it for local voiceprint creation."
                : "Saved recording is older than the new WAV format. Re-record once to upgrade it."
            );
            if (record.embedding?.length) {
              setSpeakerModelStatus("Voiceprint embedding already stored locally");
              setVoiceprintStatus("Voiceprint embedding already stored locally");
              setVoiceprintProgress(1);
              setIsOnboardingComplete(true);
              if (!onboardingWasCompleted) {
                await AsyncStorage.setItem(ONBOARDING_COMPLETED_KEY, "true");
              }
              setScreen("menu");
            } else if (isCactusReadyEnrollmentUri(record.uri)) {
              setVoiceprintProgress(0);
              if (onboardingWasCompleted) {
                setIsOnboardingComplete(true);
                setScreen("menu");
              }
            }
          } else if (onboardingWasCompleted) {
            setIsOnboardingComplete(true);
            setScreen("menu");
          }
        } else if (onboardingWasCompleted) {
          setIsOnboardingComplete(true);
          setScreen("menu");
        }

        setDbReady(true);
      } catch (error) {
        const message = error instanceof Error ? error.message : "Initialization failed";
        setDownloadStatus(message);
        setVoiceEnrollmentStatus(message);
      }
    };

    void initializeLocalState();
  }, []);

  const handleDownloadGemma = async () => {
    if (isDownloading) {
      return;
    }

    if (!FileSystem.documentDirectory) {
      setDownloadStatus("Local storage unavailable");
      return;
    }

    if (downloadedUri && downloadProgress >= 1) {
      setDownloadStatus("Downloaded");
      return;
    }

    try {
      setIsDownloading(true);
      setDownloadStatus("Preparing download...");
      setDownloadProgress(0);
      setDownloadedBytes(0);

      await FileSystem.makeDirectoryAsync(GEMMA_MODELS_DIR, { intermediates: true });

      const existing = await FileSystem.getInfoAsync(GEMMA_FILE_URI);
      if (existing.exists) {
        await FileSystem.deleteAsync(GEMMA_FILE_URI, { idempotent: true });
      }

      const download = FileSystem.createDownloadResumable(
        GEMMA_DOWNLOAD_URL,
        GEMMA_FILE_URI,
        {},
        (progressEvent) => {
          const written = progressEvent.totalBytesWritten ?? 0;
          const expected = progressEvent.totalBytesExpectedToWrite || GEMMA_MODEL_SIZE_BYTES;
          setDownloadedBytes(written);
          setDownloadProgress(expected > 0 ? written / expected : 0);
          setDownloadStatus(`Downloading ${Math.floor((written / expected) * 100)}%`);
        }
      );

      downloadRef.current = download;
      const result = await download.downloadAsync();

      if (result?.uri) {
        setDownloadedUri(result.uri);
        setDownloadedBytes(GEMMA_MODEL_SIZE_BYTES);
        setDownloadProgress(1);
        setDownloadStatus("Downloaded");
      } else {
        setDownloadStatus("Download did not complete");
      }
    } catch (error) {
      setDownloadStatus(error instanceof Error ? error.message : "Download failed");
    } finally {
      setIsDownloading(false);
      downloadRef.current = null;
    }
  };

  const handleDeleteGemma = async () => {
    if (isDownloading) {
      return;
    }

    try {
      await FileSystem.deleteAsync(GEMMA_FILE_URI, { idempotent: true });
      setDownloadedUri(null);
      setDownloadedBytes(0);
      setDownloadProgress(0);
      setDownloadStatus("Deleted local Gemma 4 package");
    } catch (error) {
      setDownloadStatus(error instanceof Error ? error.message : "Could not delete local Gemma 4 package");
    }
  };

  const prepareBundledSpeakerModel = async () => {
    try {
      setIsPreparingSpeakerModel(true);
      setSpeakerModelProgress(0);
      setSpeakerModelStatus("Provisioning bundled speaker model...");

      const provisioned = await provisionBundledSpeakerModel((progress) => {
        setSpeakerModelProgress(progress);
      });

      setSpeakerModelPath(provisioned.modelPath);
      setSpeakerModelProgress(1);
      setSpeakerModelStatus("Bundled speaker model is ready on this device");
    } catch (error) {
      setSpeakerModelStatus(error instanceof Error ? error.message : "Could not provision bundled speaker model");
    } finally {
      setIsPreparingSpeakerModel(false);
    }
  };

  const clearPendingRecording = async () => {
    if (!pendingRecording) {
      return;
    }

    await deleteFileIfPresent(pendingRecording.uri);
    setPendingRecording(null);
  };

  const startVoiceEnrollment = async () => {
    try {
      const permission = await requestRecordingPermissionsAsync();
      if (!permission.granted) {
        setVoiceEnrollmentStatus("Microphone permission denied");
        return;
      }

      await setAudioModeAsync({
        playsInSilentMode: true,
        allowsRecording: true,
      });

      await clearPendingRecording();
      setVoiceEnrollmentStatus("Recording... read the paragraph naturally");
      await audioRecorder.prepareToRecordAsync();
      audioRecorder.record();
    } catch (error) {
      setVoiceEnrollmentStatus(error instanceof Error ? error.message : "Could not start recording");
    }
  };

  const stopVoiceEnrollment = async () => {
    try {
      await audioRecorder.stop();

      const sourceUri = audioRecorder.uri;
      if (!sourceUri) {
        setVoiceEnrollmentStatus("No recording file was created");
        return;
      }

      const info = await FileSystem.getInfoAsync(sourceUri);
      const nextPending: PendingRecording = {
        uri: sourceUri,
        durationSeconds: liveRecordingSeconds,
        fileSizeBytes: info.exists && "size" in info && typeof info.size === "number" ? info.size : 0,
      };

      if (pendingRecording && pendingRecording.uri !== sourceUri) {
        await deleteFileIfPresent(pendingRecording.uri);
      }

      setPendingRecording(nextPending);
      setVoiceEnrollmentStatus(
        nextPending.durationSeconds >= MIN_SUBMIT_SECONDS
          ? "Recording ready to submit"
          : `Record at least ${Math.ceil(MIN_SUBMIT_SECONDS - nextPending.durationSeconds)} more seconds`
      );
    } catch (error) {
      setVoiceEnrollmentStatus(error instanceof Error ? error.message : "Could not stop recording");
    } finally {
      await setAudioModeAsync({
        playsInSilentMode: true,
        allowsRecording: false,
      });
    }
  };

  const submitVoiceEnrollment = async () => {
    if (!pendingRecording) {
      setVoiceEnrollmentStatus("Record a sample before submitting");
      return;
    }

    if (pendingRecording.durationSeconds < MIN_SUBMIT_SECONDS) {
      setVoiceEnrollmentStatus(`Please record at least ${MIN_SUBMIT_SECONDS} seconds`);
      return;
    }

    if (!dbRef.current || !dbReady) {
      setVoiceEnrollmentStatus("Local database is not ready yet");
      return;
    }

    try {
      setIsSubmittingEnrollment(true);
      setVoiceEnrollmentStatus("Processing and saving locally...");

      await FileSystem.makeDirectoryAsync(VOICEPRINTS_DIR, { intermediates: true });
      const targetVoiceEnrollmentUri = getVoiceEnrollmentFileUri(pendingRecording.uri);

      const prior = await FileSystem.getInfoAsync(targetVoiceEnrollmentUri);
      if (prior.exists) {
        await FileSystem.deleteAsync(targetVoiceEnrollmentUri, { idempotent: true });
      }

      if (Platform.OS === "ios" && LEGACY_IOS_VOICE_ENROLLMENT_FILE_URI !== targetVoiceEnrollmentUri) {
        await deleteFileIfPresent(LEGACY_IOS_VOICE_ENROLLMENT_FILE_URI);
      }

      await FileSystem.copyAsync({
        from: pendingRecording.uri,
        to: targetVoiceEnrollmentUri,
      });

      const savedInfo = await FileSystem.getInfoAsync(targetVoiceEnrollmentUri);
      const record: VoiceEnrollmentRecord = {
        id: `voice_${Date.now()}`,
        displayName: userName.trim(),
        uri: targetVoiceEnrollmentUri,
        createdAt: new Date().toISOString(),
        durationSeconds: pendingRecording.durationSeconds,
        fileSizeBytes:
          savedInfo.exists && "size" in savedInfo && typeof savedInfo.size === "number"
            ? savedInfo.size
            : pendingRecording.fileSizeBytes,
        processingStatus: "ready_for_embedding",
        promptText: ENROLLMENT_PROMPT,
        embedding: null,
        embeddingModel: null,
        embeddingCreatedAt: null,
      };

      await dbRef.current.runAsync(`DELETE FROM voice_enrollments WHERE profile_key = ?`, [VOICE_PROFILE_KEY]);
      await dbRef.current.runAsync(
        `
          INSERT INTO voice_enrollments (
            id,
            profile_key,
            display_name,
            audio_uri,
            prompt_text,
            duration_seconds,
            file_size_bytes,
            created_at,
            processing_status,
            embedding_json,
            embedding_model,
            embedding_dim,
            embedding_created_at
          ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        `,
        [
          record.id,
          VOICE_PROFILE_KEY,
          record.displayName,
          record.uri,
          record.promptText,
          record.durationSeconds,
          record.fileSizeBytes,
          record.createdAt,
          record.processingStatus,
          null,
          null,
          null,
          null,
        ]
      );

      if (pendingRecording.uri !== targetVoiceEnrollmentUri) {
        await deleteFileIfPresent(pendingRecording.uri);
      }

      setVoiceRecord(record);
      setPendingRecording(null);
      setVoiceEnrollmentStatus("Voice profile stored locally. Latest sample replaced the previous one.");
      setSpeakerModelStatus("Ready for bundled speaker-model embedding");
      setVoiceprintStatus("Saved WAV recording is ready. JARVIS can reuse this sample without re-recording.");
      setVoiceprintProgress(0);
      setEmbeddingRuntimeStats(null);
    } catch (error) {
      setVoiceEnrollmentStatus(error instanceof Error ? error.message : "Could not save enrollment");
    } finally {
      setIsSubmittingEnrollment(false);
    }
  };

  const createSpeakerEmbedding = async () => {
    if (!voiceRecord) {
      setVoiceprintStatus("Submit or reuse a saved voice recording first.");
      return;
    }

    if (!isCactusReadyEnrollmentUri(voiceRecord.uri)) {
      setVoiceprintStatus("This saved recording is not in the WAV format Cactus expects. Re-record once to upgrade it.");
      return;
    }

    if (!dbRef.current || !dbReady) {
      setVoiceprintStatus("Local database is not ready yet.");
      return;
    }

    try {
      setIsEmbeddingVoice(true);
      setVoiceprintProgress(0);
      setVoiceprintStatus("Creating a local voiceprint embedding from your saved recording...");

      const result = await buildSpeakerEmbeddingFromAudio(voiceRecord.uri, (progress) => {
        setVoiceprintProgress(progress);
      });

      const embeddingCreatedAt = new Date().toISOString();
      const nextRecord: VoiceEnrollmentRecord = {
        ...voiceRecord,
        processingStatus: "embedding_ready",
        embedding: result.embedding,
        embeddingModel: BUNDLED_SPEAKER_MODEL_SLUG,
        embeddingCreatedAt,
      };

      await dbRef.current.runAsync(
        `
          UPDATE voice_enrollments
          SET embedding_json = ?, embedding_model = ?, embedding_dim = ?, embedding_created_at = ?, processing_status = ?
          WHERE profile_key = ?
        `,
        [
          JSON.stringify(result.embedding),
          BUNDLED_SPEAKER_MODEL_SLUG,
          result.embedding.length,
          embeddingCreatedAt,
          "embedding_ready",
          VOICE_PROFILE_KEY,
        ]
      );

      setVoiceRecord(nextRecord);
      setSpeakerModelPath(result.modelPath);
      setSpeakerModelProgress(1);
      setSpeakerModelStatus("Bundled speaker model is ready on this device");
      setEmbeddingRuntimeStats({
        totalTimeMs: result.totalTimeMs,
        ramUsageMb: result.ramUsageMb,
      });
      setVoiceprintProgress(1);
      setVoiceprintStatus(`Voiceprint ready: ${result.embedding.length}-dim speaker embedding stored locally`);
    } catch (error) {
      const message = error instanceof Error ? error.message : "Could not create the local voiceprint";
      setVoiceprintStatus(`${message} Your saved recording is still kept locally, so you do not need to re-record.`);
    } finally {
      setIsEmbeddingVoice(false);
    }
  };

  const completeOnboarding = async () => {
    try {
      await AsyncStorage.setItem(ONBOARDING_COMPLETED_KEY, "true");
      setIsOnboardingComplete(true);
      setActiveMenuTab("overview");
      setScreen("menu");
    } catch (error) {
      setVoiceprintStatus(
        `${error instanceof Error ? error.message : "Could not persist onboarding status."} The local voiceprint is still available.`
      );
    }
  };

  return (
    <View style={styles.screen}>
      <StatusBar style="light" />
      <View style={styles.glowTop} />
      <View style={styles.glowBottom} />

      <View style={styles.appBar}>
        <View>
          <Text style={styles.appBarTitle}>JARVIS</Text>
          <Text style={styles.appBarSubtitle}>
            {screen === "home"
              ? "Social intelligence agent"
              : screen === "onboarding"
                ? "On-device setup"
                  : screen === "voiceEnrollment"
                    ? "Voice enrollment"
                    : screen === "speakerEmbedding"
                      ? "Voiceprint embedding"
                      : screen === "runAgent"
                        ? "Run agent"
                        : screen === "answerMode"
                          ? "Answering mode"
                        : "Mission control"}
          </Text>
        </View>
        {screen === "menu" ? (
          <View style={styles.appBarStatusPill}>
            <View style={[styles.appBarStatusDot, menuIsReady ? styles.appBarStatusDotReady : styles.appBarStatusDotPending]} />
            <Text style={styles.appBarStatusText}>{menuIsReady ? "Ready on device" : "Setup in progress"}</Text>
          </View>
        ) : (
          <Pressable
            style={[styles.appBarButton, screen !== "home" && styles.appBarButtonMuted]}
            onPress={() => {
              if (screen === "runAgent" || screen === "answerMode") {
                runAgentBackHandler?.();
                return;
              }

              setScreen(
                screen === "home"
                  ? "onboarding"
                  : screen === "voiceEnrollment"
                    ? "onboarding"
                    : screen === "speakerEmbedding"
                      ? "voiceEnrollment"
                      : "home"
              );
            }}
          >
            <Text style={[styles.appBarButtonLabel, screen !== "home" && styles.appBarButtonLabelMuted]}>
              {screen === "home" ? (isOnboardingComplete ? "Menu" : "Onboarding") : "Back"}
            </Text>
          </Pressable>
        )}
      </View>

      {screen === "home" ? (
        <ScrollView contentContainerStyle={styles.shell} showsVerticalScrollIndicator={false}>
          <View style={styles.hero}>
            <View style={styles.badge}>
              <Text style={styles.badgeLabel}>JARVIS MOBILE</Text>
            </View>
            <Text style={styles.title}>Your social intelligence agent.</Text>
            <Text style={styles.subtitle}>
              JARVIS is a voice-first companion that recognizes people, remembers context, and helps you move through
              conversations with more confidence.
            </Text>

            <View style={styles.heroPanel}>
              <Text style={styles.heroPanelTitle}>What you can do with JARVIS</Text>
              <Text style={styles.heroPanelBody}>
                Recognize who is speaking, recall what matters about them, and get subtle prompts for what to ask or
                say next.
              </Text>
              <View style={styles.heroPills}>
                <Text style={styles.pill}>Recognize voices</Text>
                <Text style={styles.pill}>Remember people</Text>
                <Text style={styles.pill}>Coach in real time</Text>
              </View>
            </View>

            <Pressable
              style={styles.primaryCta}
              onPress={() => setScreen(isOnboardingComplete ? "menu" : "onboarding")}
            >
              <Text style={styles.primaryCtaLabel}>{isOnboardingComplete ? "Open Menu" : "Start Onboarding"}</Text>
            </Pressable>
          </View>

          <View style={styles.section}>
            <Text style={styles.sectionEyebrow}>Core Features</Text>
            <Text style={styles.sectionTitle}>Built for fast human moments.</Text>
            {features.map((feature) => (
              <View key={feature.title} style={styles.featureCard}>
                <Text style={styles.featureTitle}>{feature.title}</Text>
                <Text style={styles.featureBody}>{feature.body}</Text>
              </View>
            ))}
          </View>

          <View style={styles.section}>
            <Text style={styles.sectionEyebrow}>Use Cases</Text>
            <Text style={styles.sectionTitle}>A few ways JARVIS shows up.</Text>
            {useCases.map((item) => (
              <View key={item.label} style={styles.useCaseCard}>
                <Text style={styles.useCaseLabel}>{item.label}</Text>
                <Text style={styles.useCaseTitle}>{item.title}</Text>
                <Text style={styles.useCaseBody}>{item.body}</Text>
              </View>
            ))}
          </View>

          <View style={styles.section}>
            <Text style={styles.sectionEyebrow}>Why It Matters</Text>
            <Text style={styles.sectionTitle}>JARVIS helps you feel more present.</Text>
            <View style={styles.capabilityGrid}>
              {capabilities.map((capability) => (
                <View key={capability} style={styles.capabilityCard}>
                  <Text style={styles.capabilityBullet}>•</Text>
                  <Text style={styles.capabilityText}>{capability}</Text>
                </View>
              ))}
            </View>
          </View>
        </ScrollView>
      ) : screen === "onboarding" ? (
        <ScrollView contentContainerStyle={styles.shell} showsVerticalScrollIndicator={false}>
          <View style={styles.setupHero}>
            <View style={styles.badge}>
              <Text style={styles.badgeLabel}>LOCAL AI SETUP</Text>
            </View>
            <Text style={styles.title}>Enable private, on-device intelligence.</Text>
            <Text style={styles.subtitle}>
              Download Gemma 4 to unlock low-latency edge inference directly on this phone. This is the model layer
              that will power fast local responses without depending on the cloud for the core experience.
            </Text>
          </View>

          <View style={styles.downloadCard}>
            <Text style={styles.downloadLabel}>Recommended Model</Text>
            <Text style={styles.downloadTitle}>Gemma 4 E2B</Text>
            <Text style={styles.downloadBody}>
              Best starting point for mobile edge computing: strong multimodal capability, efficient on-device
              performance, and a practical foundation for local voice experiences.
            </Text>
            <Text style={styles.downloadFootnote}>Download size: approximately {GEMMA_MODEL_SIZE_LABEL}</Text>

            <View style={styles.downloadMeta}>
              <View style={styles.metaPill}>
                <Text style={styles.metaPillText}>On-device</Text>
              </View>
              <View style={styles.metaPill}>
                <Text style={styles.metaPillText}>Private</Text>
              </View>
              <View style={styles.metaPill}>
                <Text style={styles.metaPillText}>Edge-ready</Text>
              </View>
            </View>

            <View style={styles.statusRow}>
              <Text style={styles.statusLabel}>Model Status</Text>
              <Text style={styles.statusValue}>{downloadStatus}</Text>
            </View>

            <View style={styles.progressMetaRow}>
              <Text style={styles.progressMetaText}>{formatBytes(downloadedBytes)}</Text>
              <Text style={styles.progressMetaText}>{Math.round(downloadProgress * 100)}%</Text>
            </View>

            <View style={styles.progressTrack}>
              <View
                style={[
                  styles.progressFill,
                  { width: downloadProgress <= 0 ? "0%" : `${Math.min(100, downloadProgress * 100)}%` },
                ]}
              />
            </View>

            <Pressable
              style={[styles.downloadButton, isDownloading && styles.downloadButtonDisabled]}
              onPress={() => {
                void handleDownloadGemma();
              }}
              disabled={isDownloading}
            >
              <Text style={styles.downloadButtonLabel}>
                {downloadProgress >= 1 ? "Gemma 4 Downloaded" : `Download Gemma 4 (${GEMMA_MODEL_SIZE_LABEL})`}
              </Text>
            </Pressable>

            {downloadedUri || downloadedBytes > 0 || downloadProgress > 0 ? (
              <Pressable
                style={styles.secondaryButton}
                onPress={() => {
                  void handleDeleteGemma();
                }}
                disabled={isDownloading}
              >
                <Text style={styles.secondaryButtonLabel}>Delete Local Gemma 4 Package</Text>
              </Pressable>
            ) : null}

            {modelReady ? (
              <View style={styles.nextStepRow}>
                <Text style={styles.nextStepText}>Model ready. Continue to record your voice profile.</Text>
                <Pressable style={styles.nextArrowButton} onPress={() => setScreen("voiceEnrollment")}>
                  <Text style={styles.nextArrowLabel}>→</Text>
                </Pressable>
              </View>
            ) : null}
          </View>

          <View style={styles.section}>
            <Text style={styles.sectionEyebrow}>Why Download It</Text>
            <Text style={styles.sectionTitle}>The local model is the engine behind JARVIS.</Text>
            <View style={styles.capabilityGrid}>
              <View style={styles.capabilityCard}>
                <Text style={styles.capabilityBullet}>•</Text>
                <Text style={styles.capabilityText}>Faster responses because core reasoning runs directly on device</Text>
              </View>
              <View style={styles.capabilityCard}>
                <Text style={styles.capabilityBullet}>•</Text>
                <Text style={styles.capabilityText}>Stronger privacy because voice and context can stay local</Text>
              </View>
              <View style={styles.capabilityCard}>
                <Text style={styles.capabilityBullet}>•</Text>
                <Text style={styles.capabilityText}>More reliable use in low-connectivity environments</Text>
              </View>
            </View>
          </View>
        </ScrollView>
      ) : screen === "voiceEnrollment" ? (
        <ScrollView contentContainerStyle={styles.shell} showsVerticalScrollIndicator={false}>
          <View style={styles.setupHero}>
            <View style={styles.badge}>
              <Text style={styles.badgeLabel}>VOICE ENROLLMENT</Text>
            </View>
            <Text style={styles.title}>Record your voice profile.</Text>
            <Text style={styles.subtitle}>
              Read the guided paragraph below. A clean 20 to 30 second sample gives us enough data to build a strong
              first enrollment for later on-device speaker recognition.
            </Text>
          </View>

          <View style={styles.promptCard}>
            <Text style={styles.promptCardLabel}>Sample Paragraph</Text>
            <Text style={styles.promptCardBody}>{ENROLLMENT_PROMPT}</Text>
            <View style={styles.guidelineRow}>
              <View style={styles.metaPill}>
                <Text style={styles.metaPillText}>Target {TARGET_RECORDING_SECONDS}s</Text>
              </View>
              <View style={styles.metaPill}>
                <Text style={styles.metaPillText}>Minimum {MIN_SUBMIT_SECONDS}s</Text>
              </View>
              <View style={styles.metaPill}>
                <Text style={styles.metaPillText}>Read naturally</Text>
              </View>
            </View>
          </View>

          <View style={styles.voiceCard}>
            <Text style={styles.voiceCardTitle}>Primary user voice</Text>
            <Text style={styles.voiceCardBody}>
              Tap the mic, read the paragraph, then submit the recording. JARVIS stores the audio and enrollment
              metadata locally in the app database for the next recognition step.
            </Text>
            <Text style={styles.voiceCardBody}>
              {Platform.OS === "ios"
                ? "On iPhone, this enrollment now targets 16 kHz mono PCM WAV so the next screen can hand it directly to Cactus for speaker embedding."
                : "On non-iPhone platforms, this screen still captures the canonical enrollment clip first, then the voiceprint step will follow."}
            </Text>

            <View style={styles.inputBlock}>
              <Text style={styles.inputLabel}>What should JARVIS call you?</Text>
              <TextInput
                value={userName}
                onChangeText={setUserName}
                placeholder="Enter your name"
                placeholderTextColor="#64748B"
                style={styles.textInput}
                autoCapitalize="words"
              />
            </View>

            <Pressable
              style={[styles.micButton, recorderState.isRecording && styles.micButtonActive]}
              onPress={() => {
                void (recorderState.isRecording ? stopVoiceEnrollment() : startVoiceEnrollment());
              }}
              disabled={isSubmittingEnrollment}
            >
              <Text style={styles.micIcon}>{recorderState.isRecording ? "STOP" : "MIC"}</Text>
            </Pressable>

            <Text style={styles.micPrimaryLabel}>
              {recorderState.isRecording
                ? "Recording... tap to stop"
                : isSubmittingEnrollment
                  ? "Processing voice profile..."
                  : pendingRecording
                    ? "Recording captured"
                    : "Tap the mic and start reading"}
            </Text>
            <Text style={styles.micSecondaryLabel}>
              {pendingRecording
                ? `Captured ${pendingRecording.durationSeconds.toFixed(1)}s`
                : `Current duration ${activeRecordingSeconds.toFixed(1)}s`}
            </Text>

            <View style={styles.progressMetaRow}>
              <Text style={styles.progressMetaText}>{activeRecordingSeconds.toFixed(1)}s recorded</Text>
              <Text style={styles.progressMetaText}>{Math.round(enrollmentProgress * 100)}% of target</Text>
            </View>

            <View style={styles.progressTrack}>
              <View
                style={[
                  styles.progressFill,
                  { width: enrollmentProgress <= 0 ? "0%" : `${Math.min(100, enrollmentProgress * 100)}%` },
                ]}
              />
            </View>

            <Text style={styles.helperText}>
              {pendingRecording
                ? pendingRecording.durationSeconds >= MIN_SUBMIT_SECONDS
                  ? "Good sample length. You can submit this enrollment now."
                  : `Record about ${Math.ceil(secondsRemaining)} more seconds for a stronger voice profile.`
                : `Aim for at least ${MIN_SUBMIT_SECONDS} seconds of clear speech.`}
            </Text>

            {previewUri ? (
              <View style={styles.previewCard}>
                <Text style={styles.previewTitle}>Preview your recording</Text>
                <Text style={styles.previewBody}>
                  Play it back once to make sure the voice is clear and easy to understand.
                </Text>
                <View style={styles.previewRow}>
                  <Pressable
                    style={styles.secondaryButton}
                    onPress={() => {
                      if (previewPlayerStatus.playing) {
                        previewPlayer.pause();
                      } else {
                        previewPlayer.play();
                      }
                    }}
                  >
                    <Text style={styles.secondaryButtonLabel}>
                      {previewPlayerStatus.playing ? "Pause Playback" : "Play Recording"}
                    </Text>
                  </Pressable>
                  <Text style={styles.previewMeta}>
                    {Math.round((previewPlayerStatus.currentTime ?? 0) * 10) / 10}s
                  </Text>
                </View>
              </View>
            ) : null}

            <View style={styles.statusRow}>
              <Text style={styles.statusLabel}>Enrollment Status</Text>
              <Text style={styles.statusValue}>{voiceEnrollmentStatus}</Text>
            </View>

            {pendingRecording ? (
              <View style={styles.actionRow}>
                <Pressable
                  style={styles.secondaryButton}
                  onPress={() => {
                    void clearPendingRecording();
                    setVoiceEnrollmentStatus("Pending recording discarded. You can record a fresh sample.");
                  }}
                >
                  <Text style={styles.secondaryButtonLabel}>Record Again</Text>
                </Pressable>
                <Pressable
                  style={[
                    styles.submitButton,
                    !canSubmitEnrollment && styles.downloadButtonDisabled,
                  ]}
                  onPress={() => {
                    void submitVoiceEnrollment();
                  }}
                  disabled={!canSubmitEnrollment}
                >
                  <Text style={styles.submitButtonLabel}>Submit Voice Sample</Text>
                </Pressable>
              </View>
            ) : null}

            {voiceRecord ? (
              <View style={styles.savedVoiceCard}>
                <Text style={styles.savedVoiceTitle}>Stored locally in database</Text>
                <Text style={styles.savedVoiceBody}>Name: {voiceRecord.displayName}</Text>
                <Text style={styles.savedVoiceBody}>
                  {voiceRecord.durationSeconds.toFixed(1)}s • {formatBytes(voiceRecord.fileSizeBytes)}
                </Text>
                <Text style={styles.savedVoiceBody}>
                  Format: {isCactusReadyEnrollmentUri(voiceRecord.uri) ? "WAV, ready for Cactus" : "Legacy format, needs one upgrade recording"}
                </Text>
                <Text style={styles.savedVoiceBody}>Status: {voiceRecord.processingStatus}</Text>
                <Text style={styles.savedVoiceBody}>{new Date(voiceRecord.createdAt).toLocaleString()}</Text>
                <View style={styles.actionRow}>
                  <Pressable
                    style={styles.secondaryButton}
                    onPress={() => {
                      setVoiceEnrollmentStatus("Using your last saved recording. Record again only if you want to replace it.");
                      setScreen("speakerEmbedding");
                    }}
                  >
                    <Text style={styles.secondaryButtonLabel}>Use Saved Recording</Text>
                  </Pressable>
                </View>
              </View>
            ) : null}

            {voiceRecord ? (
              <View style={styles.nextStepRow}>
                <Text style={styles.nextStepText}>Voice enrollment complete. Continue to build the local voiceprint.</Text>
                <Pressable style={styles.nextArrowButton} onPress={() => setScreen("speakerEmbedding")}>
                  <Text style={styles.nextArrowLabel}>→</Text>
                </Pressable>
              </View>
            ) : null}
          </View>
        </ScrollView>
      ) : screen === "speakerEmbedding" ? (
        <ScrollView contentContainerStyle={styles.shell} showsVerticalScrollIndicator={false}>
          <View style={styles.setupHero}>
            <View style={styles.badge}>
              <Text style={styles.badgeLabel}>VOICEPRINT STEP</Text>
            </View>
            <Text style={styles.title}>Turn the recording into a voiceprint.</Text>
            <Text style={styles.subtitle}>
              This step provisions the bundled speaker-recognition model and runs local Cactus embedding on the saved
              enrollment clip. The result is the 256-dimensional voiceprint JARVIS will later compare against live
              speech.
            </Text>
          </View>

          <View style={styles.downloadCard}>
            <Text style={styles.downloadLabel}>Bundled Speaker Model</Text>
            <Text style={styles.downloadTitle}>{BUNDLED_SPEAKER_MODEL_LABEL}</Text>
            <Text style={styles.downloadBody}>
              This small speaker model is intended to ship with the app bundle, then get provisioned into Cactus local
              storage on first use. Unlike Gemma, it is tiny and purpose-built for voice identity rather than reasoning.
            </Text>
            <Text style={styles.downloadFootnote}>
              Bundled payload: approximately {BUNDLED_SPEAKER_MODEL_SIZE_LABEL} compressed
            </Text>

            <View style={styles.statusRow}>
              <Text style={styles.statusLabel}>Speaker Model</Text>
              <Text style={styles.statusValue}>{speakerModelStatus}</Text>
            </View>

            <View style={styles.progressMetaRow}>
              <Text style={styles.progressMetaText}>{speakerModelPath ? "Provisioned locally" : "Awaiting provision"}</Text>
              <Text style={styles.progressMetaText}>{Math.round(speakerModelProgress * 100)}%</Text>
            </View>

            <View style={styles.progressTrack}>
              <View
                style={[
                  styles.progressFill,
                  { width: speakerModelProgress <= 0 ? "0%" : `${Math.min(100, speakerModelProgress * 100)}%` },
                ]}
              />
            </View>

            <Pressable
              style={[styles.secondaryButton, isPreparingSpeakerModel && styles.downloadButtonDisabled]}
              onPress={() => {
                void prepareBundledSpeakerModel();
              }}
              disabled={isPreparingSpeakerModel}
            >
              <Text style={styles.secondaryButtonLabel}>
                {isPreparingSpeakerModel ? "Preparing Bundled Model..." : "Prepare Bundled Speaker Model"}
              </Text>
            </Pressable>
          </View>

          <View style={styles.promptCard}>
            <Text style={styles.promptCardLabel}>Voiceprint Generation</Text>
            <Text style={styles.promptCardBody}>
              Once the bundled model is provisioned, JARVIS runs speaker embedding on your saved enrollment recording and
              stores the resulting voiceprint in the app database.
            </Text>
            <Text style={styles.promptCardBody}>
              JARVIS automatically reuses your latest saved recording here, so you do not need to re-record unless you
              want a better sample.
            </Text>
            <Text style={styles.promptCardBody}>
              Current input: {voiceRecord?.displayName ?? "Unknown user"} • {voiceRecord ? formatBytes(voiceRecord.fileSizeBytes) : "No audio saved yet"}
            </Text>
            <Text style={styles.promptCardBody}>
              Stored audio URI: {voiceRecord?.uri ?? "No saved recording"}
            </Text>
            <Text style={styles.promptCardBody}>
              Recording format: {voiceRecord?.uri ? (savedRecordingReadyForCactus ? "WAV, ready for Cactus" : "Needs one WAV upgrade recording") : "No saved recording"}
            </Text>

            <View style={styles.statusRow}>
              <Text style={styles.statusLabel}>Voiceprint</Text>
              <Text style={styles.statusValue}>{voiceprintStatus}</Text>
            </View>

            <View style={styles.progressMetaRow}>
              <Text style={styles.progressMetaText}>{voiceRecord?.embedding?.length ? "Stored locally" : "Awaiting embedding"}</Text>
              <Text style={styles.progressMetaText}>{Math.round(voiceprintProgress * 100)}%</Text>
            </View>

            <View style={styles.progressTrack}>
              <View
                style={[
                  styles.progressFill,
                  { width: voiceprintProgress <= 0 ? "0%" : `${Math.min(100, voiceprintProgress * 100)}%` },
                ]}
              />
            </View>

            <Pressable
              style={[styles.submitButton, !canCreateEmbedding && styles.downloadButtonDisabled]}
              onPress={() => {
                void createSpeakerEmbedding();
              }}
              disabled={!canCreateEmbedding}
            >
              <Text style={styles.submitButtonLabel}>
                {isEmbeddingVoice ? "Creating Voiceprint..." : "Create Local Voiceprint"}
              </Text>
            </Pressable>
          </View>

          {voiceRecord?.embedding?.length ? (
            <View style={styles.savedVoiceCard}>
              <Text style={styles.savedVoiceTitle}>Stored speaker embedding</Text>
              <Text style={styles.savedVoiceBody}>Model: {voiceRecord.embeddingModel ?? BUNDLED_SPEAKER_MODEL_SLUG}</Text>
              <Text style={styles.savedVoiceBody}>Dimensions: {voiceRecord.embedding.length}</Text>
              <Text style={styles.savedVoiceBody}>
                Preview: {voiceRecord.embedding.slice(0, 6).map((value) => value.toFixed(3)).join(", ")}
              </Text>
              <Text style={styles.savedVoiceBody}>
                Created: {voiceRecord.embeddingCreatedAt ? new Date(voiceRecord.embeddingCreatedAt).toLocaleString() : "Just now"}
              </Text>
              {embeddingRuntimeStats ? (
                <Text style={styles.savedVoiceBody}>
                  Runtime: {Math.round(embeddingRuntimeStats.totalTimeMs)} ms • RAM {embeddingRuntimeStats.ramUsageMb.toFixed(1)} MB
                </Text>
              ) : null}
            </View>
          ) : null}

          {voiceRecord?.embedding?.length ? (
            <View style={styles.nextStepRow}>
              <Text style={styles.nextStepText}>Onboarding is complete. Continue to the main JARVIS menu.</Text>
              <Pressable style={styles.nextArrowButton} onPress={() => void completeOnboarding()}>
                <Text style={styles.nextArrowLabel}>→</Text>
              </Pressable>
            </View>
          ) : null}

          <View style={styles.section}>
            <Text style={styles.sectionEyebrow}>What This Unlocks</Text>
            <View style={styles.capabilityGrid}>
              <View style={styles.capabilityCard}>
                <Text style={styles.capabilityBullet}>•</Text>
                <Text style={styles.capabilityText}>Future clips can be embedded and compared against this stored voiceprint.</Text>
              </View>
              <View style={styles.capabilityCard}>
                <Text style={styles.capabilityBullet}>•</Text>
                <Text style={styles.capabilityText}>JARVIS can recognize the primary user locally before invoking Gemma 4 reasoning.</Text>
              </View>
              <View style={styles.capabilityCard}>
                <Text style={styles.capabilityBullet}>•</Text>
                <Text style={styles.capabilityText}>The tiny speaker model stays device-side, preserving the privacy story for judges.</Text>
              </View>
            </View>
          </View>
        </ScrollView>
      ) : screen === "runAgent" ? (
        <RunAgentScreen
          db={dbRef.current}
          dbReady={dbReady}
          gemmaZipUri={downloadedUri ?? GEMMA_FILE_URI}
          primaryVoiceRecord={
            voiceRecord
              ? {
                  displayName: voiceRecord.displayName,
                  embedding: voiceRecord.embedding,
                  embeddingModel: voiceRecord.embeddingModel,
                }
              : null
          }
          onBack={handleOpenMenuFromRunAgent}
          onComplete={handleCompleteRunAgent}
          registerBackHandler={handleRegisterRunAgentBackHandler}
        />
      ) : screen === "answerMode" ? (
        <AnswerModeScreen
          db={dbRef.current}
          dbReady={dbReady}
          gemmaZipUri={downloadedUri ?? GEMMA_FILE_URI}
          primaryVoiceRecord={
            voiceRecord
              ? {
                  displayName: voiceRecord.displayName,
                  embedding: voiceRecord.embedding,
                  embeddingModel: voiceRecord.embeddingModel,
                }
              : null
          }
          onBack={handleOpenMenuFromRunAgent}
          registerBackHandler={handleRegisterRunAgentBackHandler}
        />
      ) : (
        <View style={styles.menuScene}>
          {activeMenuTab === "people" ? (
            <CharactersScreen
              db={dbRef.current}
              dbReady={dbReady}
              isActive={screen === "menu" && activeMenuTab === "people"}
              refreshToken={charactersRefreshToken}
              primaryUserName={primaryUserName}
              primaryUserRecord={
                voiceRecord
                  ? {
                      displayName: voiceRecord.displayName,
                      embeddingLength: voiceRecord.embedding?.length ?? 0,
                      createdAt: voiceRecord.createdAt,
                      durationSeconds: voiceRecord.durationSeconds,
                      processingStatus: voiceRecord.processingStatus,
                    }
                  : null
              }
            />
          ) : (
            <ScrollView contentContainerStyle={styles.menuShell} showsVerticalScrollIndicator={false}>
              {menuSuccessBanner ? (
                <View style={styles.menuSuccessBanner}>
                  <View style={styles.menuSuccessBannerRow}>
                    <Text style={styles.menuSuccessBannerEyebrow}>Analysis complete</Text>
                    <Pressable onPress={() => setMenuSuccessBanner(null)} hitSlop={10}>
                      <Text style={styles.menuSuccessBannerDismiss}>Dismiss</Text>
                    </Pressable>
                  </View>
                  <Text style={styles.menuSuccessBannerBody}>{menuSuccessBanner}</Text>
                </View>
              ) : null}
              <View style={styles.menuHeroCard}>
                <Text style={styles.menuHeroEyebrow}>PRIMARY USER READY</Text>
                <Text style={styles.menuHeroTitle}>
                  {primaryUserName === "there" ? "JARVIS is ready." : `Good to see you, ${primaryUserName}.`}
                </Text>
                <Text style={styles.menuHeroBody}>{menuLead}</Text>

                <View style={styles.menuHeroPills}>
                  <Text style={styles.menuHeroPill}>On-device</Text>
                  <Text style={styles.menuHeroPill}>{modelReady ? "Gemma 4 ready" : "Gemma pending"}</Text>
                  <Text style={styles.menuHeroPill}>
                    {voiceRecord?.embedding?.length ? "Voiceprint active" : "Voiceprint pending"}
                  </Text>
                </View>
              </View>

              <Pressable
                style={styles.primaryMenuCard}
                onPress={() => {
                  setActiveMenuTab("agent");
                  setScreen("runAgent");
                }}
              >
                <Text style={styles.primaryMenuLabel}>START</Text>
                <Text style={styles.primaryMenuTitle}>Run Agent</Text>
                <Text style={styles.primaryMenuBody}>
                  Launch a live session and let JARVIS capture the moment as it happens.
                </Text>
                <View style={styles.primaryMenuFooter}>
                  <Text style={styles.primaryMenuFootnote}>Foreground session</Text>
                  <Text style={styles.primaryMenuArrow}>→</Text>
                </View>
              </Pressable>

              <Pressable
                style={styles.menuFeatureCard}
                onPress={() => {
                  setActiveMenuTab("agent");
                  setScreen("answerMode");
                }}
              >
                <View style={styles.menuFeatureTopRow}>
                  <Text style={styles.menuFeatureTitle}>Answering Mode</Text>
                  <Text style={styles.menuFeatureArrow}>→</Text>
                </View>
                <Text style={styles.menuFeatureBody}>
                  Record a quick question, identify who is speaking, and hear a fast private reply through your earphones.
                </Text>
              </Pressable>

              <View style={styles.menuSectionHeader}>
                <Text style={styles.menuSectionEyebrow}>Explore</Text>
                <Text style={styles.menuSectionTitle}>Pick up where life left off.</Text>
              </View>

              <Pressable style={styles.menuFeatureCard} onPress={() => setActiveMenuTab("inbox")}>
                <View style={styles.menuFeatureTopRow}>
                  <Text style={styles.menuFeatureTitle}>Just had a conversation?</Text>
                  <Text style={styles.menuFeatureArrow}>→</Text>
                </View>
                <Text style={styles.menuFeatureBody}>
                  Review a recent session, confirm who spoke, and decide what memory JARVIS should keep.
                </Text>
              </Pressable>

              <Pressable style={styles.menuFeatureCard} onPress={() => setActiveMenuTab("people")}>
                <View style={styles.menuFeatureTopRow}>
                  <Text style={styles.menuFeatureTitle}>Characters of Your Life</Text>
                  <Text style={styles.menuFeatureArrow}>→</Text>
                </View>
                <Text style={styles.menuFeatureBody}>
                  See the people JARVIS knows, when you last spoke, and the details that matter next time.
                </Text>
              </Pressable>

              <View style={styles.menuNoteCard}>
                <Text style={styles.menuNoteLabel}>Up next</Text>
                <Text style={styles.menuNoteBody}>{menuHint}</Text>
              </View>
            </ScrollView>
          )}

          <View style={styles.bottomNav}>
            <Pressable
              style={[styles.bottomNavItem, activeMenuTab === "overview" && styles.bottomNavItemActive]}
              onPress={() => setActiveMenuTab("overview")}
            >
              <Text style={[styles.bottomNavLabel, activeMenuTab === "overview" && styles.bottomNavLabelActive]}>Home</Text>
            </Pressable>
            <Pressable
              style={[styles.bottomNavItem, activeMenuTab === "agent" && styles.bottomNavItemActive]}
              onPress={() => setActiveMenuTab("agent")}
            >
              <Text style={[styles.bottomNavLabel, activeMenuTab === "agent" && styles.bottomNavLabelActive]}>Agent</Text>
            </Pressable>
            <Pressable
              style={[styles.bottomNavItem, activeMenuTab === "people" && styles.bottomNavItemActive]}
              onPress={() => setActiveMenuTab("people")}
            >
              <Text style={[styles.bottomNavLabel, activeMenuTab === "people" && styles.bottomNavLabelActive]}>People</Text>
            </Pressable>
            <Pressable
              style={[styles.bottomNavItem, activeMenuTab === "inbox" && styles.bottomNavItemActive]}
              onPress={() => setActiveMenuTab("inbox")}
            >
              <Text style={[styles.bottomNavLabel, activeMenuTab === "inbox" && styles.bottomNavLabelActive]}>Inbox</Text>
            </Pressable>
          </View>
        </View>
      )}
    </View>
  );
}

const styles = StyleSheet.create({
  screen: {
    flex: 1,
    backgroundColor: "#07111A",
  },
  glowTop: {
    position: "absolute",
    top: -80,
    right: -40,
    width: 220,
    height: 220,
    borderRadius: 220,
    backgroundColor: "#123B68",
    opacity: 0.55,
  },
  glowBottom: {
    position: "absolute",
    bottom: 80,
    left: -70,
    width: 180,
    height: 180,
    borderRadius: 180,
    backgroundColor: "#0F766E",
    opacity: 0.28,
  },
  shell: {
    paddingHorizontal: 24,
    paddingTop: 112,
    paddingBottom: 48,
    gap: 28,
  },
  appBar: {
    position: "absolute",
    top: 0,
    left: 0,
    right: 0,
    zIndex: 10,
    paddingTop: 58,
    paddingHorizontal: 24,
    paddingBottom: 14,
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
    backgroundColor: "rgba(7, 17, 26, 0.78)",
    borderBottomWidth: 1,
    borderBottomColor: "rgba(34, 50, 74, 0.75)",
  },
  appBarTitle: {
    color: "#F8FAFC",
    fontSize: 22,
    fontWeight: "800",
    letterSpacing: 0.6,
  },
  appBarSubtitle: {
    color: "#94A3B8",
    fontSize: 13,
    marginTop: 2,
  },
  appBarButton: {
    borderRadius: 999,
    backgroundColor: "#38BDF8",
    paddingHorizontal: 14,
    paddingVertical: 10,
  },
  appBarButtonMuted: {
    backgroundColor: "#13263B",
  },
  appBarButtonLabel: {
    color: "#082F49",
    fontSize: 13,
    fontWeight: "800",
  },
  appBarButtonLabelMuted: {
    color: "#CFFAFE",
  },
  appBarStatusPill: {
    flexDirection: "row",
    alignItems: "center",
    gap: 8,
    borderRadius: 999,
    backgroundColor: "#0F2234",
    borderWidth: 1,
    borderColor: "#213B56",
    paddingHorizontal: 12,
    paddingVertical: 9,
  },
  appBarStatusDot: {
    width: 8,
    height: 8,
    borderRadius: 999,
  },
  appBarStatusDotReady: {
    backgroundColor: "#34D399",
  },
  appBarStatusDotPending: {
    backgroundColor: "#F59E0B",
  },
  appBarStatusText: {
    color: "#D9F99D",
    fontSize: 12,
    fontWeight: "700",
  },
  hero: {
    gap: 12,
  },
  setupHero: {
    gap: 12,
  },
  badge: {
    alignSelf: "flex-start",
    borderRadius: 999,
    borderWidth: 1,
    borderColor: "#1D4ED8",
    backgroundColor: "rgba(15, 23, 42, 0.72)",
    paddingHorizontal: 12,
    paddingVertical: 7,
  },
  badgeLabel: {
    color: "#7DD3FC",
    fontSize: 12,
    fontWeight: "700",
    letterSpacing: 2,
  },
  title: {
    color: "#F8FAFC",
    fontSize: 42,
    fontWeight: "800",
    lineHeight: 46,
  },
  subtitle: {
    color: "#CBD5E1",
    fontSize: 16,
    lineHeight: 24,
  },
  heroPanel: {
    borderRadius: 24,
    backgroundColor: "rgba(15, 27, 43, 0.88)",
    padding: 20,
    gap: 10,
    borderWidth: 1,
    borderColor: "#22324A",
  },
  heroPanelTitle: {
    color: "#F8FAFC",
    fontSize: 18,
    fontWeight: "700",
  },
  heroPanelBody: {
    color: "#CBD5E1",
    fontSize: 15,
    lineHeight: 22,
  },
  heroPills: {
    flexDirection: "row",
    flexWrap: "wrap",
    gap: 8,
  },
  primaryCta: {
    alignSelf: "flex-start",
    marginTop: 6,
    borderRadius: 999,
    backgroundColor: "#38BDF8",
    paddingHorizontal: 18,
    paddingVertical: 12,
  },
  primaryCtaLabel: {
    color: "#082F49",
    fontSize: 14,
    fontWeight: "800",
  },
  pill: {
    borderRadius: 999,
    backgroundColor: "#13263B",
    color: "#CFFAFE",
    paddingHorizontal: 12,
    paddingVertical: 8,
    fontSize: 13,
    overflow: "hidden",
  },
  section: {
    gap: 14,
  },
  sectionEyebrow: {
    color: "#67E8F9",
    fontSize: 12,
    fontWeight: "800",
    letterSpacing: 1.5,
    textTransform: "uppercase",
  },
  sectionTitle: {
    color: "#F8FAFC",
    fontSize: 26,
    fontWeight: "700",
    lineHeight: 32,
  },
  featureCard: {
    borderRadius: 22,
    backgroundColor: "rgba(8, 20, 33, 0.92)",
    borderWidth: 1,
    borderColor: "#1E293B",
    padding: 18,
    gap: 8,
  },
  featureTitle: {
    color: "#F8FAFC",
    fontSize: 17,
    fontWeight: "700",
  },
  featureBody: {
    color: "#CBD5E1",
    fontSize: 15,
    lineHeight: 22,
  },
  useCaseCard: {
    borderRadius: 22,
    backgroundColor: "#0A1624",
    borderWidth: 1,
    borderColor: "#1C3147",
    padding: 18,
    gap: 8,
  },
  useCaseLabel: {
    alignSelf: "flex-start",
    borderRadius: 999,
    backgroundColor: "#10253A",
    color: "#93C5FD",
    fontSize: 12,
    fontWeight: "700",
    overflow: "hidden",
    paddingHorizontal: 10,
    paddingVertical: 6,
  },
  useCaseTitle: {
    color: "#F8FAFC",
    fontSize: 18,
    fontWeight: "700",
    lineHeight: 24,
  },
  useCaseBody: {
    color: "#CBD5E1",
    fontSize: 15,
    lineHeight: 22,
  },
  downloadCard: {
    borderRadius: 26,
    backgroundColor: "rgba(11, 24, 38, 0.95)",
    borderWidth: 1,
    borderColor: "#22415C",
    padding: 20,
    gap: 12,
  },
  downloadLabel: {
    color: "#67E8F9",
    fontSize: 12,
    fontWeight: "800",
    letterSpacing: 1.5,
    textTransform: "uppercase",
  },
  downloadTitle: {
    color: "#F8FAFC",
    fontSize: 28,
    fontWeight: "800",
  },
  downloadBody: {
    color: "#CBD5E1",
    fontSize: 15,
    lineHeight: 23,
  },
  downloadFootnote: {
    color: "#94A3B8",
    fontSize: 13,
    lineHeight: 20,
  },
  downloadMeta: {
    flexDirection: "row",
    flexWrap: "wrap",
    gap: 8,
  },
  metaPill: {
    borderRadius: 999,
    backgroundColor: "#10253A",
    paddingHorizontal: 12,
    paddingVertical: 8,
  },
  metaPillText: {
    color: "#BFDBFE",
    fontSize: 13,
    fontWeight: "700",
  },
  statusRow: {
    marginTop: 6,
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
    borderRadius: 18,
    backgroundColor: "#0A1624",
    borderWidth: 1,
    borderColor: "#1C3147",
    paddingHorizontal: 14,
    paddingVertical: 12,
  },
  statusLabel: {
    color: "#94A3B8",
    fontSize: 13,
    fontWeight: "700",
  },
  statusValue: {
    color: "#F8FAFC",
    fontSize: 13,
    fontWeight: "800",
  },
  progressMetaRow: {
    marginTop: 4,
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "center",
  },
  progressMetaText: {
    color: "#BFDBFE",
    fontSize: 12,
    fontWeight: "700",
  },
  progressTrack: {
    height: 10,
    borderRadius: 999,
    backgroundColor: "#10253A",
    overflow: "hidden",
  },
  progressFill: {
    height: "100%",
    borderRadius: 999,
    backgroundColor: "#38BDF8",
  },
  downloadButton: {
    marginTop: 6,
    borderRadius: 999,
    backgroundColor: "#2DD4BF",
    paddingHorizontal: 18,
    paddingVertical: 14,
    alignItems: "center",
  },
  downloadButtonDisabled: {
    opacity: 0.7,
  },
  downloadButtonLabel: {
    color: "#062C30",
    fontSize: 15,
    fontWeight: "800",
  },
  nextStepRow: {
    marginTop: 8,
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
    gap: 12,
  },
  nextStepText: {
    flex: 1,
    color: "#D1FAE5",
    fontSize: 14,
    lineHeight: 21,
  },
  nextArrowButton: {
    width: 46,
    height: 46,
    borderRadius: 999,
    backgroundColor: "#38BDF8",
    alignItems: "center",
    justifyContent: "center",
  },
  nextArrowLabel: {
    color: "#082F49",
    fontSize: 24,
    fontWeight: "900",
    marginTop: -1,
  },
  promptCard: {
    borderRadius: 24,
    backgroundColor: "rgba(15, 27, 43, 0.88)",
    padding: 20,
    gap: 12,
    borderWidth: 1,
    borderColor: "#22324A",
  },
  promptCardLabel: {
    color: "#67E8F9",
    fontSize: 12,
    fontWeight: "800",
    letterSpacing: 1.5,
    textTransform: "uppercase",
  },
  promptCardBody: {
    color: "#E2E8F0",
    fontSize: 15,
    lineHeight: 24,
  },
  guidelineRow: {
    flexDirection: "row",
    flexWrap: "wrap",
    gap: 8,
  },
  voiceCard: {
    borderRadius: 26,
    backgroundColor: "rgba(11, 24, 38, 0.95)",
    borderWidth: 1,
    borderColor: "#22415C",
    padding: 20,
    gap: 14,
    alignItems: "center",
  },
  voiceCardTitle: {
    alignSelf: "stretch",
    color: "#F8FAFC",
    fontSize: 24,
    fontWeight: "800",
  },
  voiceCardBody: {
    alignSelf: "stretch",
    color: "#CBD5E1",
    fontSize: 15,
    lineHeight: 23,
  },
  inputBlock: {
    width: "100%",
    gap: 8,
  },
  inputLabel: {
    color: "#CFFAFE",
    fontSize: 14,
    fontWeight: "700",
  },
  textInput: {
    width: "100%",
    borderRadius: 16,
    backgroundColor: "#0A1624",
    borderWidth: 1,
    borderColor: "#1C3147",
    paddingHorizontal: 14,
    paddingVertical: 14,
    color: "#F8FAFC",
    fontSize: 15,
  },
  micButton: {
    width: 132,
    height: 132,
    borderRadius: 999,
    backgroundColor: "#10253A",
    borderWidth: 1,
    borderColor: "#2A4F6A",
    alignItems: "center",
    justifyContent: "center",
    marginTop: 4,
  },
  micButtonActive: {
    backgroundColor: "#7F1D1D",
    borderColor: "#EF4444",
  },
  micIcon: {
    color: "#F8FAFC",
    fontSize: 28,
    fontWeight: "900",
    letterSpacing: 1,
  },
  micPrimaryLabel: {
    color: "#F8FAFC",
    fontSize: 18,
    fontWeight: "700",
    textAlign: "center",
  },
  micSecondaryLabel: {
    color: "#94A3B8",
    fontSize: 14,
    textAlign: "center",
  },
  helperText: {
    color: "#CFFAFE",
    fontSize: 14,
    lineHeight: 21,
    textAlign: "center",
  },
  previewCard: {
    width: "100%",
    borderRadius: 18,
    backgroundColor: "#0A1624",
    borderWidth: 1,
    borderColor: "#1C3147",
    padding: 14,
    gap: 10,
  },
  previewTitle: {
    color: "#F8FAFC",
    fontSize: 15,
    fontWeight: "800",
  },
  previewBody: {
    color: "#CBD5E1",
    fontSize: 13,
    lineHeight: 20,
  },
  previewRow: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
    gap: 10,
  },
  previewMeta: {
    color: "#93C5FD",
    fontSize: 13,
    fontWeight: "700",
  },
  actionRow: {
    width: "100%",
    flexDirection: "row",
    gap: 10,
  },
  secondaryButton: {
    flex: 1,
    borderRadius: 999,
    backgroundColor: "#13263B",
    paddingHorizontal: 16,
    paddingVertical: 14,
    alignItems: "center",
  },
  secondaryButtonLabel: {
    color: "#CFFAFE",
    fontSize: 14,
    fontWeight: "800",
  },
  submitButton: {
    flex: 1.2,
    borderRadius: 999,
    backgroundColor: "#38BDF8",
    paddingHorizontal: 16,
    paddingVertical: 14,
    alignItems: "center",
  },
  submitButtonLabel: {
    color: "#082F49",
    fontSize: 14,
    fontWeight: "900",
  },
  savedVoiceCard: {
    alignSelf: "stretch",
    borderRadius: 18,
    backgroundColor: "#0A1624",
    borderWidth: 1,
    borderColor: "#1C3147",
    padding: 14,
    gap: 6,
  },
  savedVoiceTitle: {
    color: "#CFFAFE",
    fontSize: 15,
    fontWeight: "800",
  },
  savedVoiceBody: {
    color: "#CBD5E1",
    fontSize: 13,
    lineHeight: 19,
  },
  menuScene: {
    flex: 1,
  },
  menuShell: {
    paddingHorizontal: 20,
    paddingTop: 132,
    paddingBottom: 132,
    gap: 18,
  },
  menuHeroCard: {
    borderRadius: 28,
    backgroundColor: "rgba(10, 24, 40, 0.97)",
    borderWidth: 1,
    borderColor: "#204463",
    padding: 22,
    gap: 12,
  },
  menuSuccessBanner: {
    borderRadius: 22,
    backgroundColor: "rgba(16, 65, 45, 0.95)",
    borderWidth: 1,
    borderColor: "#34D399",
    padding: 18,
    gap: 8,
  },
  menuSuccessBannerRow: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "center",
  },
  menuSuccessBannerEyebrow: {
    color: "#6EE7B7",
    fontSize: 11,
    fontWeight: "800",
    letterSpacing: 1.6,
    textTransform: "uppercase",
  },
  menuSuccessBannerDismiss: {
    color: "#A7F3D0",
    fontSize: 12,
    fontWeight: "700",
  },
  menuSuccessBannerBody: {
    color: "#ECFDF5",
    fontSize: 14,
    lineHeight: 20,
  },
  menuHeroEyebrow: {
    color: "#7DD3FC",
    fontSize: 11,
    fontWeight: "800",
    letterSpacing: 1.8,
    textTransform: "uppercase",
  },
  menuHeroTitle: {
    color: "#F8FAFC",
    fontSize: 31,
    fontWeight: "800",
    lineHeight: 36,
  },
  menuHeroBody: {
    color: "#CBD5E1",
    fontSize: 15,
    lineHeight: 23,
  },
  menuHeroPills: {
    flexDirection: "row",
    flexWrap: "wrap",
    gap: 8,
    marginTop: 2,
  },
  menuHeroPill: {
    borderRadius: 999,
    backgroundColor: "#10263A",
    color: "#CFFAFE",
    fontSize: 12,
    fontWeight: "700",
    overflow: "hidden",
    paddingHorizontal: 11,
    paddingVertical: 7,
  },
  primaryMenuCard: {
    borderRadius: 28,
    backgroundColor: "#38BDF8",
    padding: 22,
    gap: 10,
    shadowColor: "#38BDF8",
    shadowOpacity: 0.22,
    shadowRadius: 16,
    shadowOffset: { width: 0, height: 10 },
    elevation: 8,
  },
  primaryMenuLabel: {
    color: "#0C4A6E",
    fontSize: 11,
    fontWeight: "800",
    letterSpacing: 1.8,
    textTransform: "uppercase",
  },
  primaryMenuTitle: {
    color: "#082F49",
    fontSize: 28,
    fontWeight: "800",
  },
  primaryMenuBody: {
    color: "#0F3A55",
    fontSize: 15,
    lineHeight: 22,
  },
  primaryMenuFooter: {
    marginTop: 8,
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
  },
  primaryMenuFootnote: {
    color: "#0C4A6E",
    fontSize: 13,
    fontWeight: "700",
  },
  primaryMenuArrow: {
    color: "#082F49",
    fontSize: 24,
    fontWeight: "900",
  },
  menuSectionHeader: {
    gap: 6,
    marginTop: 6,
  },
  menuSectionEyebrow: {
    color: "#67E8F9",
    fontSize: 11,
    fontWeight: "800",
    letterSpacing: 1.6,
    textTransform: "uppercase",
  },
  menuSectionTitle: {
    color: "#F8FAFC",
    fontSize: 24,
    fontWeight: "700",
    lineHeight: 29,
  },
  menuFeatureCard: {
    borderRadius: 22,
    backgroundColor: "rgba(8, 20, 33, 0.94)",
    borderWidth: 1,
    borderColor: "#203A52",
    padding: 18,
    gap: 10,
  },
  menuFeatureTopRow: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
    gap: 12,
  },
  menuFeatureTitle: {
    flex: 1,
    color: "#F8FAFC",
    fontSize: 18,
    fontWeight: "800",
    lineHeight: 23,
  },
  menuFeatureArrow: {
    color: "#7DD3FC",
    fontSize: 20,
    fontWeight: "800",
  },
  menuFeatureBody: {
    color: "#CBD5E1",
    fontSize: 14,
    lineHeight: 21,
  },
  menuNoteCard: {
    borderRadius: 20,
    backgroundColor: "rgba(9, 27, 29, 0.92)",
    borderWidth: 1,
    borderColor: "#1B4B4A",
    padding: 18,
    gap: 8,
  },
  menuNoteLabel: {
    color: "#5EEAD4",
    fontSize: 11,
    fontWeight: "800",
    letterSpacing: 1.6,
    textTransform: "uppercase",
  },
  menuNoteBody: {
    color: "#D1FAE5",
    fontSize: 14,
    lineHeight: 21,
  },
  bottomNav: {
    position: "absolute",
    left: 16,
    right: 16,
    bottom: 18,
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
    borderRadius: 26,
    backgroundColor: "rgba(6, 16, 26, 0.96)",
    borderWidth: 1,
    borderColor: "#1B334A",
    paddingHorizontal: 8,
    paddingVertical: 8,
  },
  bottomNavItem: {
    flex: 1,
    alignItems: "center",
    justifyContent: "center",
    borderRadius: 18,
    paddingVertical: 10,
    paddingHorizontal: 8,
  },
  bottomNavItemActive: {
    backgroundColor: "#10263A",
  },
  bottomNavLabel: {
    color: "#7C93AD",
    fontSize: 12,
    fontWeight: "700",
  },
  bottomNavLabelActive: {
    color: "#E0F2FE",
  },
  menuActionCard: {
    borderRadius: 22,
    backgroundColor: "rgba(8, 20, 33, 0.92)",
    borderWidth: 1,
    borderColor: "#22415C",
    padding: 18,
    gap: 8,
  },
  menuActionTitle: {
    color: "#F8FAFC",
    fontSize: 18,
    fontWeight: "800",
  },
  menuActionBody: {
    color: "#CBD5E1",
    fontSize: 15,
    lineHeight: 22,
  },
  menuActionFootnote: {
    color: "#67E8F9",
    fontSize: 12,
    fontWeight: "700",
    letterSpacing: 0.6,
    textTransform: "uppercase",
  },
  capabilityGrid: {
    gap: 12,
  },
  capabilityCard: {
    flexDirection: "row",
    gap: 10,
    borderRadius: 18,
    backgroundColor: "rgba(11, 30, 36, 0.85)",
    borderWidth: 1,
    borderColor: "#1F3A40",
    paddingHorizontal: 16,
    paddingVertical: 14,
  },
  capabilityBullet: {
    color: "#5EEAD4",
    fontSize: 20,
    lineHeight: 20,
  },
  capabilityText: {
    flex: 1,
    color: "#D1FAE5",
    fontSize: 15,
    lineHeight: 22,
  },
});
