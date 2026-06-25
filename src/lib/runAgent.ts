import type { CactusLMMessage } from "cactus-react-native";
import * as FileSystem from "expo-file-system/legacy";
import type * as SQLite from "expo-sqlite";
import { stripFileScheme } from "./audioPcm";

export const RUN_AGENT_MAX_SECONDS = 5 * 60;
export const RUN_AGENT_CHUNK_SECONDS = 8;
export const RUN_AGENT_STT_MODEL = "parakeet-ctc-0.6b";
export const RUN_AGENT_STT_MODEL_LABEL = "Parakeet CTC 0.6b";
export const RUN_AGENT_STT_MODEL_DOWNLOAD_ID = `${RUN_AGENT_STT_MODEL}-int8`;
export const RUN_AGENT_STT_OPTIONS = {
  maxTokens: 256,
  useVad: true,
} as const;
export const RUN_AGENT_DIARIZATION_MODEL = "segmentation-3.0";
export const RUN_AGENT_DIARIZATION_MODEL_LABEL = "Segmentation 3.0";
export const RUN_AGENT_DIARIZATION_MODEL_DOWNLOAD_ID = `${RUN_AGENT_DIARIZATION_MODEL}-int8`;
export const RUN_AGENT_GEMMA_RUNTIME_DIR = `${FileSystem.documentDirectory ?? ""}runtime-models/gemma-4-e2b-it`;
export const RUN_AGENT_GEMMA_CONFIG_URI = `${RUN_AGENT_GEMMA_RUNTIME_DIR}/config.txt`;
export const RUN_AGENT_SESSION_DIR = `${FileSystem.documentDirectory ?? ""}sessions`;
export const RUN_AGENT_CHUNK_DIR = `${RUN_AGENT_SESSION_DIR}/chunks`;
export const RUN_AGENT_ARCHIVE_DIR = `${RUN_AGENT_SESSION_DIR}/archives`;
export const RUN_AGENT_IMPORTED_DIR = `${RUN_AGENT_SESSION_DIR}/imports`;

export type KnownSpeakerProfile = {
  personId: string;
  displayName: string;
  embedding: number[];
  isPrimaryUser: boolean;
};

export type AgentSpeakerBucket = {
  key: string;
  displayName: string;
  matchedPersonId: string | null;
  matchedPersonName: string | null;
  detected: boolean;
  embedding: number[] | null;
  confidence: number | null;
  chunkCount: number;
  detectedSpeakerCount: number;
};

export type AgentSessionTurn = {
  id: string;
  chunkIndex: number;
  speakerBucketKey: string;
  transcript: string;
  relativeStartMs: number;
  matchedPersonId: string | null;
  matchedPersonName: string | null;
  detected: boolean;
  confidence: number | null;
};

export type RelationshipSignal = {
  tone: string | null;
  affinity: number | null;
  topics: string[];
};

export type StoredRelationshipSignal = RelationshipSignal & {
  sessionId: string;
  createdAt: string;
};

export type RunAgentAnalysis = {
  sessionSummary?: string;
  people?: Array<{
    name: string;
    summary?: string;
    facts?: string[];
    followUps?: string[];
    relationshipSignals?: RelationshipSignal;
  }>;
};

export async function ensureRunAgentTables(db: SQLite.SQLiteDatabase): Promise<void> {
  await db.execAsync(`
    CREATE TABLE IF NOT EXISTS people (
      id TEXT PRIMARY KEY NOT NULL,
      display_name TEXT NOT NULL,
      summary TEXT,
      created_at TEXT NOT NULL,
      updated_at TEXT NOT NULL,
      last_conversation_at TEXT,
      is_primary_user INTEGER NOT NULL DEFAULT 0
    );

    CREATE TABLE IF NOT EXISTS speaker_profiles (
      id TEXT PRIMARY KEY NOT NULL,
      person_id TEXT NOT NULL,
      source_key TEXT NOT NULL,
      embedding_json TEXT NOT NULL,
      embedding_model TEXT,
      sample_count INTEGER NOT NULL DEFAULT 1,
      updated_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS sessions (
      id TEXT PRIMARY KEY NOT NULL,
      started_at TEXT NOT NULL,
      ended_at TEXT,
      status TEXT NOT NULL,
      capture_mode TEXT NOT NULL DEFAULT 'live',
      source_session_id TEXT,
      review_outcome TEXT,
      transcript_sheet TEXT NOT NULL DEFAULT '',
      summary TEXT,
      analysis_json TEXT
    );

    CREATE TABLE IF NOT EXISTS session_chunks (
      id TEXT PRIMARY KEY NOT NULL,
      session_id TEXT NOT NULL,
      chunk_index INTEGER NOT NULL,
      relative_start_ms INTEGER NOT NULL,
      duration_ms INTEGER NOT NULL,
      audio_uri TEXT,
      transcript_text TEXT NOT NULL,
      speaker_bucket_key TEXT NOT NULL,
      created_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS session_turns (
      id TEXT PRIMARY KEY NOT NULL,
      session_id TEXT NOT NULL,
      chunk_index INTEGER NOT NULL,
      speaker_bucket_key TEXT NOT NULL,
      speaker_label TEXT NOT NULL,
      matched_person_id TEXT,
      transcript TEXT NOT NULL,
      relative_start_ms INTEGER NOT NULL,
      confidence REAL,
      created_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS person_memories (
      id TEXT PRIMARY KEY NOT NULL,
      person_id TEXT NOT NULL,
      memory_type TEXT NOT NULL,
      content TEXT NOT NULL,
      source_session_id TEXT NOT NULL,
      created_at TEXT NOT NULL
    );
  `);

  try {
    await db.execAsync(`ALTER TABLE sessions ADD COLUMN capture_mode TEXT NOT NULL DEFAULT 'live';`);
  } catch {}

  try {
    await db.execAsync(`ALTER TABLE sessions ADD COLUMN source_session_id TEXT;`);
  } catch {}

  try {
    await db.execAsync(`ALTER TABLE session_chunks ADD COLUMN audio_uri TEXT;`);
  } catch {}

  try {
    await db.execAsync(`ALTER TABLE people ADD COLUMN conversation_count INTEGER NOT NULL DEFAULT 0;`);
  } catch {}
}

export function cosineSimilarity(left: number[] | null, right: number[] | null): number {
  if (!left || !right || left.length === 0 || right.length === 0 || left.length !== right.length) {
    return -1;
  }

  let dot = 0;
  let leftNorm = 0;
  let rightNorm = 0;
  for (let index = 0; index < left.length; index += 1) {
    const leftValue = left[index] ?? 0;
    const rightValue = right[index] ?? 0;
    dot += leftValue * rightValue;
    leftNorm += leftValue * leftValue;
    rightNorm += rightValue * rightValue;
  }

  if (leftNorm === 0 || rightNorm === 0) {
    return -1;
  }

  return dot / Math.sqrt(leftNorm * rightNorm);
}

export function l2Normalize(vector: number[]): number[] {
  let norm = 0;
  for (let index = 0; index < vector.length; index += 1) {
    const value = vector[index] ?? 0;
    norm += value * value;
  }
  norm = Math.sqrt(norm);
  if (norm === 0) {
    return vector.slice();
  }
  const result = new Array<number>(vector.length);
  for (let index = 0; index < vector.length; index += 1) {
    result[index] = (vector[index] ?? 0) / norm;
  }
  return result;
}

export function averageEmbeddings(
  existing: number[] | null,
  existingSampleCount: number,
  fresh: number[]
): number[] {
  if (!existing || existing.length !== fresh.length || existingSampleCount <= 0) {
    return l2Normalize(fresh);
  }

  const merged = new Array<number>(existing.length);
  for (let index = 0; index < existing.length; index += 1) {
    const existingValue = existing[index] ?? 0;
    const freshValue = fresh[index] ?? 0;
    merged[index] = (existingValue * existingSampleCount + freshValue) / (existingSampleCount + 1);
  }
  return l2Normalize(merged);
}

export function summarizeDiarization(scores: number[], numSpeakers: number): {
  dominantSpeakerIndex: number;
  detectedSpeakerCount: number;
} {
  if (!Array.isArray(scores) || numSpeakers <= 0 || scores.length < numSpeakers) {
    return { dominantSpeakerIndex: 0, detectedSpeakerCount: 1 };
  }

  const totals = Array.from({ length: numSpeakers }, () => 0);
  const activeSpeakers = new Set<number>();
  const frameCount = Math.floor(scores.length / numSpeakers);

  for (let frameIndex = 0; frameIndex < frameCount; frameIndex += 1) {
    let dominantSpeaker = 0;
    let dominantScore = Number.NEGATIVE_INFINITY;

    for (let speakerIndex = 0; speakerIndex < numSpeakers; speakerIndex += 1) {
      const score = scores[frameIndex * numSpeakers + speakerIndex] ?? 0;
      totals[speakerIndex] += score;
      if (score > dominantScore) {
        dominantScore = score;
        dominantSpeaker = speakerIndex;
      }
    }

    if (dominantScore > 0.2) {
      activeSpeakers.add(dominantSpeaker);
    }
  }

  let dominantSpeakerIndex = 0;
  for (let speakerIndex = 1; speakerIndex < totals.length; speakerIndex += 1) {
    if (totals[speakerIndex] > totals[dominantSpeakerIndex]) {
      dominantSpeakerIndex = speakerIndex;
    }
  }

  return {
    dominantSpeakerIndex,
    detectedSpeakerCount: Math.max(1, activeSpeakers.size),
  };
}

export function buildSpeakerLine(turn: AgentSessionTurn): string {
  const speakerName = turn.matchedPersonName?.trim() || `Speaker ${turn.speakerBucketKey.replace("bucket_", "")}`;
  const suffix = turn.detected ? " (detected)" : "";
  return `${speakerName}${suffix}: ${turn.transcript.trim()}`;
}

export function buildTranscriptSheet(turns: AgentSessionTurn[]): string {
  return turns
    .slice()
    .sort((left, right) => left.relativeStartMs - right.relativeStartMs)
    .map((turn) => buildSpeakerLine(turn))
    .join("\n");
}

export type PriorPersonContext = {
  name: string;
  priorSummary: string | null;
  priorFacts: string[];
  openFollowUps: string[];
  conversationCount: number;
  recentSignals: StoredRelationshipSignal[];
};

export type AnswerResponseMode = "normal" | "rizz" | "joke" | "roast";

function summarizeRecentSignals(signals: StoredRelationshipSignal[]): {
  averageAffinity: number | null;
  dominantTone: string | null;
  recentTopics: string[];
} {
  if (signals.length === 0) {
    return { averageAffinity: null, dominantTone: null, recentTopics: [] };
  }

  let affinitySum = 0;
  let affinityCount = 0;
  const toneCounts = new Map<string, number>();
  const topicSet = new Set<string>();

  for (const signal of signals) {
    if (typeof signal.affinity === "number" && !Number.isNaN(signal.affinity)) {
      affinitySum += signal.affinity;
      affinityCount += 1;
    }
    const tone = signal.tone?.trim();
    if (tone) {
      toneCounts.set(tone, (toneCounts.get(tone) ?? 0) + 1);
    }
    for (const topic of signal.topics) {
      const trimmed = topic.trim();
      if (trimmed) {
        topicSet.add(trimmed);
      }
    }
  }

  let dominantTone: string | null = null;
  let dominantCount = 0;
  for (const [tone, count] of toneCounts.entries()) {
    if (count > dominantCount) {
      dominantTone = tone;
      dominantCount = count;
    }
  }

  return {
    averageAffinity: affinityCount > 0 ? affinitySum / affinityCount : null,
    dominantTone,
    recentTopics: Array.from(topicSet).slice(0, 8),
  };
}

function formatPriorContextBlock(priorContext: PriorPersonContext[]): string {
  const entries = priorContext.filter(
    (entry) =>
      (entry.priorSummary?.trim().length ?? 0) > 0 ||
      entry.priorFacts.length > 0 ||
      entry.openFollowUps.length > 0 ||
      entry.conversationCount > 0 ||
      entry.recentSignals.length > 0
  );
  if (entries.length === 0) {
    return "";
  }

  const blocks = entries.map((entry) => {
    const lines: string[] = [`- ${entry.name}`];
    if (entry.conversationCount > 0) {
      lines.push(`  Prior conversations: ${entry.conversationCount}`);
    }
    const { averageAffinity, dominantTone, recentTopics } = summarizeRecentSignals(entry.recentSignals);
    if (averageAffinity !== null || dominantTone || recentTopics.length > 0) {
      const parts: string[] = [];
      if (averageAffinity !== null) {
        parts.push(`affinity ${averageAffinity.toFixed(1)}/5`);
      }
      if (dominantTone) {
        parts.push(`tone ${dominantTone}`);
      }
      if (recentTopics.length > 0) {
        parts.push(`recent topics: ${recentTopics.join(", ")}`);
      }
      lines.push(`  Relationship signals: ${parts.join("; ")}`);
    }
    if (entry.priorSummary?.trim()) {
      lines.push(`  Prior summary: ${entry.priorSummary.trim()}`);
    }
    if (entry.priorFacts.length > 0) {
      lines.push("  Known facts:");
      for (const fact of entry.priorFacts) {
        lines.push(`    - ${fact}`);
      }
    }
    if (entry.openFollowUps.length > 0) {
      lines.push("  Open follow-ups:");
      for (const followUp of entry.openFollowUps) {
        lines.push(`    - ${followUp}`);
      }
    }
    return lines.join("\n");
  });

  return "\n\nPrior memory for these people (from previous conversations):\n" + blocks.join("\n");
}

export function buildGemmaAnalysisMessages(
  transcriptSheet: string,
  peopleNames: string[],
  priorContext: PriorPersonContext[] = []
): CactusLMMessage[] {
  const knownPeopleLine = peopleNames.length > 0 ? peopleNames.join(", ") : "Unknown";
  const priorContextBlock = formatPriorContextBlock(priorContext);
  return [
    {
      role: "system",
      content:
        "You analyze a conversation transcript from a private local social assistant. Respond with JSON only. " +
        'Use this schema: {"sessionSummary":"string","people":[{"name":"string","summary":"string","facts":["string"],"followUps":["string"],"relationshipSignals":{"tone":"warm|neutral|formal|tense","affinity":1-5,"topics":["string"]}}]}. ' +
        "The per-person 'summary' must be a rolling relationship summary: if a prior summary is provided for that person, integrate it with new information from this transcript into one coherent updated summary. If no prior summary is provided, write a fresh one. " +
        "For 'facts', return only NEW facts learned in this conversation — do not repeat facts already listed under Known facts for that person. " +
        "For 'followUps', return open items raised in THIS conversation; do not repeat prior follow-ups unless they were re-raised. " +
        "For 'relationshipSignals', judge the tone of the interaction (warm, neutral, formal, or tense), rate affinity on a 1-5 scale (1 = distant, 5 = very close), and list up to 5 key topics discussed in this conversation. Base these only on the current transcript. " +
        "Keep facts concrete, short, and useful.",
    },
    {
      role: "user",
      content:
        `Known speaker names: ${knownPeopleLine}` +
        priorContextBlock +
        "\n\nTranscript:\n" +
        transcriptSheet +
        "\n\nExtract useful relationship-memory information for each person mentioned in the transcript.",
    },
  ];
}

export function buildGemmaResponseMessages(
  question: string,
  detectedSpeakerName: string | null,
  priorContext: PriorPersonContext[] = [],
  mode: AnswerResponseMode = "normal"
): CactusLMMessage[] {
  const speakerLine = detectedSpeakerName?.trim() || "Unknown speaker";
  const priorContextBlock = formatPriorContextBlock(priorContext);
  const modeInstruction =
    mode === "rizz"
      ? "Reply with bold, smooth confidence. If someone is teasing, dismiss it with a sharp, self-assured comeback that still sounds socially intelligent, not reckless. Keep it crisp."
      : mode === "joke"
        ? "Reply with playful sarcasm or a light self-aware joke when it fits. Keep it witty, quick, and socially safe rather than mean."
        : mode === "roast"
          ? "Reply with a brutal, cutting comeback when someone is mocking or joking at the user's expense. Make it sharp, memorable, and confident, but avoid threats or slurs. Keep it short and devastating."
        : "Reply in a balanced, natural, socially intelligent tone.";

  return [
    {
      role: "system",
      content:
        "You are JARVIS, a fast local social intelligence assistant. " +
        "A private earpiece user will hear your reply and use it in a live conversation. " +
        "Answer quickly, clearly, and naturally. " +
        "If memory about the detected speaker is provided, use it only when relevant. " +
        "Do not mention embeddings, transcripts, databases, prompts, or internal reasoning. " +
        "Keep the answer short and practical, usually 1 to 3 sentences. " +
        modeInstruction,
    },
    {
      role: "user",
      content:
        `Detected speaker: ${speakerLine}` +
        priorContextBlock +
        "\n\nQuestion:\n" +
        question.trim() +
        `\n\nMode: ${mode}` +
        "\n\nGive the best spoken reply for the earpiece user right now.",
    },
  ];
}

export function tryParseAnalysisJson(rawText: string): RunAgentAnalysis | null {
  const trimmed = rawText.trim();
  if (!trimmed) {
    return null;
  }

  try {
    return JSON.parse(trimmed) as RunAgentAnalysis;
  } catch {}

  let start = -1;
  let depth = 0;
  for (let index = 0; index < trimmed.length; index += 1) {
    const char = trimmed[index];
    if (char === "{") {
      if (start === -1) {
        start = index;
      }
      depth += 1;
    } else if (char === "}") {
      depth -= 1;
      if (depth === 0 && start !== -1) {
        const candidate = trimmed.slice(start, index + 1);
        try {
          return JSON.parse(candidate) as RunAgentAnalysis;
        } catch {}
      }
    }
  }

  return null;
}

export async function provisionDownloadedGemmaRuntime(
  gemmaZipUri: string,
  onProgress?: (progress: number) => void
): Promise<string> {
  if (!FileSystem.documentDirectory) {
    throw new Error("Local storage is unavailable on this device.");
  }

  const existing = await FileSystem.getInfoAsync(RUN_AGENT_GEMMA_CONFIG_URI);
  if (existing.exists) {
    onProgress?.(1);
    return stripFileScheme(RUN_AGENT_GEMMA_RUNTIME_DIR);
  }

  const sourceInfo = await FileSystem.getInfoAsync(gemmaZipUri);
  if (!sourceInfo.exists) {
    throw new Error("Gemma 4 is not downloaded on this device yet.");
  }

  await FileSystem.makeDirectoryAsync(`${FileSystem.documentDirectory}runtime-models`, { intermediates: true });
  await FileSystem.deleteAsync(RUN_AGENT_GEMMA_RUNTIME_DIR, { idempotent: true });
  await FileSystem.makeDirectoryAsync(RUN_AGENT_GEMMA_RUNTIME_DIR, { intermediates: true });
  onProgress?.(0.2);

  try {
    const zipArchive = await import("react-native-zip-archive");
    await zipArchive.unzip(stripFileScheme(gemmaZipUri), stripFileScheme(RUN_AGENT_GEMMA_RUNTIME_DIR));
  } catch (error) {
    const message = error instanceof Error ? error.message : "Unknown unzip error";
    throw new Error(`Could not prepare the local Gemma runtime: ${message}`);
  }

  onProgress?.(1);
  const configInfo = await FileSystem.getInfoAsync(RUN_AGENT_GEMMA_CONFIG_URI);
  if (!configInfo.exists) {
    throw new Error("Gemma 4 was prepared, but the runtime files look incomplete.");
  }

  return stripFileScheme(RUN_AGENT_GEMMA_RUNTIME_DIR);
}
