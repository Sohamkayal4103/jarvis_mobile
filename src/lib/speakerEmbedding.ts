import * as FileSystem from "expo-file-system/legacy";
import { extractPcm16Mono16kFromWav, stripFileScheme } from "./audioPcm";

export const BUNDLED_SPEAKER_MODEL_SLUG = "wespeaker-voxceleb-resnet34-lm";
export const BUNDLED_SPEAKER_MODEL_LABEL = "WeSpeaker ResNet34-LM";
export const BUNDLED_SPEAKER_MODEL_SIZE_LABEL = "12.3 MB";

// The WeSpeaker model (~12 MB) is downloaded on first launch instead of being committed to
// the repo — the zip is gitignored (see .gitignore `assets/models/`) so it never gets pushed.
// Host the file anywhere public (uploading it as a GitHub Release asset on this repo is the
// simplest option) and point to it here, or set EXPO_PUBLIC_SPEAKER_MODEL_URL in your environment.
export const SPEAKER_MODEL_DOWNLOAD_URL = process.env.EXPO_PUBLIC_SPEAKER_MODEL_URL ?? "";

const BUNDLED_MODELS_DIR_URI = `${FileSystem.documentDirectory ?? ""}bundled-models`;
const BUNDLED_SPEAKER_MODEL_DIR_URI = `${BUNDLED_MODELS_DIR_URI}/${BUNDLED_SPEAKER_MODEL_SLUG}`;
const BUNDLED_SPEAKER_MODEL_CONFIG_URI = `${BUNDLED_SPEAKER_MODEL_DIR_URI}/config.txt`;
const BUNDLED_SPEAKER_MODEL_ZIP_URI = `${BUNDLED_MODELS_DIR_URI}/${BUNDLED_SPEAKER_MODEL_SLUG}.zip`;

export type SpeakerProvisionResult = {
  modelPath: string;
  modelUri: string;
  configUri: string;
};

export type SpeakerEmbeddingResult = {
  embedding: number[];
  totalTimeMs: number;
  ramUsageMb: number;
  modelPath: string;
};

function toUserFacingNativeError(error: unknown): Error {
  const message = error instanceof Error ? error.message : "Unknown native error";

  if (
    message.includes("TurboModule") ||
    message.includes("Nitro") ||
    message.includes("native module") ||
    message.includes("development build") ||
    message.includes("not available in Expo Go")
  ) {
    return new Error("Voiceprint embedding requires an Expo development build, not Expo Go.");
  }

  return new Error(message);
}

export async function provisionBundledSpeakerModel(
  onProgress?: (progress: number) => void
): Promise<SpeakerProvisionResult> {
  if (!FileSystem.documentDirectory) {
    throw new Error("Local storage is unavailable on this device.");
  }

  const existing = await FileSystem.getInfoAsync(BUNDLED_SPEAKER_MODEL_CONFIG_URI);
  if (existing.exists) {
    onProgress?.(1);
    return {
      modelPath: stripFileScheme(BUNDLED_SPEAKER_MODEL_DIR_URI),
      modelUri: BUNDLED_SPEAKER_MODEL_DIR_URI,
      configUri: BUNDLED_SPEAKER_MODEL_CONFIG_URI,
    };
  }

  await FileSystem.makeDirectoryAsync(BUNDLED_MODELS_DIR_URI, { intermediates: true });
  onProgress?.(0.1);

  if (!SPEAKER_MODEL_DOWNLOAD_URL) {
    throw new Error(
      "No speaker-model download URL is configured. Host wespeaker-voxceleb-resnet34-lm-int4.zip " +
        "(e.g. as a GitHub Release asset on this repo) and set EXPO_PUBLIC_SPEAKER_MODEL_URL, or hardcode " +
        "SPEAKER_MODEL_DOWNLOAD_URL in src/lib/speakerEmbedding.ts."
    );
  }

  await FileSystem.deleteAsync(BUNDLED_SPEAKER_MODEL_DIR_URI, { idempotent: true });
  await FileSystem.makeDirectoryAsync(BUNDLED_SPEAKER_MODEL_DIR_URI, { intermediates: true });
  await FileSystem.deleteAsync(BUNDLED_SPEAKER_MODEL_ZIP_URI, { idempotent: true });

  const download = await FileSystem.downloadAsync(
    SPEAKER_MODEL_DOWNLOAD_URL,
    BUNDLED_SPEAKER_MODEL_ZIP_URI
  );
  if (download.status !== 200) {
    await FileSystem.deleteAsync(BUNDLED_SPEAKER_MODEL_ZIP_URI, { idempotent: true });
    throw new Error(
      `Could not download the speaker model (HTTP ${download.status}). Check SPEAKER_MODEL_DOWNLOAD_URL.`
    );
  }
  onProgress?.(0.6);

  try {
    const zipArchive = await import("react-native-zip-archive");
    await zipArchive.unzip(
      stripFileScheme(BUNDLED_SPEAKER_MODEL_ZIP_URI),
      stripFileScheme(BUNDLED_SPEAKER_MODEL_DIR_URI)
    );
  } catch (error) {
    throw toUserFacingNativeError(error);
  } finally {
    await FileSystem.deleteAsync(BUNDLED_SPEAKER_MODEL_ZIP_URI, { idempotent: true });
  }

  onProgress?.(1);

  const configInfo = await FileSystem.getInfoAsync(BUNDLED_SPEAKER_MODEL_CONFIG_URI);
  if (!configInfo.exists) {
    throw new Error("Bundled speaker model was extracted, but the model files look incomplete.");
  }

  return {
    modelPath: stripFileScheme(BUNDLED_SPEAKER_MODEL_DIR_URI),
    modelUri: BUNDLED_SPEAKER_MODEL_DIR_URI,
    configUri: BUNDLED_SPEAKER_MODEL_CONFIG_URI,
  };
}

export async function buildSpeakerEmbeddingFromAudio(
  audioUri: string,
  onProgress?: (progress: number) => void
): Promise<SpeakerEmbeddingResult> {
  if (!audioUri) {
    throw new Error("No enrollment audio was provided.");
  }

  const provisioned = await provisionBundledSpeakerModel((progress) => {
    onProgress?.(progress * 0.6);
  });

  const configInfo = await FileSystem.getInfoAsync(provisioned.configUri);
  if (!configInfo.exists) {
    throw new Error("Bundled speaker model is missing config.txt after provisioning.");
  }

  onProgress?.(0.7);
  const pcmBytes = await extractPcm16Mono16kFromWav(audioUri);
  onProgress?.(0.82);

  let cactusAudio: { embedSpeaker: (args: { audio: string | number[] }) => Promise<any>; destroy: () => Promise<void> } | null = null;

  try {
    const cactusModule = await import("cactus-react-native");
    cactusAudio = new cactusModule.CactusAudio({
      model: provisioned.modelPath,
      options: {
        quantization: "int4",
        pro: false,
      },
    });

    const result = await cactusAudio.embedSpeaker({ audio: pcmBytes });
    onProgress?.(1);

    if (!result.success || !Array.isArray(result.embedding)) {
      throw new Error(result.error || "Cactus could not create a speaker embedding.");
    }

    return {
      embedding: result.embedding,
      totalTimeMs: result.totalTimeMs,
      ramUsageMb: result.ramUsageMb,
      modelPath: provisioned.modelPath,
    };
  } catch (error) {
    throw toUserFacingNativeError(error);
  } finally {
    await cactusAudio?.destroy();
  }
}
