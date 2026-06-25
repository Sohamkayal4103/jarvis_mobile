import { NativeModules, Platform } from "react-native";
import { stripFileScheme } from "./audioPcm";

type JarvisAudioConverterModule = {
  transcodeToMono16kWav(inputPath: string, outputPath: string): Promise<string>;
  splitAudioIntoChunks(inputPath: string, outputDirectory: string, chunkDurationSeconds: number): Promise<
    Array<{ uri: string; relativeStartMs: number }>
  >;
};

const { JarvisAudioConverter } = NativeModules as {
  JarvisAudioConverter?: JarvisAudioConverterModule;
};

export async function transcodeAudioToMono16kWav(inputUri: string, outputUri: string): Promise<void> {
  if (Platform.OS !== "ios") {
    throw new Error("Local audio normalization is currently implemented on iPhone only.");
  }

  if (!JarvisAudioConverter?.transcodeToMono16kWav) {
    throw new Error(
      "Local audio normalization is not available in the current app build yet. Rebuild the iOS app so the local audio converter is included."
    );
  }

  await JarvisAudioConverter.transcodeToMono16kWav(
    stripFileScheme(inputUri),
    stripFileScheme(outputUri)
  );
}

export async function splitImportedAudioIntoReplayChunks(
  inputUri: string,
  outputDirectoryUri: string,
  chunkDurationSeconds: number
): Promise<Array<{ uri: string; relativeStartMs: number }>> {
  if (Platform.OS !== "ios") {
    throw new Error("Imported-audio chunking is currently implemented on iPhone only.");
  }

  if (!JarvisAudioConverter?.splitAudioIntoChunks) {
    throw new Error(
      "Imported-audio chunking is not available in the current app build yet. Rebuild the iOS app so the local audio converter is included."
    );
  }

  return JarvisAudioConverter.splitAudioIntoChunks(
    stripFileScheme(inputUri),
    stripFileScheme(outputDirectoryUri),
    chunkDurationSeconds
  );
}
