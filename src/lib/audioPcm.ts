import { File } from "expo-file-system";

export type ParsedWavPcm = {
  pcmBytes: number[];
  sampleRate: number;
  numChannels: number;
  bitsPerSample: number;
  durationMs: number;
};

function readFourCC(bytes: Uint8Array, offset: number): string {
  return String.fromCharCode(bytes[offset], bytes[offset + 1], bytes[offset + 2], bytes[offset + 3]);
}

function readUInt32LE(bytes: Uint8Array, offset: number): number {
  return (
    bytes[offset] |
    (bytes[offset + 1] << 8) |
    (bytes[offset + 2] << 16) |
    (bytes[offset + 3] << 24)
  ) >>> 0;
}

function readUInt16LE(bytes: Uint8Array, offset: number): number {
  return bytes[offset] | (bytes[offset + 1] << 8);
}

export function stripFileScheme(uri: string): string {
  return uri.replace(/^file:\/\//, "");
}

export async function parsePcm16Mono16kWav(audioUri: string): Promise<ParsedWavPcm> {
  const audioFile = new File(audioUri);
  const bytes = await audioFile.bytes();

  if (bytes.length < 44) {
    throw new Error("Saved recording is too small to be a valid WAV file.");
  }

  if (readFourCC(bytes, 0) !== "RIFF" || readFourCC(bytes, 8) !== "WAVE") {
    throw new Error("Saved recording is not a RIFF/WAVE file.");
  }

  let offset = 12;
  let fmtFound = false;
  let dataFound = false;
  let audioFormat = 0;
  let numChannels = 0;
  let sampleRate = 0;
  let bitsPerSample = 0;
  let pcmBytes: Uint8Array | null = null;

  while (offset + 8 <= bytes.length) {
    const chunkId = readFourCC(bytes, offset);
    const chunkSize = readUInt32LE(bytes, offset + 4);
    const chunkDataStart = offset + 8;
    const chunkDataEnd = chunkDataStart + chunkSize;

    if (chunkDataEnd > bytes.length) {
      throw new Error("Saved recording has a malformed WAV chunk layout.");
    }

    if (chunkId === "fmt ") {
      if (chunkSize < 16) {
        throw new Error("Saved recording has an invalid fmt chunk.");
      }

      fmtFound = true;
      audioFormat = readUInt16LE(bytes, chunkDataStart);
      numChannels = readUInt16LE(bytes, chunkDataStart + 2);
      sampleRate = readUInt32LE(bytes, chunkDataStart + 4);
      bitsPerSample = readUInt16LE(bytes, chunkDataStart + 14);
    } else if (chunkId === "data") {
      dataFound = true;
      pcmBytes = bytes.slice(chunkDataStart, chunkDataEnd);
    }

    offset = chunkDataEnd + (chunkSize % 2);
  }

  if (!fmtFound || !dataFound || !pcmBytes) {
    throw new Error("Saved recording is missing WAV fmt/data chunks.");
  }

  if (audioFormat !== 1) {
    throw new Error("Saved recording must be PCM WAV.");
  }

  if (numChannels !== 1) {
    throw new Error("Saved recording must be mono.");
  }

  if (sampleRate !== 16000) {
    throw new Error(`Saved recording must be 16 kHz for local processing. Found ${sampleRate} Hz.`);
  }

  if (bitsPerSample !== 16) {
    throw new Error("Saved recording must be 16-bit PCM.");
  }

  return {
    pcmBytes: Array.from(pcmBytes),
    sampleRate,
    numChannels,
    bitsPerSample,
    durationMs: (pcmBytes.length / 2 / sampleRate) * 1000,
  };
}

export async function extractPcm16Mono16kFromWav(audioUri: string): Promise<number[]> {
  return (await parsePcm16Mono16kWav(audioUri)).pcmBytes;
}

function writeAscii(target: Uint8Array, offset: number, value: string) {
  for (let index = 0; index < value.length; index += 1) {
    target[offset + index] = value.charCodeAt(index);
  }
}

function writeUInt32LE(target: Uint8Array, offset: number, value: number) {
  target[offset] = value & 0xff;
  target[offset + 1] = (value >>> 8) & 0xff;
  target[offset + 2] = (value >>> 16) & 0xff;
  target[offset + 3] = (value >>> 24) & 0xff;
}

function writeUInt16LE(target: Uint8Array, offset: number, value: number) {
  target[offset] = value & 0xff;
  target[offset + 1] = (value >>> 8) & 0xff;
}

export function buildPcm16Mono16kWavBytes(pcmBytes: number[] | Uint8Array): Uint8Array {
  const pcm = pcmBytes instanceof Uint8Array ? pcmBytes : Uint8Array.from(pcmBytes);
  const wav = new Uint8Array(44 + pcm.length);
  const byteRate = 16_000 * 1 * 16 / 8;
  const blockAlign = 1 * 16 / 8;

  writeAscii(wav, 0, "RIFF");
  writeUInt32LE(wav, 4, 36 + pcm.length);
  writeAscii(wav, 8, "WAVE");
  writeAscii(wav, 12, "fmt ");
  writeUInt32LE(wav, 16, 16);
  writeUInt16LE(wav, 20, 1);
  writeUInt16LE(wav, 22, 1);
  writeUInt32LE(wav, 24, 16_000);
  writeUInt32LE(wav, 28, byteRate);
  writeUInt16LE(wav, 32, blockAlign);
  writeUInt16LE(wav, 34, 16);
  writeAscii(wav, 36, "data");
  writeUInt32LE(wav, 40, pcm.length);
  wav.set(pcm, 44);

  return wav;
}

export async function writePcm16Mono16kWav(audioUri: string, pcmBytes: number[] | Uint8Array): Promise<void> {
  const audioFile = new File(audioUri);
  audioFile.create({
    intermediates: true,
    overwrite: true,
  });
  audioFile.write(buildPcm16Mono16kWavBytes(pcmBytes));
}
