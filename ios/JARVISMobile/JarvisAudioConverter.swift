import AVFoundation
import Foundation
import React

@objc(JarvisAudioConverter)
class JarvisAudioConverter: NSObject {
  @objc
  static func requiresMainQueueSetup() -> Bool {
    false
  }

  @objc(splitAudioIntoChunks:outputDirectory:chunkDurationSeconds:resolver:rejecter:)
  func splitAudioIntoChunks(
    _ inputPath: String,
    outputDirectory: String,
    chunkDurationSeconds: NSNumber,
    resolver resolve: @escaping RCTPromiseResolveBlock,
    rejecter reject: @escaping RCTPromiseRejectBlock
  ) {
    DispatchQueue.global(qos: .userInitiated).async {
      do {
        let chunks = try Self.split(
          inputPath: inputPath,
          outputDirectory: outputDirectory,
          chunkDurationSeconds: chunkDurationSeconds.doubleValue
        )
        resolve(chunks)
      } catch {
        reject("AUDIO_CONVERSION_FAILED", error.localizedDescription, error)
      }
    }
  }

  @objc(transcodeToMono16kWav:outputPath:resolver:rejecter:)
  func transcodeToMono16kWav(
    _ inputPath: String,
    outputPath: String,
    resolver resolve: @escaping RCTPromiseResolveBlock,
    rejecter reject: @escaping RCTPromiseRejectBlock
  ) {
    DispatchQueue.global(qos: .userInitiated).async {
      do {
        try Self.transcodeToWav(inputPath: inputPath, outputPath: outputPath)
        resolve(outputPath)
      } catch {
        reject("AUDIO_TRANSCODE_FAILED", error.localizedDescription, error)
      }
    }
  }

  private static func split(
    inputPath: String,
    outputDirectory: String,
    chunkDurationSeconds: Double
  ) throws -> [[String: Any]] {
    let fileManager = FileManager.default
    let inputURL = URL(fileURLWithPath: inputPath)
    let outputDirectoryURL = URL(fileURLWithPath: outputDirectory, isDirectory: true)

    guard fileManager.fileExists(atPath: inputURL.path) else {
      throw AudioConversionError("Imported audio file is missing.")
    }

    try fileManager.createDirectory(
      at: outputDirectoryURL,
      withIntermediateDirectories: true
    )

    let existingFiles = try fileManager.contentsOfDirectory(
      at: outputDirectoryURL,
      includingPropertiesForKeys: nil
    )
    for existingFile in existingFiles {
      try? fileManager.removeItem(at: existingFile)
    }

    let asset = AVURLAsset(url: inputURL)
    let durationSeconds = CMTimeGetSeconds(asset.duration)
    guard durationSeconds.isFinite, durationSeconds > 0 else {
      throw AudioConversionError("Imported audio has no readable duration.")
    }

    let audioTracks = asset.tracks(withMediaType: .audio)
    guard !audioTracks.isEmpty else {
      throw AudioConversionError("Imported file does not contain an audio track.")
    }

    let safeChunkDuration = max(1, chunkDurationSeconds)
    let preferredTimescale: CMTimeScale = 600
    var chunkResults: [[String: Any]] = []
    var chunkIndex = 0
    var startSeconds = 0.0

    while startSeconds < durationSeconds {
      let endSeconds = min(durationSeconds, startSeconds + safeChunkDuration)
      let outputURL = outputDirectoryURL.appendingPathComponent(
        String(format: "chunk-%04d.m4a", chunkIndex)
      )

      if fileManager.fileExists(atPath: outputURL.path) {
        try? fileManager.removeItem(at: outputURL)
      }

      guard let exportSession = AVAssetExportSession(asset: asset, presetName: AVAssetExportPresetAppleM4A) else {
        throw AudioConversionError("Could not create the local audio chunk exporter.")
      }

      exportSession.outputURL = outputURL
      exportSession.outputFileType = .m4a
      exportSession.timeRange = CMTimeRange(
        start: CMTime(seconds: startSeconds, preferredTimescale: preferredTimescale),
        duration: CMTime(seconds: endSeconds - startSeconds, preferredTimescale: preferredTimescale)
      )
      exportSession.shouldOptimizeForNetworkUse = false

      let semaphore = DispatchSemaphore(value: 0)
      exportSession.exportAsynchronously {
        semaphore.signal()
      }
      semaphore.wait()

      switch exportSession.status {
      case .completed:
        chunkResults.append([
          "uri": outputURL.absoluteString,
          "relativeStartMs": Int((startSeconds * 1000).rounded())
        ])
      case .failed:
        let details = exportSession.error?.localizedDescription ?? "Unknown export error."
        throw AudioConversionError("Could not split the imported audio for replay. \(details)")
      case .cancelled:
        throw AudioConversionError("Audio chunk export was cancelled.")
      default:
        let details = exportSession.error?.localizedDescription ?? "Unexpected exporter state."
        throw AudioConversionError("Audio chunk export did not finish cleanly. \(details)")
      }

      startSeconds = endSeconds
      chunkIndex += 1
    }

    guard !chunkResults.isEmpty else {
      throw AudioConversionError("No replay chunks were created from the imported audio.")
    }

    return chunkResults
  }

  private static func transcodeToWav(inputPath: String, outputPath: String) throws {
    let fileManager = FileManager.default
    let inputURL = URL(fileURLWithPath: inputPath)
    let outputURL = URL(fileURLWithPath: outputPath)

    guard fileManager.fileExists(atPath: inputURL.path) else {
      throw AudioConversionError("Audio file is missing.")
    }

    try fileManager.createDirectory(
      at: outputURL.deletingLastPathComponent(),
      withIntermediateDirectories: true
    )

    if fileManager.fileExists(atPath: outputURL.path) {
      try? fileManager.removeItem(at: outputURL)
    }

    let inputFile = try AVAudioFile(forReading: inputURL)
    guard let outputFormat = AVAudioFormat(
      commonFormat: .pcmFormatInt16,
      sampleRate: 16_000,
      channels: 1,
      interleaved: true
    ) else {
      throw AudioConversionError("Could not create the target WAV format.")
    }

    guard let converter = AVAudioConverter(from: inputFile.processingFormat, to: outputFormat) else {
      throw AudioConversionError("Could not create the local audio converter.")
    }

    let outputFile = try AVAudioFile(
      forWriting: outputURL,
      settings: outputFormat.settings,
      commonFormat: .pcmFormatInt16,
      interleaved: true
    )

    let inputCapacity = AVAudioFrameCount(max(1, Int(inputFile.processingFormat.sampleRate)))
    guard let inputBuffer = AVAudioPCMBuffer(
      pcmFormat: inputFile.processingFormat,
      frameCapacity: inputCapacity
    ) else {
      throw AudioConversionError("Could not create the source audio buffer.")
    }

    let outputCapacity = AVAudioFrameCount(max(1, Int(outputFormat.sampleRate)))
    guard let outputBuffer = AVAudioPCMBuffer(
      pcmFormat: outputFormat,
      frameCapacity: outputCapacity
    ) else {
      throw AudioConversionError("Could not create the destination audio buffer.")
    }

    var didReachEnd = false

    while true {
      outputBuffer.frameLength = 0
      var conversionError: NSError?

      let status = converter.convert(to: outputBuffer, error: &conversionError) { _, outStatus in
        if didReachEnd {
          outStatus.pointee = .endOfStream
          return nil
        }

        do {
          try inputFile.read(into: inputBuffer)
          if inputBuffer.frameLength == 0 {
            didReachEnd = true
            outStatus.pointee = .endOfStream
            return nil
          }

          outStatus.pointee = .haveData
          return inputBuffer
        } catch {
          didReachEnd = true
          outStatus.pointee = .noDataNow
          return nil
        }
      }

      if let conversionError {
        throw AudioConversionError(
          "Could not convert the recorded audio into a local WAV chunk. \(conversionError.localizedDescription)"
        )
      }

      if outputBuffer.frameLength > 0 {
        try outputFile.write(from: outputBuffer)
      }

      switch status {
      case .haveData, .inputRanDry:
        if didReachEnd && outputBuffer.frameLength == 0 {
          return
        }
      case .endOfStream:
        return
      case .error:
        throw AudioConversionError("The local audio conversion ended with an unknown error.")
      @unknown default:
        throw AudioConversionError("The local audio conversion ended in an unexpected state.")
      }
    }
  }
}

private struct AudioConversionError: LocalizedError {
  let message: String

  init(_ message: String) {
    self.message = message
  }

  var errorDescription: String? {
    message
  }
}
