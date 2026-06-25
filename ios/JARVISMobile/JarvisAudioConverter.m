#import <React/RCTBridgeModule.h>

@interface RCT_EXTERN_MODULE(JarvisAudioConverter, NSObject)

RCT_EXTERN_METHOD(
  splitAudioIntoChunks:(NSString *)inputPath
  outputDirectory:(NSString *)outputDirectory
  chunkDurationSeconds:(nonnull NSNumber *)chunkDurationSeconds
  resolver:(RCTPromiseResolveBlock)resolve
  rejecter:(RCTPromiseRejectBlock)reject
)

RCT_EXTERN_METHOD(
  transcodeToMono16kWav:(NSString *)inputPath
  outputPath:(NSString *)outputPath
  resolver:(RCTPromiseResolveBlock)resolve
  rejecter:(RCTPromiseRejectBlock)reject
)

@end
