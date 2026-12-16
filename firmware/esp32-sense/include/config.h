// Compile-time constants. Secrets (WiFi, MQTT, MinIO) are injected as
// preprocessor defines from platformio.ini's build_flags — see
// .env.esp32.example for the full list of ESP32_* env vars that feed them.
#pragma once

#include <cstddef>
#include <cstdint>

// --- Audio format (project-wide constant, matches the Pi scripts) ---------
constexpr uint32_t kSampleRateHz = 16000;
constexpr int kBitsPerSample = 16;
constexpr int kChannels = 1;

// XIAO ESP32S3 Sense onboard PDM microphone pins.
constexpr int kPdmClkPin = 42;
constexpr int kPdmDataPin = 41;

// XIAO ESP32S3 Sense onboard SD card slot (SPI mode).
constexpr int kSdCsPin = 21;

// --- Ring buffer / recording ------------------------------------------------
// Mirrors the Pi's BUFFER_SECONDS / POST_TRIGGER_MINUTES defaults.
constexpr float kPreTriggerSeconds = 3.0f;
constexpr float kPostTriggerSeconds = 6.0f;
// Extra headroom in the clip buffer so a slightly-late post-trigger read
// never overruns the allocation.
constexpr float kClipBufferMarginSeconds = 1.0f;

constexpr size_t kBytesPerSample = kBitsPerSample / 8;
constexpr size_t kBytesPerSecond = kSampleRateHz * kBytesPerSample * kChannels;
constexpr size_t kRingBufferBytes =
    static_cast<size_t>(kPreTriggerSeconds * kBytesPerSecond);
constexpr size_t kClipBufferBytes = static_cast<size_t>(
    (kPreTriggerSeconds + kPostTriggerSeconds + kClipBufferMarginSeconds) *
    kBytesPerSecond);

// PDM read chunk size — small enough for responsive trigger handling, large
// enough to avoid excessive per-call overhead.
constexpr size_t kPdmReadChunkBytes = 1024;

constexpr const char *kRecordingsDir = "/recordings";
// In-progress recordings are written as "<name>.wav.tmp" and renamed to
// "<name>.wav" only after a clean close, so a crash mid-write can never leave
// a half-written file for the upload scanner to pick up.
constexpr const char *kTempSuffix = ".tmp";

// --- Networking / MQTT ------------------------------------------------------
#ifndef MQTT_PORT
#define MQTT_PORT 1883
#endif

// --- Upload ------------------------------------------------------------------
// Any message on this topic uploads everything on the SD card to MinIO.
constexpr const char *kMqttUploadTopic = "doorbell-detector/upload";
constexpr uint32_t kNtpResyncIntervalMs = 6UL * 60 * 60 * 1000; // 6 hours

// --- S3 / MinIO --------------------------------------------------------------
constexpr const char *kS3Service = "s3";
constexpr const char *kS3KeyPrefix = "esp32-recordings";

// --- OTA ---------------------------------------------------------------------
// Device topics are "<prefix><DEVICE_ID>/ota" (update requests, payload
// "<version> <md5hex>") and "<prefix><DEVICE_ID>/status" (retained state).
constexpr const char *kMqttDeviceTopicPrefix = "doorbell/";
// A freshly OTA'd image that hasn't reached the MQTT broker within this long
// is marked invalid and the bootloader falls back to the previous one.
constexpr uint32_t kOtaConfirmTimeoutMs = 5 * 60 * 1000;
// Images are fetched from "<prefix>/<DEVICE_ID>/<version>.bin"; the prefix is
// ESP32_MINIO_FIRMWARE_PREFIX, or this when that is unset. Kept outside
// raw/, which is Label Studio's source storage.
constexpr const char *kDefaultFirmwarePrefix = "doorbell-detector/firmware";

// On-device model policy: 2 s context, one score every 500 ms.
constexpr float kDetectionThreshold = 0.5f;
constexpr uint32_t kDetectionCooldownMs = 10000;
constexpr const char* kMqttDetectionTopic = "doorbell/detected";
// Retained detector heartbeat on "<prefix><DEVICE_ID>/detector"; a change of
// state is published immediately.
constexpr uint32_t kDetectorReportIntervalMs = 60 * 1000;
