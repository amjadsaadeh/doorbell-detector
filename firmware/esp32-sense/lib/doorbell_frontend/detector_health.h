#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdio>

namespace doorbell {
// Inference runs every 500 ms. Saving a clip blocks capture and then costs a
// new 2 s warm-up, so a shorter limit would report normal recordings.
constexpr uint32_t kDetectorStallMs = 10000;

struct DetectorHealth {
  uint32_t inferences = 0;        // successful, since boot
  uint32_t errors = 0;            // failed Invoke() calls, since boot
  uint32_t gaps = 0;              // audio discontinuities, since boot
  uint32_t last_inference_ms = 0; // valid once inferences > 0
  uint32_t inference_us = 0;      // duration of the last one
  float max_score = 0;            // since the last report
  int audio_range = 0;            // max - min sample since the last report
};

// Uptime is millis(), so boot counts as the last sign of life until the first
// inference. Unsigned subtraction keeps the age right across the wrap.
inline const char* detector_state(const DetectorHealth& h, uint32_t now) {
  const uint32_t age = now - (h.inferences ? h.last_inference_ms : 0);
  if (age > kDetectorStallMs) return "stalled";
  return h.inferences ? "running" : "starting";
}

inline int format_detector_health(char* out, size_t size, const char* fw,
                                  const DetectorHealth& h, uint32_t now) {
  return std::snprintf(
      out, size,
      "fw=%s state=%s uptime_s=%lu inferences=%lu age_ms=%lu inference_us=%lu "
      "max_score=%.4f audio_range=%d gaps=%lu errors=%lu",
      fw, detector_state(h, now), static_cast<unsigned long>(now / 1000),
      static_cast<unsigned long>(h.inferences),
      static_cast<unsigned long>(now - (h.inferences ? h.last_inference_ms : 0)),
      static_cast<unsigned long>(h.inference_us), h.max_score, h.audio_range,
      static_cast<unsigned long>(h.gaps), static_cast<unsigned long>(h.errors));
}
} // namespace doorbell
