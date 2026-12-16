#include <unity.h>
#include <cmath>
#include <limits>
#include "detector_health.h"
#include "frontend.h"
void setUp() {}
void tearDown() {}
void threshold_cooldown_and_wrap() {
  doorbell::DetectionGate gate(0.5f, 10000);
  TEST_ASSERT_FALSE(gate.update(0.5f, 0));
  TEST_ASSERT_FALSE(gate.update(NAN, 0));
  TEST_ASSERT_FALSE(gate.update(INFINITY, 0));
  TEST_ASSERT_TRUE(gate.update(0.6f, UINT32_MAX - 4999));
  TEST_ASSERT_FALSE(gate.update(0.9f, 4999));
  TEST_ASSERT_TRUE(gate.update(0.9f, 5000));
}
void warmup_and_reset() {
  doorbell::Frontend frontend;
  for (size_t i = 0; i < 256 + 99 * 320 - 1; ++i) frontend.push(123);
  TEST_ASSERT_FALSE(frontend.ready());
  TEST_ASSERT_TRUE(frontend.push(123));
  TEST_ASSERT_TRUE(frontend.ready());
  frontend.reset();
  TEST_ASSERT_FALSE(frontend.ready());
  for (size_t i = 0; i < 256 + 99 * 320; ++i) frontend.push(0);
  float window[4000];
  frontend.copy_window(window);
  for (float value : window) TEST_ASSERT_FLOAT_WITHIN(1e-5f, std::log(1e-6f), value);
}
void detector_health_states() {
  doorbell::DetectorHealth h;
  TEST_ASSERT_EQUAL_STRING("starting", doorbell::detector_state(h, 3000));
  TEST_ASSERT_EQUAL_STRING("stalled", doorbell::detector_state(h, 10001));
  h.inferences = 1;
  h.last_inference_ms = UINT32_MAX - 99;
  TEST_ASSERT_EQUAL_STRING("running", doorbell::detector_state(h, 400));
  TEST_ASSERT_EQUAL_STRING("stalled", doorbell::detector_state(h, 10000));
}
void detector_health_payload() {
  doorbell::DetectorHealth h;
  h.inferences = 8;
  h.last_inference_ms = 5800;
  h.inference_us = 41000;
  h.max_score = 0.25f;
  h.audio_range = 512;
  h.gaps = 1;
  char out[320];
  doorbell::format_detector_health(out, sizeof(out), "abc1234", h, 6000);
  TEST_ASSERT_EQUAL_STRING(
      "fw=abc1234 state=running uptime_s=6 inferences=8 age_ms=200 "
      "inference_us=41000 max_score=0.2500 audio_range=512 gaps=1 errors=0", out);
}
int main() {
  UNITY_BEGIN();
  RUN_TEST(threshold_cooldown_and_wrap);
  RUN_TEST(warmup_and_reset);
  RUN_TEST(detector_health_states);
  RUN_TEST(detector_health_payload);
  return UNITY_END();
}
