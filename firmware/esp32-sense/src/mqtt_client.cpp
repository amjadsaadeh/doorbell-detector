#include "mqtt_client.h"

#include <Arduino.h>
#include <PubSubClient.h>
#include <WiFi.h>

#include <cstring>
#include <ctime>
#include <string>

#include "audio_capture.h"
#include "config.h"
#include "model_detector.h"
#include "ota.h"
#include "upload_scheduler.h"
#include "wifi_manager.h"

namespace mqtt_client {

namespace {

WiFiClient g_wifi_client;
PubSubClient g_client(g_wifi_client);
uint32_t g_last_reconnect_attempt_ms = 0;
constexpr uint32_t kReconnectIntervalMs = 5000;

struct Detection { time_t time; uint32_t millis; };
QueueHandle_t g_detections = nullptr;
std::string g_ota_topic;
std::string g_status_topic;
std::string g_detector_topic;
const char *g_reported_state = nullptr; // null forces a report
uint32_t g_last_report_ms = 0;

void report_detector() {
  // Snapshot before millis(), so the last inference is never in the future.
  auto health = model_detector::health(false);
  const char *state = doorbell::detector_state(health, millis());
  if (g_reported_state && strcmp(state, g_reported_state) == 0 &&
      millis() - g_last_report_ms < kDetectorReportIntervalMs) {
    return;
  }
  health = model_detector::health(true);
  const uint32_t now = millis();
  char payload[320];
  doorbell::format_detector_health(payload, sizeof(payload), FW_VERSION, health,
                                   now);
  if (g_client.publish(g_detector_topic.c_str(), payload, /*retained=*/true)) {
    g_reported_state = doorbell::detector_state(health, now);
    g_last_report_ms = now;
  }
}

void on_message(char *topic, uint8_t *payload, unsigned int length) {
  if (g_ota_topic == topic) {
    ota::request(reinterpret_cast<const char *>(payload), length);
    return;
  }
  if (strcmp(topic, kMqttUploadTopic) == 0) {
    Serial.println("mqtt: upload requested");
    upload_scheduler::request();
    return;
  }
  Serial.printf("mqtt: trigger on %s (%u bytes)\n", topic, length);
  // Any message on the trigger topic fires a recording — matches
  // data_collection/data_collector.py's default (no mqtt_trigger_value set).
  audio_capture::request_recording();
}

bool connect() {
  const char *client_id_suffix = DEVICE_ID;
  String client_id = String("esp32-sense-") + client_id_suffix;

  // The broker publishes the will when the board disappears, so the retained
  // heartbeat can't keep claiming that a dead board is detecting.
  const bool has_login = strlen(MQTT_USERNAME) > 0;
  const bool ok = g_client.connect(
      client_id.c_str(), has_login ? MQTT_USERNAME : nullptr,
      has_login ? MQTT_PASSWORD : nullptr, g_detector_topic.c_str(),
      /*willQos=*/0, /*willRetain=*/true, "fw=" FW_VERSION " state=offline");

  if (ok) {
    const bool subscribed = g_client.subscribe(MQTT_TRIGGER_TOPIC);
    const bool ota_subscribed = g_client.subscribe(g_ota_topic.c_str());
    const bool upload_subscribed = g_client.subscribe(kMqttUploadTopic);
    Serial.printf("mqtt: connected, subscribe %s %s, %s %s, %s %s\n",
                  MQTT_TRIGGER_TOPIC, subscribed ? "ok" : "FAILED",
                  g_ota_topic.c_str(), ota_subscribed ? "ok" : "FAILED",
                  kMqttUploadTopic, upload_subscribed ? "ok" : "FAILED");
    ota::on_mqtt_connected();
    g_reported_state = nullptr;
  } else {
    Serial.printf("mqtt: connect failed, state %d\n", g_client.state());
  }
  return ok;
}

} // namespace

void notify_detection() {
  if (g_detections) {
    const Detection event{std::time(nullptr), millis()};
    xQueueSend(g_detections, &event, 0);
  }
}

void begin() {
  static StaticQueue_t control;
  static uint8_t storage[4 * sizeof(Detection)];
  g_detections = xQueueCreateStatic(4, sizeof(Detection), storage, &control);
  const std::string device_prefix =
      std::string(kMqttDeviceTopicPrefix) + DEVICE_ID;
  g_ota_topic = device_prefix + "/ota";
  g_status_topic = device_prefix + "/status";
  g_detector_topic = device_prefix + "/detector";
  g_client.setBufferSize(512); // the heartbeat can outgrow the default 256
  g_client.setServer(MQTT_HOST, MQTT_PORT);
  g_client.setCallback(on_message);
}

void loop_tick() {
  if (!wifi_manager::is_connected()) {
    return;
  }

  if (!g_client.connected()) {
    if (millis() - g_last_reconnect_attempt_ms >= kReconnectIntervalMs) {
      g_last_reconnect_attempt_ms = millis();
      connect();
    }
    return;
  }

  g_client.loop();
  report_detector();
  Detection event;
  if (g_detections && xQueuePeek(g_detections, &event, 0) == pdTRUE) {
    if (uint32_t(millis() - event.millis) > 30000) {
      xQueueReceive(g_detections, &event, 0);
    } else {
      if (event.time < 1700000000) {
        const time_t now = std::time(nullptr);
        if (now < 1700000000) return; // wait briefly for the first NTP sync
        event.time = now - uint32_t(millis() - event.millis) / 1000;
      }
      tm utc;
      gmtime_r(&event.time, &utc);
      char stamp[32];
      std::strftime(stamp, sizeof(stamp), "%Y-%m-%dT%H:%M:%SZ", &utc);
      if (g_client.publish(kMqttDetectionTopic, stamp, false))
        xQueueReceive(g_detections, &event, 0);
    }
  }
}

bool is_connected() { return g_client.connected(); }

void publish_status(const char *payload) {
  if (g_client.connected()) {
    g_client.publish(g_status_topic.c_str(), payload, /*retained=*/true);
  }
}

} // namespace mqtt_client
