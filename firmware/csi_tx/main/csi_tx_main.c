/**
 * WifiSnoop CSI Transmitter Node
 * ESP32-S3 — broadcasts beacon packets for CSI capture by receiver nodes
 */

#include <stdio.h>
#include <string.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_wifi.h"
#include "esp_event.h"
#include "esp_log.h"
#include "nvs_flash.h"
#include "esp_netif.h"

static const char *TAG = "csi_tx";

// Configuration — override via menuconfig or sdkconfig
#define CSI_TX_CHANNEL       6
#define CSI_TX_RATE_MS       10   // 100 Hz beacon rate
#define CSI_TX_SSID          "WifiSnoop_TX"
#define CSI_TX_PASSWORD      "wifisnoop2026"

static void wifi_init_softap(void)
{
    esp_netif_create_default_wifi_ap();

    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&cfg));

    wifi_config_t wifi_config = {
        .ap = {
            .ssid = CSI_TX_SSID,
            .ssid_len = strlen(CSI_TX_SSID),
            .channel = CSI_TX_CHANNEL,
            .password = CSI_TX_PASSWORD,
            .max_connection = 6,
            .authmode = WIFI_AUTH_WPA2_PSK,
        },
    };

    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_AP));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_AP, &wifi_config));
    ESP_ERROR_CHECK(esp_wifi_start());

    ESP_LOGI(TAG, "SoftAP started. SSID:%s channel:%d", CSI_TX_SSID, CSI_TX_CHANNEL);
}

static void beacon_task(void *pvParameters)
{
    ESP_LOGI(TAG, "Beacon task started at %d ms interval", CSI_TX_RATE_MS);

    // The AP mode already sends beacons, but we also send null data frames
    // to increase CSI capture rate on receivers
    while (1) {
        // ESP32 AP beacon is automatic; this task can send additional
        // probe responses or null frames for higher CSI rate
        vTaskDelay(pdMS_TO_TICKS(CSI_TX_RATE_MS));
    }
}

void app_main(void)
{
    ESP_LOGI(TAG, "WifiSnoop CSI Transmitter Node");

    esp_err_t ret = nvs_flash_init();
    if (ret == ESP_ERR_NVS_NO_FREE_PAGES || ret == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        ret = nvs_flash_init();
    }
    ESP_ERROR_CHECK(ret);

    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());

    wifi_init_softap();

    xTaskCreate(beacon_task, "beacon_task", 4096, NULL, 5, NULL);
}
