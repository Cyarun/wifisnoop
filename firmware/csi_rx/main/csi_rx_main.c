/**
 * WifiSnoop CSI Receiver Node
 * ESP32-S3 — captures CSI from TX node beacons and streams via UDP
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
#include "lwip/sockets.h"

static const char *TAG = "csi_rx";

// Configuration
#define CSI_TX_SSID          "WifiSnoop_TX"
#define CSI_TX_PASSWORD      "wifisnoop2026"
#define UDP_HOST             "192.168.4.100"  // Aggregator IP
#define UDP_PORT             3333
#define CSI_TX_CHANNEL       6

static int udp_sock = -1;
static struct sockaddr_in dest_addr;

// CSI frame header sent over UDP
typedef struct __attribute__((packed)) {
    uint64_t timestamp_us;
    int8_t   rssi;
    int8_t   noise_floor;
    uint8_t  channel;
    uint8_t  bandwidth;
    uint16_t num_subcarriers;
    uint8_t  mac_src[6];
    uint8_t  mac_dst[6];
    // Followed by int16_t csi_data[num_subcarriers * 2] (I, Q pairs)
} csi_udp_header_t;

static void udp_init(void)
{
    udp_sock = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    if (udp_sock < 0) {
        ESP_LOGE(TAG, "Failed to create UDP socket");
        return;
    }

    dest_addr.sin_family = AF_INET;
    dest_addr.sin_port = htons(UDP_PORT);
    inet_pton(AF_INET, UDP_HOST, &dest_addr.sin_addr);

    ESP_LOGI(TAG, "UDP socket ready -> %s:%d", UDP_HOST, UDP_PORT);
}

static void csi_callback(void *ctx, wifi_csi_info_t *info)
{
    if (!info || !info->buf || udp_sock < 0) {
        return;
    }

    // Build UDP packet: header + raw CSI data
    size_t csi_len = info->len;
    size_t total_len = sizeof(csi_udp_header_t) + csi_len;
    uint8_t *buf = malloc(total_len);
    if (!buf) return;

    csi_udp_header_t *hdr = (csi_udp_header_t *)buf;
    hdr->timestamp_us = esp_timer_get_time();
    hdr->rssi = info->rx_ctrl.rssi;
    hdr->noise_floor = info->rx_ctrl.noise_floor;
    hdr->channel = info->rx_ctrl.channel;
    hdr->bandwidth = info->rx_ctrl.cwb;  // 0=20MHz, 1=40MHz
    hdr->num_subcarriers = csi_len / (2 * sizeof(int8_t));  // I,Q pairs
    memcpy(hdr->mac_src, info->mac, 6);
    memset(hdr->mac_dst, 0, 6);  // Filled by receiver identity

    memcpy(buf + sizeof(csi_udp_header_t), info->buf, csi_len);

    sendto(udp_sock, buf, total_len, 0,
           (struct sockaddr *)&dest_addr, sizeof(dest_addr));

    free(buf);
}

static void wifi_event_handler(void *arg, esp_event_base_t event_base,
                                int32_t event_id, void *event_data)
{
    if (event_base == WIFI_EVENT && event_id == WIFI_EVENT_STA_START) {
        esp_wifi_connect();
    } else if (event_base == WIFI_EVENT && event_id == WIFI_EVENT_STA_DISCONNECTED) {
        ESP_LOGI(TAG, "Reconnecting to TX AP...");
        esp_wifi_connect();
    } else if (event_base == IP_EVENT && event_id == IP_EVENT_STA_GOT_IP) {
        ip_event_got_ip_t *event = (ip_event_got_ip_t *)event_data;
        ESP_LOGI(TAG, "Connected. IP:" IPSTR, IP2STR(&event->ip_info.ip));
        udp_init();
    }
}

static void wifi_init_sta(void)
{
    esp_netif_create_default_wifi_sta();

    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&cfg));

    esp_event_handler_instance_t instance_any_id;
    esp_event_handler_instance_t instance_got_ip;
    ESP_ERROR_CHECK(esp_event_handler_instance_register(
        WIFI_EVENT, ESP_EVENT_ANY_ID, &wifi_event_handler, NULL, &instance_any_id));
    ESP_ERROR_CHECK(esp_event_handler_instance_register(
        IP_EVENT, IP_EVENT_STA_GOT_IP, &wifi_event_handler, NULL, &instance_got_ip));

    wifi_config_t wifi_config = {
        .sta = {
            .ssid = CSI_TX_SSID,
            .password = CSI_TX_PASSWORD,
            .channel = CSI_TX_CHANNEL,
        },
    };

    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_STA, &wifi_config));
    ESP_ERROR_CHECK(esp_wifi_start());

    // Enable CSI
    wifi_csi_config_t csi_config = {
        .lltf_en = true,
        .htltf_en = true,
        .stbc_htltf2_en = true,
        .ltf_merge_en = true,
        .channel_filter_en = false,
        .manu_scale = false,
        .shift = false,
    };
    ESP_ERROR_CHECK(esp_wifi_set_csi_config(&csi_config));
    ESP_ERROR_CHECK(esp_wifi_set_csi_rx_cb(csi_callback, NULL));
    ESP_ERROR_CHECK(esp_wifi_set_csi(true));

    ESP_LOGI(TAG, "CSI capture enabled on channel %d", CSI_TX_CHANNEL);
}

void app_main(void)
{
    ESP_LOGI(TAG, "WifiSnoop CSI Receiver Node");

    esp_err_t ret = nvs_flash_init();
    if (ret == ESP_ERR_NVS_NO_FREE_PAGES || ret == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        ret = nvs_flash_init();
    }
    ESP_ERROR_CHECK(ret);

    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());

    wifi_init_sta();
}
