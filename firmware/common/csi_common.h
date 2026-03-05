/**
 * WifiSnoop — shared definitions between TX and RX nodes
 */

#ifndef CSI_COMMON_H
#define CSI_COMMON_H

#include <stdint.h>

#define WIFISNOOP_VERSION       "0.1.0"
#define CSI_DEFAULT_CHANNEL     6
#define CSI_DEFAULT_RATE_MS     10      // 100 Hz
#define CSI_UDP_PORT            3333
#define CSI_MAX_SUBCARRIERS     128     // HT40
#define CSI_SSID                "WifiSnoop_TX"
#define CSI_PASSWORD            "wifisnoop2026"

// UDP packet header (packed, sent over network)
typedef struct __attribute__((packed)) {
    uint8_t  version;           // Protocol version
    uint64_t timestamp_us;      // Microseconds since boot
    int8_t   rssi;
    int8_t   noise_floor;
    uint8_t  channel;
    uint8_t  bandwidth;         // 0=HT20, 1=HT40
    uint16_t num_subcarriers;
    uint8_t  node_id;           // Unique node identifier (0-255)
    uint8_t  mac_src[6];
    uint8_t  mac_dst[6];
    // Followed by: int8_t csi_data[num_subcarriers * 2] (I, Q interleaved)
} csi_packet_header_t;

#define CSI_HEADER_SIZE sizeof(csi_packet_header_t)

#endif // CSI_COMMON_H
