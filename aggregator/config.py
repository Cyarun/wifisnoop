import os
from dotenv import load_dotenv

load_dotenv()

# UDP listener
UDP_HOST = os.getenv('CSI_UDP_HOST', '0.0.0.0')
UDP_PORT = int(os.getenv('CSI_UDP_PORT', '3333'))

# MQTT
MQTT_BROKER = os.getenv('MQTT_BROKER', 'localhost')
MQTT_PORT = int(os.getenv('MQTT_PORT', '1883'))
MQTT_TOPIC_PREFIX = os.getenv('MQTT_TOPIC_PREFIX', 'wifisnoop')

# Redis
REDIS_HOST = os.getenv('REDIS_HOST', 'localhost')
REDIS_PORT = int(os.getenv('REDIS_PORT', '6379'))
REDIS_DB = int(os.getenv('REDIS_DB', '0'))

# Database
DB_PATH = os.getenv('DB_PATH', 'data/wifisnoop.db')

# CSI Processing
CSI_SAMPLE_RATE = int(os.getenv('CSI_SAMPLE_RATE', '100'))  # Hz
CSI_WINDOW_SIZE = int(os.getenv('CSI_WINDOW_SIZE', '200'))   # samples (2s at 100Hz)
CSI_HT_MODE = os.getenv('CSI_HT_MODE', 'HT20')  # HT20=64 subcarriers, HT40=128

# Node configuration
NODES = {
    # node_id: {'name': str, 'role': 'tx'|'rx', 'position': (x, y, z)}
    0: {'name': 'tx_main', 'role': 'tx', 'position': (0.0, 0.0, 1.0)},
    1: {'name': 'rx_1', 'role': 'rx', 'position': (5.0, 0.0, 1.0)},
    2: {'name': 'rx_2', 'role': 'rx', 'position': (0.0, 4.0, 1.0)},
    3: {'name': 'rx_3', 'role': 'rx', 'position': (5.0, 4.0, 1.0)},
}

# External APIs
SKILLMP_API_KEY = os.getenv('SKILLMP_API_KEY', '')
