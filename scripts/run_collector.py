"""
Run the CSI collector + preprocessor + presence detector pipeline.
Usage: python scripts/run_collector.py
"""

import logging
import signal
import sys
import threading

from aggregator.collector import CSICollector
from aggregator.preprocessor import CSIPreprocessor
from aggregator.storage import CSIStorage
from models.presence.detector import PresenceDetector

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(name)s] %(levelname)s: %(message)s'
)
logger = logging.getLogger(__name__)

collector = CSICollector()
preprocessor = CSIPreprocessor()
storage = CSIStorage()
detector = PresenceDetector()

features_by_node = {}


def on_csi_frame(frame):
    # Store raw
    storage.store_frame(
        timestamp=frame.recv_time,
        node_id=frame.node_id,
        rssi=frame.rssi,
        noise_floor=frame.noise_floor,
        channel=frame.channel,
        num_subcarriers=frame.num_subcarriers,
        amplitude=frame.amplitude.tolist(),
        phase=frame.phase.tolist(),
    )

    # Preprocess
    features = preprocessor.add_frame(
        node_id=frame.node_id,
        amplitude=frame.amplitude,
        phase=frame.phase,
        timestamp=frame.recv_time,
    )

    if features:
        features_by_node[frame.node_id] = features

        # Run detection when we have features from any node
        result = detector.detect(features_by_node)
        if result.state.value != 'empty':
            logger.info('Detection: %s (confidence=%.2f, motion=%.1f)',
                        result.state.value, result.confidence,
                        result.motion_score)
            storage.store_event(
                event_type=result.state.value,
                confidence=result.confidence,
                data={'motion_score': result.motion_score,
                      'node_scores': result.node_scores},
            )

    # Periodic flush
    if collector.frame_count % 100 == 0:
        storage.flush()


def shutdown(sig, frame):
    logger.info('Shutting down...')
    collector.stop()
    storage.close()
    sys.exit(0)


signal.signal(signal.SIGINT, shutdown)
signal.signal(signal.SIGTERM, shutdown)

collector.on_frame(on_csi_frame)

logger.info('Starting WifiSnoop collector pipeline')
logger.info('Calibrating baseline in 5 seconds... keep area clear.')

# Auto-calibrate after warmup
def auto_calibrate():
    import time
    time.sleep(5)
    for node_id in list(preprocessor.buffers.keys()):
        preprocessor.calibrate_baseline(node_id)
        logger.info('Baseline calibrated for node %d', node_id)

threading.Thread(target=auto_calibrate, daemon=True).start()
collector.start()
