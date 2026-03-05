"""
CSI Simulator — generates fake CSI data for testing without hardware.
Sends UDP packets mimicking ESP32-S3 CSI output.
"""

import socket
import struct
import time
import math
import argparse

import numpy as np


def generate_csi_packet(node_id: int, num_subcarriers: int = 64,
                         has_motion: bool = False, t: float = 0.0):
    """Generate a simulated CSI UDP packet"""

    # Base CSI: stable sinusoidal pattern per subcarrier
    freqs = np.linspace(0.5, 5.0, num_subcarriers)
    base_amp = 20.0 + 10.0 * np.sin(freqs)
    base_phase = np.linspace(0, 2 * np.pi, num_subcarriers)

    if has_motion:
        # Add motion perturbation: affects middle subcarriers most
        motion_mask = np.exp(-0.5 * ((np.arange(num_subcarriers) - 32) / 10) ** 2)
        amp_noise = 8.0 * motion_mask * np.sin(2 * np.pi * 2.0 * t)
        phase_noise = 0.5 * motion_mask * np.sin(2 * np.pi * 3.0 * t)
    else:
        amp_noise = np.random.normal(0, 0.5, num_subcarriers)
        phase_noise = np.random.normal(0, 0.02, num_subcarriers)

    amplitude = base_amp + amp_noise
    phase = base_phase + phase_noise

    # Convert to I/Q int8
    i_vals = (amplitude * np.cos(phase)).clip(-127, 127).astype(np.int8)
    q_vals = (amplitude * np.sin(phase)).clip(-127, 127).astype(np.int8)

    # Interleave I, Q
    csi_data = np.empty(num_subcarriers * 2, dtype=np.int8)
    csi_data[0::2] = i_vals
    csi_data[1::2] = q_vals

    # Build header (must match csi_common.h)
    header = struct.pack(
        '<BQbbBBHB6s6s',
        1,                          # version
        int(time.time() * 1e6),     # timestamp_us
        -50 + (int(has_motion) * -10),  # rssi
        -90,                        # noise_floor
        6,                          # channel
        0,                          # bandwidth (HT20)
        num_subcarriers,
        node_id,
        b'\x00' * 6,               # mac_src
        b'\x00' * 6,               # mac_dst
    )

    return header + csi_data.tobytes()


def main():
    parser = argparse.ArgumentParser(description='CSI Simulator')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=3333)
    parser.add_argument('--nodes', type=int, default=4)
    parser.add_argument('--rate', type=int, default=100, help='Hz per node')
    parser.add_argument('--motion-period', type=float, default=10.0,
                        help='Seconds between motion/idle cycles')
    args = parser.parse_args()

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    interval = 1.0 / args.rate
    t0 = time.time()

    print(f'Simulating {args.nodes} nodes at {args.rate} Hz -> {args.host}:{args.port}')
    print(f'Motion cycles every {args.motion_period}s. Ctrl+C to stop.')

    try:
        while True:
            t = time.time() - t0
            # Alternate motion / idle
            cycle_pos = (t % args.motion_period) / args.motion_period
            has_motion = 0.2 < cycle_pos < 0.7  # motion for 50% of cycle

            for node_id in range(args.nodes):
                packet = generate_csi_packet(
                    node_id=node_id, has_motion=has_motion, t=t)
                sock.sendto(packet, (args.host, args.port))

            time.sleep(interval)
    except KeyboardInterrupt:
        print(f'\nSent data for {time.time() - t0:.1f} seconds')
    finally:
        sock.close()


if __name__ == '__main__':
    main()
