import numpy as np
import threading

class SensorState:
    """
    Thread-safe container for latest sensor snapshot
    """
    def __init__(self):
        self.lock = threading.Lock()
        self.ts = 0
        self.odom = {}
        self.imu = {}
        self.tof = None


def sensor_processor(rx_queue, state: SensorState):
    print("[PROC] Sensor processor started")

    while True:
        packet = rx_queue.get()  # blocking

        if not isinstance(packet, dict):
            continue

        if packet.get("type") != "sensors":
            continue

        with state.lock:
            state.ts = packet.get("ts", 0)
            state.odom = packet.get("odom", {})
            state.imu  = packet.get("imu", {})

            tof = packet.get("tof")
            if tof:
                w = tof["w"]
                grid = np.array(tof["grid"], dtype=np.uint16).reshape(w, w)
                state.tof = grid
            else:
                state.tof = None