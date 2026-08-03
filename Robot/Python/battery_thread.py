import time
import struct
import tcp_server
from ReadBattery import open_bus, read_capacity

BATTERY_MSG = 0x10   # message type for battery capacity

def battery_thread(tcp_tx_queue):
    bus = open_bus()
    last_capacity = None

    while True:
        try:
            capacity = read_capacity(bus)
        except OSError:
            capacity = None

        # send only if valid and changed
        if tcp_server.new_client_connected:
            last_capacity = None
            tcp_server.new_client_connected = False

        if capacity is not None and capacity != last_capacity:
            packet = struct.pack("<BB", BATTERY_MSG, capacity)
            tcp_tx_queue.put(packet)
            last_capacity = capacity

        time.sleep(2)   # battery update rate
