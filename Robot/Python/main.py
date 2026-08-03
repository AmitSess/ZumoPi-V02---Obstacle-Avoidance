# main.py
import time
import serial
import threading
import queue

from tcp_server import start_server
from camera_stream_and_cv import run_camera_and_stream
from uart import uart_receive, uart_send
from sensor_processor import sensor_processor, SensorState
from obstacle_detected_ToF import obstacle_detected_ToF
from obstacle_avoidance import obstacle_avoidance
from battery_thread import battery_thread
from buzzer_thread import buzzer_thread

def main():
    print("[Main] Starting system...")
    shutdown_event = threading.Event()

    # -----------------------------
    # Serial configuration
    # -----------------------------
    ser = serial.Serial(
        port="/dev/ttyAMA10",
        baudrate=921600,
        timeout=0.1,
        write_timeout=1
    )

    try:
        ser.reset_input_buffer()
        ser.reset_output_buffer()
    except Exception as e:
        print("[Main] Warning: could not reset serial buffers:", e)

    time.sleep(2.0)
    print("[Main] UART connected")

    sensor_state = SensorState()

    # -----------------------------
    # Queues
    # -----------------------------
    uart_rx_queue = queue.Queue()
    uart_tx_queue = queue.Queue()
    tcp_tx_queue = queue.Queue()

    # -----------------------------
    # Threads - Modified args for run_camera_and_stream
    # -----------------------------
    threads = [
        threading.Thread(
            target=start_server,
            args=(uart_tx_queue, tcp_tx_queue, shutdown_event),
            daemon=True
        ),
        threading.Thread(
            target=run_camera_and_stream,
            args=(shutdown_event, sensor_state), # הוספנו את sensor_state כאן
            daemon=True
        ),
        threading.Thread(
            target=uart_receive,
            args=(ser, uart_rx_queue),
            daemon=True
        ),
        threading.Thread(
            target=uart_send,
            args=(ser, uart_tx_queue),
            daemon=True
        ),
        threading.Thread(
            target=sensor_processor,
            args=(uart_rx_queue, sensor_state),
            daemon=True
        ),
        threading.Thread(
            target=obstacle_detected_ToF,
            args=(sensor_state,),
            daemon=True
        ),
        threading.Thread(
            target=obstacle_avoidance,
            args=(uart_tx_queue,sensor_state),
            daemon=True
        ),
        threading.Thread(
            target=buzzer_thread,
            args=(uart_tx_queue, shutdown_event),
            daemon=True
        ),
        threading.Thread(
            target=battery_thread,
            args=(tcp_tx_queue,),
            daemon=True
        ),
    ]

    for t in threads:
        t.start()

    print("[Main] All threads running")

    try:
        while not shutdown_event.is_set():
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n[Main] Shutting down...")
        shutdown_event.set()
    finally:
        time.sleep(1.0)
        ser.close()

if __name__ == "__main__":
    main()
