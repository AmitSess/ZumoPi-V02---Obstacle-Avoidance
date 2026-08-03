import time
from threading import Lock

from arduino_serial import send_buzzer


_buzzer_lock = Lock()
_buzzer_active = False


def set_buzzer_active(active):
    global _buzzer_active

    with _buzzer_lock:
        _buzzer_active = bool(active)


def get_buzzer_active():
    with _buzzer_lock:
        return _buzzer_active


def buzzer_thread(uart_tx_queue, shutdown_event, buzzer_hz=1):
    min_interval = 1.0 / max(float(buzzer_hz), 0.1)
    last_buzz_time = 0.0

    while not shutdown_event.is_set():
        now = time.time()
        if get_buzzer_active() and now - last_buzz_time >= min_interval:
            last_buzz_time = now
            #send_buzzer(1, uart_tx_queue)

        time.sleep(0.02)
