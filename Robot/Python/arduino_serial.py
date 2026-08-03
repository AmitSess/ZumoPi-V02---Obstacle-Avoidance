import json

def send_speed(left, right, uart_tx_queue):
    msg = {
        "vl": int(left),
        "vr": int(right)
    }
    uart_tx_queue.put(msg)
    # debug print
    print(f"[UART TX] speed -> vl={msg['vl']}, vr={msg['vr']}")

def send_motion(val, uart_tx_queue):
    msg = {
        "motion": int(val)
    }
    uart_tx_queue.put(msg)
    # debug print
    print(f"[UART TX] motion -> {msg['motion']}")

def send_buzzer(val, uart_tx_queue):
    msg = {
        "buzzer": int(val)
    }
    uart_tx_queue.put(msg)
    # debug print
    print(f"[UART TX] buzzer -> {msg['buzzer']}")