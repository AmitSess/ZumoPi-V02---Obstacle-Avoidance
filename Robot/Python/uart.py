import time
import json
import serial

# Helper: attempt to reconnect and (optionally) toggle DTR to reset Arduino
def _attempt_reconnect(ser, max_attempts=5):
    print("[UART] Attempting reconnect...")
    for attempt in range(1, max_attempts + 1):
        try:
            try:
                if getattr(ser, 'is_open', False):
                    ser.close()
            except Exception:
                pass

            time.sleep(0.5)
            ser.open()

            try:
                ser.reset_input_buffer()
                ser.reset_output_buffer()
            except Exception:
                pass

            # toggle DTR low->high to trigger Arduino reset (if supported)
            try:
                ser.dtr = False
                time.sleep(0.05)
                ser.dtr = True
            except Exception:
                pass

            # give the Arduino time to reboot and start printing
            time.sleep(1.5)
            print(f"[UART] Reconnected on attempt {attempt}")
            return True
        except Exception as e:
            print(f"[UART] Reconnect attempt {attempt} failed: {e}")
            time.sleep(1)

    print("[UART] Failed to reconnect after attempts")
    return False

# ----------------------------------
# UART RX THREAD
# ----------------------------------
def uart_receive(ser, rx_queue=None):
    buffer = ""
    print("[UART] RX thread started")

    while True:
        # If port closed, wait and try to reconnect
        if not getattr(ser, 'is_open', False):
            _attempt_reconnect(ser)
            time.sleep(0.1)
            continue

        try:
            in_wait = 0
            try:
                in_wait = ser.in_waiting
            except Exception as e:
                # serial port may have been disconnected
                print("[UART RX] in_waiting access error:", e)
                _attempt_reconnect(ser)
                time.sleep(0.1)
                continue

            if in_wait > 0:
                data = ser.read(in_wait)
                buffer += data.decode("utf-8", errors="replace")

                while "\n" in buffer:
                    line, buffer = buffer.split("\n", 1)
                    line = line.strip()
                    if not line:
                        continue

                    # raw print for debugging
                    #print("[UART RX]", line)

                    if rx_queue is not None:
                        try:
                            rx_queue.put(json.loads(line))
                        except json.JSONDecodeError:
                            print("[UART RX] Invalid JSON")

        except serial.SerialException as e:
            print("[UART RX] SerialException:", e)
            _attempt_reconnect(ser)
        except Exception as e:
            print("[UART RX] Error:", e)

        time.sleep(0.01)

# ----------------------------------
# UART TX THREAD
# ----------------------------------
def uart_send(ser, tx_queue):
    print("[UART] TX thread started")

    while True:
        try:
            if not getattr(ser, 'is_open', False):
                _attempt_reconnect(ser)
                time.sleep(0.1)
                continue

            msg = tx_queue.get()  # blocking

            if isinstance(msg, dict):
                out = json.dumps(msg)
            else:
                out = str(msg)

            try:
                ser.write((out + "\n").encode("utf-8"))
            except serial.SerialTimeoutException as e:
                print("[UART TX] Write timeout:", e)
                _attempt_reconnect(ser)
            except serial.SerialException as e:
                print("[UART TX] SerialException during write:", e)
                _attempt_reconnect(ser)

        except Exception as e:
            print("[UART TX] Error:", e)