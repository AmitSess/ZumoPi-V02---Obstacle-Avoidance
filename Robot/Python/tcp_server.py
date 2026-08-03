import socket
import struct
import time
from joystick import process_stick, JOY_MAX, JOY_MIN
from arduino_serial import send_motion, send_buzzer
from control_lock import get_autonomous_maneuver_active

HOST = '192.168.0.220'
PORT = 5005
PING_CODE = 0x7FFE
PING_ACK_MSG = 0x20

start_drive = False
start_buzzer = False
new_client_connected = False

def start_server(uart_tx_queue, tcp_tx_queue, shutdown_event):
    global start_drive, new_client_connected

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((HOST, PORT))
    sock.listen()

    while not shutdown_event.is_set():
        print("[TCP] Waiting for controller connection...")
        try:
            conn, addr = sock.accept()
        except socket.timeout:
            # This is expected; it just lets us check shutdown_event.is_set()
            continue
        print("[TCP] Connected:", addr)
        conn.setblocking(False)
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

        x_val = 0.0
        y_val = 0.0
        
        new_client_connected = True
        start_drive = False
        start_buzzer = False
        send_buzzer(start_buzzer, uart_tx_queue)
        send_motion(start_drive, uart_tx_queue)

        try:
            while True:
                # -----------------------------
                # Receive commands from client
                # -----------------------------
                try:
                    data = conn.recv(6)
                    if data == b'':
                        print("[TCP] Client disconnected")
                        break
                    
                    if data:
                        code, val = struct.unpack("<Hi", data)

                        if code == 0:
                            x_val = 2.0 * (val - JOY_MIN) / (JOY_MAX - JOY_MIN) - 1.0
                        elif code == 1:
                            y_val = -1.0 * (2.0 * (val - JOY_MIN) / (JOY_MAX - JOY_MIN) - 1.0)
                        elif code == 304 and val == 1 and not get_autonomous_maneuver_active():
                            start_drive = not start_drive
                            send_motion(start_drive, uart_tx_queue)
                        elif code == 305 and val == 1:
                            start_buzzer = not start_buzzer
                            send_buzzer(start_buzzer, uart_tx_queue)
                        elif code == PING_CODE:
                            conn.sendall(struct.pack("<BB", PING_ACK_MSG, val & 0xFF))

                except BlockingIOError:
                    pass
                except (ConnectionResetError, BrokenPipeError):
                    print("[TCP] Connection lost.")
                    break

                # -----------------------------
                # Send telemetry to client
                # -----------------------------
                try:
                    while not tcp_tx_queue.empty():
                        pkt = tcp_tx_queue.get_nowait()
                        conn.sendall(pkt)

                        # --- ADD THIS PRINT LOGIC ---
                        if len(pkt) == 2:
                            msg_type, val = struct.unpack("<BB", pkt)
                            if msg_type == 0x10: # BATTERY_MSG
                                print(f"[SERVER -> SEND] Battery Capacity: {val}%")
                        else:
                            print(f"[SERVER -> SEND] Raw bytes: {pkt.hex()}")
                        # ----------------------------

                except (BlockingIOError, BrokenPipeError):
                    pass

                process_stick(x_val, y_val, uart_tx_queue)
                time.sleep(0.001)
        finally:
            conn.close()
