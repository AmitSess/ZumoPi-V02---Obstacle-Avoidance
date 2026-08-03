# tcp_client.py
import socket
import struct
import time
import threading

HOST = '192.168.0.220'
PORT = 5005

BATTERY_MSG = 0x10
PING_CODE = 0x7FFE
PING_ACK_MSG = 0x20
PING_INTERVAL_SEC = 0.5

sock = None
battery_capacity = None
ping_ms = None
sock_lock = threading.Lock()
ping_lock = threading.Lock()
pending_pings = {}

def connect(shutdown_event):
    global sock
    retry_count = 0
    max_retries = 20

    while not shutdown_event.is_set() and retry_count < max_retries:
        try:
            if sock:
                sock.close()

            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.settimeout(2.0)

            print(f"[TCP] Attempt {retry_count + 1}/{max_retries}: Connecting to {HOST}:{PORT}...")
            sock.connect((HOST, PORT))

            print("[TCP] Connected to server")
            sock.setblocking(False)
            return True
        
        except (socket.timeout, ConnectionRefusedError, OSError):
            retry_count += 1
            if retry_count < max_retries:
                print(f"[TCP] Server not found. Retrying in 2 seconds...")
                time.sleep(2)
            else:
                print("[TCP] Maximum retry attempts reached. Closing client.")

    return False

def send_binary(code, val):
    packet = struct.pack("<Hi", code, val)
    with sock_lock:
        if sock and not getattr(sock, '_closed', True):
            sock.sendall(packet)

def send_ping():
    seq = int(time.monotonic() * 1000) & 0xFF
    with ping_lock:
        pending_pings[seq] = time.perf_counter()
        # Keep the table bounded if replies are lost.
        if len(pending_pings) > 32:
            oldest_seq = next(iter(pending_pings))
            pending_pings.pop(oldest_seq, None)
    send_binary(PING_CODE, seq)

def handle_ping_ack(seq):
    global ping_ms
    with ping_lock:
        sent_at = pending_pings.pop(seq, None)
    if sent_at is not None:
        ping_ms = (time.perf_counter() - sent_at) * 1000.0

def tcp_receive_loop(shutdown_event):
    global battery_capacity, ping_ms, sock
    last_ping_time = 0.0
    
    try:
        while not shutdown_event.is_set():
            if not sock or getattr(sock, '_closed', True):
                if not connect(shutdown_event):
                    shutdown_event.set()
                    break
                last_ping_time = 0.0

            try:
                now = time.perf_counter()
                if now - last_ping_time >= PING_INTERVAL_SEC:
                    send_ping()
                    last_ping_time = now

                data = sock.recv(2)
                if data == b'':
                    print("[TCP] Server disconnected")
                    sock.close()
                    battery_capacity = 0
                    ping_ms = None
                    #continue
                    shutdown_event.set()
                    break

                if len(data) < 2:
                    time.sleep(0.01)
                    continue

                msg_type = data[0]
                if msg_type == BATTERY_MSG:
                    _, capacity = struct.unpack("<BB", data)
                    print(f"[BATTERY] Capacity: {capacity}%")
                    battery_capacity = capacity
                elif msg_type == PING_ACK_MSG:
                    _, seq = struct.unpack("<BB", data)
                    handle_ping_ack(seq)

            except BlockingIOError:
                time.sleep(0.01)
            except (ConnectionResetError, BrokenPipeError):
                print("[TCP] Connection lost.")
                ping_ms = None
                sock.close()
            except Exception as e:
                print("[TCP] Receive error:", e)
                if not shutdown_event.is_set():
                    ping_ms = None
                    sock.close()
                    time.sleep(1)
    finally:
        print("[TCP] Closing socket")
        try:
            if sock:
                sock.shutdown(socket.SHUT_RDWR)
        except Exception:
            pass
        try:
            if sock:
                sock.close()
        except Exception:
            pass
        print("[TCP] TCP receive loop stopped")
    
def get_battery_capacity():
    return battery_capacity

def get_ping_ms():
    return ping_ms
