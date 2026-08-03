# main.py
import asyncio
import threading

from tcp_client import connect, tcp_receive_loop
from gamepad import find_gamepad, read_events
from rtsp_client import run_video_client


shutdown_event = threading.Event()

def main():
    try:
        connect(shutdown_event)

        # -----------------------------
        # TCP receive thread (battery)
        # -----------------------------
        tcp_rx_thread = threading.Thread(
            target=tcp_receive_loop,
            args=(shutdown_event,),
            daemon=True
        )
        tcp_rx_thread.start()

        # -----------------------------
        # Video thread
        # -----------------------------
        video_thread = threading.Thread(
            target=run_video_client,
            args=(shutdown_event,),
            daemon=True
        )
        video_thread.start()

        # -----------------------------
        # Gamepad (async)
        # -----------------------------
        gamepad = find_gamepad()
        asyncio.run(read_events(gamepad))

    except Exception as e:
        print("[MAIN] Fatal shutdown:", e)
        shutdown_event.set()
        raise

if __name__ == "__main__":
    main()