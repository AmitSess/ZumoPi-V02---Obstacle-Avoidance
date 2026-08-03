import cv2
import time
import threading
import numpy as np
from tcp_client import get_battery_capacity, get_ping_ms

# Global variables for cross-thread communication
latest_frame = None
frame_ret = False
streaming_active = True

# UI Button Coordinates
BTN_X1, BTN_Y1 = 1215, 5
BTN_X2, BTN_Y2 = 1275, 65

def mouse_callback(event, x, y, flags, param):
    """Handles the GLOBAL STOP button click even when video is frozen."""
    shutdown_event = param
    if event == cv2.EVENT_LBUTTONDOWN:
        if BTN_X1 <= x <= BTN_X2 and BTN_Y1 <= y <= BTN_Y2:
            print("[UI] GLOBAL STOP pressed")
            shutdown_event.set()

def frame_reader_thread(pipeline):
    """Background thread to handle the blocking cap.read() call."""
    global latest_frame, frame_ret, streaming_active
    
    cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
    
    while streaming_active:
        # This blocking call is now isolated from the main UI thread
        ret, frame = cap.read()
        
        frame_ret = ret
        if ret:
            latest_frame = frame
        else:
            # Short sleep prevents CPU spiking when the server is offline
            time.sleep(0.1)
            
    cap.release()

def run_video_client(shutdown_event):
    global latest_frame, frame_ret, streaming_active
    
    PORT = 5000
    TARGET_WIDTH, TARGET_HEIGHT = 1280, 720

    # GStreamer pipeline for UDP reception
    gst_pipeline = (
        f"udpsrc port={PORT} ! "
        "application/x-rtp,media=video,clock-rate=90000,encoding-name=H264,payload=96 ! "
        "rtpjitterbuffer latency=100 ! "
        "rtph264depay ! h264parse ! avdec_h264 ! "
        "videoconvert ! appsink drop=1"
    )

    # Start the background frame reader
    streaming_active = True
    reader_t = threading.Thread(target=frame_reader_thread, args=(gst_pipeline,), daemon=True)
    reader_t.start()

    cv2.namedWindow("Zumo Video", cv2.WINDOW_NORMAL)
    cv2.setWindowProperty("Zumo Video", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    cv2.setMouseCallback("Zumo Video", mouse_callback, shutdown_event)

    last_time = time.time()
    frames = 0
    fps = 0.0
    
    # Used to track if a frame is actually new
    last_processed_frame = None

    try:
        while not shutdown_event.is_set():
            # Grab the latest state from the background thread
            ret = frame_ret
            current_frame = latest_frame

            if not ret or current_frame is None:
                # ---------------------------------------------------------
                # FALLBACK UI: Displays when cap.read() fails
                # ---------------------------------------------------------
                status_frame = np.zeros((TARGET_HEIGHT, TARGET_WIDTH, 3), dtype=np.uint8)
                cv2.putText(
                    status_frame, 
                    "CONNECTION LOST - RECONNECTING...", 
                    (300, 360),
                    cv2.FONT_HERSHEY_SIMPLEX, 
                    1, 
                    (0, 0, 255), 
                    2
                )
                
                # Still draw the STOP button so it remains clickable
                cv2.rectangle(status_frame, (BTN_X1, BTN_Y1), (BTN_X2, BTN_Y2), (0, 0, 255), -1)
                cv2.line(status_frame, (BTN_X1 + 15, BTN_Y1 + 15), (BTN_X2 - 15, BTN_Y2 - 15), (255, 255, 255), 5)
                cv2.line(status_frame, (BTN_X1 + 15, BTN_Y2 - 15), (BTN_X2 - 15, BTN_Y1 + 15), (255, 255, 255), 5)

                cv2.imshow("Zumo Video", status_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                continue

            # ---------------------------------------------------------
            # NEW PACKET PROCESSING & FPS SYNC
            # ---------------------------------------------------------
            # Only process and update the counter if this is a NEW frame
            if current_frame is not last_processed_frame:
                last_processed_frame = current_frame
                frames += 1

                # Resize and process the frame
                display_frame = cv2.resize(current_frame, (TARGET_WIDTH, TARGET_HEIGHT), interpolation=cv2.INTER_LINEAR)

                # Battery Overlay
                battery = get_battery_capacity()
                if battery is not None:
                    cv2.putText(display_frame, f"Battery: {battery}%", (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

                # Ping Overlay
                ping = get_ping_ms()
                ping_text = "Ping: -- ms" if ping is None else f"Ping: {ping:.0f} ms"
                cv2.putText(display_frame, ping_text, (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
                
                # STOP X button overlay
                cv2.rectangle(display_frame, (BTN_X1, BTN_Y1), (BTN_X2, BTN_Y2), (0, 0, 255), -1)
                cv2.line(display_frame, (BTN_X1 + 15, BTN_Y1 + 15), (BTN_X2 - 15, BTN_Y2 - 15), (255, 255, 255), 5)
                cv2.line(display_frame, (BTN_X1 + 15, BTN_Y2 - 15), (BTN_X2 - 15, BTN_Y1 + 15), (255, 255, 255), 5)

                # Update and draw FPS
                cv2.putText(display_frame, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                
                cv2.imshow("Zumo Video", display_frame)

            # Calculate FPS timing once per second
            now = time.time()
            if now - last_time >= 1.0:
                fps = frames / (now - last_time)
                frames = 0
                last_time = now

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        streaming_active = False
        cv2.destroyAllWindows()
        print("[Video] Client shut down.")
