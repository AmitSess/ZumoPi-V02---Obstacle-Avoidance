import gi
import cv2
import numpy as np
import tcp_server
from image_process import annotate_detected_objects
from obstacle_avoidance import (
    analyze_environment,
    classify_environment_objects,
    update_environment_data,
)
from obstacle_detected_ToF import (
    get_current_stop_dist,
    get_current_avg_speed,
    get_floor_limit,
    get_min_valid_dist,
    get_obstacle_detected,
    get_current_obstacle_dist,
    set_obstacle_detected_camera,
)
from sensor_processor import SensorState

gi.require_version("Gst", "1.0")
from gi.repository import Gst

# --- נתוני כיול פיזיים ---
CAM_FOV_V = 67.0
TOF_FOV_V = 63.0
CAM_TILT_UP = -10       # זווית ההטיה כפי שהגדרת
HEIGHT_DIFF = 17.0     # הפרש גובה: 85mm - 68mm

FLOOR_LIMIT = get_floor_limit()
MIN_VALID_DIST = get_min_valid_dist()
DEFAULT_PARALLAX_DIST = 300.0
ROW_VERTICAL_SCALE = 1.1
OBJECT_HUE_TOL = 10
OBJECT_MIN_SAT = 35
OBJECT_MIN_VAL = 35
OBJECT_ROI_PAD = 60
OBJECT_MASK_KERNEL = np.ones((7, 7), dtype=np.uint8)
MIN_OBJECT_CONTOUR_AREA = 250
TOF_OVERLAY_ALPHA = 0.4
WARNING_FLASH_HZ = 0.5
WARNING_SIDE_WIDTH_RATIO = 0.08
WARNING_MIN_ALPHA = 0.10
WARNING_MAX_ALPHA = 0.55
CONE_DISTANCE_X_PAD_PX = 70
CONE_DISTANCE_Y_PAD_CELLS = 2.0
_last_environment_state = None


def _track_distance_mm(track, obstacle_cells):
    x, y, w, h = track.bbox
    x_pad = 0
    y_pad_cells = 1.0
    if track.label == "CONE":
        x_pad = max(CONE_DISTANCE_X_PAD_PX, int(round(w * 0.75)))
        y_pad_cells = CONE_DISTANCE_Y_PAD_CELLS

    x_min = x - x_pad
    x_max = x + w + x_pad
    y_max = y + h
    distances = []

    for cell in obstacle_cells:
        center_x = (cell["x1"] + cell["x2"]) / 2.0
        center_y = (cell["y1"] + cell["y2"]) / 2.0
        cell_h = max(1.0, float(cell["y2"] - cell["y1"]))
        same_columns = x_min <= center_x <= x_max
        inside_track = y <= center_y <= y + h
        row_below_track = y_max < center_y <= y_max + (cell_h * y_pad_cells)
        if same_columns and (inside_track or row_below_track):
            distances.append(cell["dist"])

    if not distances:
        return None

    return float(np.median(distances))


def _build_environment_detections(tracks, obstacle_cells):
    environment_detections = []

    for track in tracks:
        if track.missed_frames > 0:
            continue

        x, y, w, h = track.bbox
        dist_mm = _track_distance_mm(track, obstacle_cells)
        dist_cm = 999 if dist_mm is None else dist_mm / 10.0
        detection = [x, y, x + w, y + h, dist_cm]
        if track.label == "CONE":
            detection.append(track.label)
        environment_detections.append(detection)

    return environment_detections


def _classification_by_bbox(classifications):
    return {
        tuple(item["bbox"]): item
        for item in classifications
        if item["bbox"] is not None
    }


def _state_color(state):
    if state == "CRASH":
        return (0, 0, 255)
    if state == "NEAR":
        return (0, 165, 255)
    if state == "WALL":
        return (255, 255, 255)
    return (0, 255, 0)


def _draw_label_box(frame, label, origin, color, font_scale=0.6):
    h_img, w_img = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 2
    padding_x = 6
    padding_y = 5
    text_size, baseline = cv2.getTextSize(label, font, font_scale, thickness)

    x = max(0, min(w_img - text_size[0] - (padding_x * 2), int(origin[0])))
    y = max(text_size[1] + padding_y, min(h_img - baseline - padding_y, int(origin[1])))
    box_pt1 = (x, y - text_size[1] - padding_y)
    box_pt2 = (x + text_size[0] + (padding_x * 2), y + baseline + padding_y)

    cv2.rectangle(frame, box_pt1, box_pt2, (0, 0, 0), -1)
    cv2.rectangle(frame, box_pt1, box_pt2, color, 1)
    cv2.putText(
        frame,
        label,
        (x + padding_x, y),
        font,
        font_scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def _draw_environment_state_labels(processed, classifications):
    h_img, w_img = processed.shape[:2]

    for item in classifications:
        state = item["state"]
        color = _state_color(state)
        bbox = item["bbox"]

        if bbox is None:
            distance_cm = item["distance_cm"]
            label = f"WALL {distance_cm:.0f}cm" if distance_cm is not None else "WALL"
            text_size, _baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
            _draw_label_box(
                processed,
                label,
                ((w_img - text_size[0]) / 2.0, max(35, h_img * 0.18)),
                color,
                font_scale=0.8,
            )
            continue


def _draw_transparent_rect(frame, pt1, pt2, color, alpha=TOF_OVERLAY_ALPHA):
    overlay = frame.copy()
    cv2.rectangle(overlay, pt1, pt2, color, -1)
    cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)


def _draw_side_warning_flash(frame):
    if WARNING_FLASH_HZ <= 0:
        return

    h_img, w_img = frame.shape[:2]
    side_w = max(12, int(w_img * WARNING_SIDE_WIDTH_RATIO))
    elapsed = cv2.getTickCount() / cv2.getTickFrequency()
    pulse = (np.sin(elapsed * WARNING_FLASH_HZ * 2.0 * np.pi) + 1.0) / 2.0
    alpha = WARNING_MIN_ALPHA + ((WARNING_MAX_ALPHA - WARNING_MIN_ALPHA) * pulse)

    gradient = np.linspace(1.0, 0.0, side_w, dtype=np.float32) * alpha
    alpha_mask = np.zeros((h_img, w_img), dtype=np.float32)
    alpha_mask[:, :side_w] = gradient
    alpha_mask[:, w_img - side_w:] = gradient[::-1]

    red = np.zeros_like(frame, dtype=np.float32)
    red[:, :, 2] = 255.0
    alpha_mask = alpha_mask[:, :, np.newaxis]
    frame[:] = (frame.astype(np.float32) * (1.0 - alpha_mask) + red * alpha_mask).astype(np.uint8)


def _draw_tracking_distance_labels(processed, tracks, obstacle_cells, classifications_by_bbox):
    h_img, w_img = processed.shape[:2]
    drew_label = False

    for track in tracks:
        if track.missed_frames > 0:
            continue

        x, y, w, h = track.bbox
        dist_mm = _track_distance_mm(track, obstacle_cells)
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        thickness = 2
        shape_label = track.label
        shape_text_size, shape_baseline = cv2.getTextSize(shape_label, font, font_scale, thickness)
        shape_text_x = max(0, x)
        shape_text_y = max(shape_text_size[1] + 4, y - 10)
        text_x = shape_text_x + shape_text_size[0] + 12

        if dist_mm is not None:
            median_dist = int(round(dist_mm))
            label = f"{median_dist} mm"
            text_size, baseline = cv2.getTextSize(label, font, font_scale, thickness)
            text_y = max(text_size[1] + 4, min(h_img - baseline - 4, shape_text_y))
            if text_x + text_size[0] + 4 > w_img:
                text_x = max(0, w_img - text_size[0] - 4)

            box_pt1 = (max(0, text_x - 4), max(0, text_y - text_size[1] - 4))
            box_pt2 = (min(w_img, text_x + text_size[0] + 4), min(h_img, text_y + baseline + 4))
            cv2.rectangle(processed, box_pt1, box_pt2, (0, 0, 0), -1)
            cv2.putText(
                processed,
                label,
                (text_x, text_y),
                font,
                font_scale,
                (255, 255, 255),
                thickness,
                cv2.LINE_AA,
            )
            text_x += text_size[0] + 12
            drew_label = True

        classification = classifications_by_bbox.get((x, y, x + w, y + h))
        if classification is None:
            continue

        state = classification["state"]
        state_color = _state_color(state)
        state_size, state_baseline = cv2.getTextSize(state, font, font_scale, thickness)
        state_y = max(state_size[1] + 4, min(h_img - state_baseline - 4, shape_text_y))
        if text_x + state_size[0] + 4 > w_img:
            text_x = max(0, w_img - state_size[0] - 4)

        box_pt1 = (max(0, text_x - 4), max(0, state_y - state_size[1] - 4))
        box_pt2 = (min(w_img, text_x + state_size[0] + 4), min(h_img, state_y + state_baseline + 4))
        cv2.rectangle(processed, box_pt1, box_pt2, (0, 0, 0), -1)
        cv2.putText(
            processed,
            state,
            (text_x, state_y),
            font,
            font_scale,
            state_color,
            thickness,
            cv2.LINE_AA,
        )

    return drew_label


def _row_distance_mm(row_values, fallback_mm=DEFAULT_PARALLAX_DIST):
    """Use a near-biased representative distance for a ToF row."""
    valid = row_values[row_values >= MIN_VALID_DIST]
    if valid.size == 0:
        return fallback_mm
    return float(np.percentile(valid, 25))


def _compute_row_bounds(h_img, tof_map):
    """
    Project each ToF row separately so the vertical overlay follows distance-
    dependent parallax instead of using one fixed shift for the whole grid.
    """
    px_per_deg_v = h_img / CAM_FOV_V
    half_scaled_fov = (TOF_FOV_V * ROW_VERTICAL_SCALE) / 2.0
    row_step_deg = (TOF_FOV_V * ROW_VERTICAL_SCALE) / 8.0
    img_center_y = h_img / 2.0

    row_bounds = []
    fallback_dist = DEFAULT_PARALLAX_DIST

    for r in range(8):
        row_dist = _row_distance_mm(tof_map[r, :], fallback_dist)
        fallback_dist = row_dist

        parallax_deg = np.degrees(np.arctan(HEIGHT_DIFF / max(row_dist, 1.0)))
        top_angle_deg = CAM_TILT_UP + parallax_deg - half_scaled_fov + (r * row_step_deg)
        bottom_angle_deg = top_angle_deg + row_step_deg

        y1 = int(round(img_center_y + (top_angle_deg * px_per_deg_v)))
        y2 = int(round(img_center_y + (bottom_angle_deg * px_per_deg_v)))
        row_bounds.append((min(y1, y2), max(y1, y2)))

    return row_bounds

def apply_burned_in_processing(frame, sensor_state, dynamic_threshold):
    """מבצע כיול אנכי בלבד ומציג טקסט תמידי ומלבנים מותנים"""
    global _last_environment_state

    h_img, w_img = frame.shape[:2]
    processed, tracks = annotate_detected_objects(frame)
    
    # --- 1. כיול אנכי בלבד (ביטול כיול אופקי) ---
    # אופקי: חלוקה שווה של כל רוחב התמונה
    cell_w = w_img // 8
    start_x = 0

    # --- 3. שליפת נתוני ToF וציור ---
    with sensor_state.lock:
        tof_map = sensor_state.tof
        if tof_map is None:
            tof_map = None

    if tof_map is None:
        row_bounds = [(0, 0)] * 8
    else:
        row_bounds = _compute_row_bounds(h_img, tof_map)
    dangerous_zones = np.zeros((8, 8), dtype=bool)
    obstacle_seed_mask = np.zeros((h_img, w_img), dtype=np.uint8)
    obstacle_cells = []

    # לולאה אחת לכל 8 השורות למניעת חפיפה
    for r in range(8):
        y1, y2 = row_bounds[r]
        cell_h = max(1, y2 - y1)
        for c in range(8):
            dist = 0 if tof_map is None else tof_map[r, c]
            
            # חישוב מיקום התא
            x1 = start_x + (c * cell_w)
            x2 = x1 + cell_w

            # --- א. ציור טקסט המרחק (תמידי לכל התאים) ---
            # cv2.putText(processed, f"{int(dist)}", (x1 + 5, max(0, y1) + 15),
            #          cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

            # --- ב. ציור מלבנים (מותנה בסף) ---
            if tof_map is None:
                continue
            if r < 7:
                # שורות מכשולים - צבע אדום
                if MIN_VALID_DIST <= dist < dynamic_threshold:
                    dangerous_zones[r, c] = True
                    rect_pt1 = (max(0, x1), max(0, y1))
                    rect_pt2 = (min(w_img, x2), min(h_img, y2))
                    # _draw_transparent_rect(processed, rect_pt1, rect_pt2, (0, 0, 255))
                    #cv2.putText(processed, f"{int(dist)}", (x1 + 5, max(0, y1) + 15),
                             #cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                    #cv2.rectangle(obstacle_seed_mask, rect_pt1, rect_pt2, 255, -1)
                    obstacle_cells.append({
                        "x1": rect_pt1[0],
                        "y1": rect_pt1[1],
                        "x2": rect_pt2[0],
                        "y2": rect_pt2[1],
                        "dist": float(dist),
                    })
            else:
                # שורות רצפה - צבע כחול
                if MIN_VALID_DIST <= dist < FLOOR_LIMIT:
                    dangerous_zones[r, c] = True
                    rect_pt1 = (max(0, x1), max(0, y1))
                    rect_pt2 = (min(w_img, x2), min(h_img, y2))
                    #_draw_transparent_rect(processed, rect_pt1, rect_pt2, (255, 0, 0))
                    #cv2.putText(processed, f"{int(dist)}", (x1 + 5, max(0, y1) + 15),
                             #cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

    environment_detections = _build_environment_detections(tracks, obstacle_cells)
    update_environment_data(environment_detections, w_img)
    environment_classifications = classify_environment_objects(
        get_current_obstacle_dist(),
        environment_detections,
        w_img,
    )
    classifications_by_bbox = _classification_by_bbox(environment_classifications)

    drew_distance_labels = _draw_tracking_distance_labels(
        processed,
        tracks,
        obstacle_cells,
        classifications_by_bbox,
    )
    obstacle_detected_camera = bool(obstacle_cells and drew_distance_labels)
    set_obstacle_detected_camera(obstacle_detected_camera)

    _draw_environment_state_labels(processed, environment_classifications)

    environment_state = analyze_environment(
        get_current_obstacle_dist(),
        environment_detections,
        w_img,
    )
    if environment_state != _last_environment_state:
        print(f"[SPATIAL] {environment_state} detections={environment_detections}")
        _last_environment_state = environment_state

    show_obstacle_warning = get_obstacle_detected() or obstacle_detected_camera

    if show_obstacle_warning:
        _draw_side_warning_flash(processed)

    # Simple overlay label on the camera stream.
    label = "ZumoPi"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.8
    thickness = 2
    text_size, baseline = cv2.getTextSize(label, font, font_scale, thickness)
    padding = 10
    box_x1 = 20
    box_y1 = h_img - text_size[1] - baseline - (padding * 2) - 20
    box_x2 = box_x1 + text_size[0] + padding * 2
    box_y2 = box_y1 + text_size[1] + baseline + padding * 2

    cv2.rectangle(processed, (box_x1, box_y1), (box_x2, box_y2), (0, 0, 0), -1)
    cv2.rectangle(processed, (box_x1, box_y1), (box_x2, box_y2), (255, 255, 255), 1)
    cv2.putText(
        processed,
        label,
        (box_x1 + padding, box_y2 - padding - baseline),
        font,
        font_scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )

    display_speed = round(get_current_avg_speed() / 9.6)
    speed_label = f"Speed [cm/sec]: {display_speed}"
    speed_font_scale = 0.7
    speed_thickness = 2
    speed_text_size, speed_baseline = cv2.getTextSize(speed_label, font, speed_font_scale, speed_thickness)
    speed_padding = 10
    speed_box_x2 = w_img - 20
    speed_box_y2 = h_img - 20
    speed_box_x1 = speed_box_x2 - speed_text_size[0] - (speed_padding * 2)
    speed_box_y1 = speed_box_y2 - speed_text_size[1] - speed_baseline - (speed_padding * 2)

    cv2.rectangle(processed, (speed_box_x1, speed_box_y1), (speed_box_x2, speed_box_y2), (0, 0, 0), -1)
    cv2.rectangle(processed, (speed_box_x1, speed_box_y1), (speed_box_x2, speed_box_y2), (255, 255, 255), 1)
    cv2.putText(
        processed,
        speed_label,
        (speed_box_x1 + speed_padding, speed_box_y2 - speed_padding - speed_baseline),
        font,
        speed_font_scale,
        (255, 255, 255),
        speed_thickness,
        cv2.LINE_AA,
    )

    return processed

def run_camera_and_stream(shutdown_event, sensor_state: SensorState): 
    Gst.init(None)
    TARGET_IP, PORT = "192.168.0.160", 5000
    width, height, fps, bitrate = 864, 648, 20, 800

    in_pipeline_str = (
        "libcamerasrc ! "
        f"video/x-raw,width={width},height={height},format=NV12,framerate={fps}/1 ! "
        "videoconvert ! video/x-raw,format=BGR ! "
        "appsink name=insink sync=false max-buffers=1 drop=true"
    )

    out_pipeline_str = (
        "appsrc name=outsrc is-live=true do-timestamp=true format=time ! "
        f"video/x-raw,format=BGR,width={width},height={height},framerate={fps}/1 ! "
        "videoconvert ! "
        f"x264enc tune=zerolatency speed-preset=ultrafast bitrate={bitrate} key-int-max=15 bframes=0 ! "
        "rtph264pay config-interval=1 pt=96 ! "
        f"udpsink host={TARGET_IP} port={PORT} sync=false async=false"
    )

    in_pipe, out_pipe = Gst.parse_launch(in_pipeline_str), Gst.parse_launch(out_pipeline_str)
    insink, outsrc = in_pipe.get_by_name("insink"), out_pipe.get_by_name("outsrc")
    insink.set_property("emit-signals", True)

    in_pipe.set_state(Gst.State.PLAYING)
    out_pipe.set_state(Gst.State.PLAYING)

    frame_duration_ns, pts = int(1e9 / fps), 0

    try:
        while not shutdown_event.is_set():
            if tcp_server.new_client_connected:
                pts = 0 
                tcp_server.new_client_connected = False

            sample = insink.emit("pull-sample")
            if sample is None: continue

            buf = sample.get_buffer()
            ok, mapinfo = buf.map(Gst.MapFlags.READ)
            if not ok: continue
            frame = np.frombuffer(mapinfo.data, np.uint8).reshape((height, width, 3))
            buf.unmap(mapinfo)

            threshold = get_current_stop_dist()
            processed = apply_burned_in_processing(frame, sensor_state, threshold)
            processed = np.ascontiguousarray(processed)

            out_buf = Gst.Buffer.new_allocate(None, processed.nbytes, None)
            out_buf.fill(0, processed.tobytes())
            out_buf.pts = out_buf.dts = pts
            out_buf.duration = frame_duration_ns
            pts += frame_duration_ns

            if outsrc.emit("push-buffer", out_buf) != Gst.FlowReturn.OK: break
    finally:
        in_pipe.set_state(Gst.State.NULL)
        out_pipe.set_state(Gst.State.NULL)
