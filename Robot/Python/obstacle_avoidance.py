import math
import time
from threading import Lock

from arduino_serial import send_speed
from buzzer_thread import set_buzzer_active
from control_lock import set_autonomous_maneuver_active
from obstacle_detected_ToF import (
    get_current_obstacle_dist,
    get_current_stop_dist,
    get_obstacle_detected,
    get_obstacle_detected_final,
    get_obstacle_trigger_source,
)

_uart_tx_queue = None
_sensor_state = None
_latest_environment_lock = Lock()
_latest_detections = []
_latest_img_width = None
ODOM_THETA_IS_RADIANS = False
WALL_DISPLAY_DISTANCE_CM = 30
WALL_MANEUVER_DISTANCE_CM = 15
WALL_MIN_VALID_DISTANCE_MM = 10.0
TOF_FOV_H_DEG = 63.0
WALL_FIT_MAX_DISTANCE_MM = 600.0
WALL_FIT_NEAR_BAND_MM = 180.0
WALL_LINE_INLIER_MM = 45.0
WALL_LINE_MIN_INLIERS = 3
WALL_PARALLEL_MIN_TURN_DEG = 8.0
WALL_PARALLEL_MAX_TURN_DEG = 180.0
WALL_CORNER_SECOND_TURN_DEG = 90.0
WALL_PARALLEL_SETTLE_SECONDS = 0.15
WALL_FRONT_COLUMN_FRACTION = 0.25
WALL_FRONT_MIN_CLOSE_SAMPLES = 3
WALL_FRONT_MIN_CLOSE_COLUMNS = 2
CONE_CRASH_DISTANCE_CM = 25
NEAR_SIDE_MIN_DISTANCE_CM = 15
NEAR_SIDE_MAX_DISTANCE_CM = 20
NEAR_SIDE_TURN_DEG = 17.0
NEAR_SIDE_TURN_COOLDOWN_SECONDS = 1.0
# STAIRCASE_TURN_DEG = 70.0
# STAIRCASE_SIDE_STEP_CM = 8
# STAIRCASE_CLEAR_STEP_CM = 10
# STAIRCASE_DRIVE_SPEED = 100
# STAIRCASE_MAX_ATTEMPTS = 4
# STAIRCASE_TURN_TOLERANCE_DEG = 7.0
# STAIRCASE_TURN_MIN_SPEED = 40
# STAIRCASE_TURN_MAX_SPEED = 80
# STAIRCASE_TURN_SLEW_STEP = 5

STATE_FORWARD = "FORWARD"
STATE_ADJUST_STEERING = "ADJUST_STEERING"
STATE_STAIRCASE_AVOIDANCE = "STAIRCASE_AVOIDANCE"
STATE_WALL_MANEUVER = "WALL_MANEUVER"

ENV_CLEAR = "CLEAR"
ENV_NEAR = "NEAR"
ENV_CRASH = "CRASH"
ENV_WALL = "WALL"

_last_near_side_turn_time = 0.0
_active_maneuver_environment = None


class ManeuverPreempted(Exception):
    def __init__(self, environment_state):
        super().__init__(f"Maneuver preempted by {environment_state}")
        self.environment_state = environment_state


def _tof_dist_to_cm(tof_dist):
    if tof_dist is None:
        return None

    return float(tof_dist) / 10.0


def _tof_wall_display_detected(tof_dist):
    tof_dist_cm = _tof_dist_to_cm(tof_dist)
    return tof_dist_cm is not None and tof_dist_cm < WALL_DISPLAY_DISTANCE_CM


def _tof_wall_maneuver_detected(tof_dist):
    tof_dist_cm = _tof_dist_to_cm(tof_dist)
    return tof_dist_cm is not None and tof_dist_cm < WALL_MANEUVER_DISTANCE_CM


def classify_detection_box(bbox, img_width):
    x_min, _y_min, x_max, _y_max = bbox[:4]
    box_dist_cm = 999
    if len(bbox) >= 5:
        box_dist_cm = float(bbox[4])
    label = bbox[5] if len(bbox) >= 6 else None

    center_x = (x_min + x_max) / 2.0
    middle_min = img_width * 0.1
    middle_max = img_width * 0.9
    left_max = img_width * 0.1
    right_min = img_width * 0.9

    if label == "CONE" and middle_min <= center_x <= middle_max and box_dist_cm < CONE_CRASH_DISTANCE_CM:
        return "CRASH"

    if middle_min <= center_x <= middle_max and box_dist_cm < 15:
        return "CRASH"

    #if (center_x<left_max or center_x>right_min ) or 15<box_dist_cm < 30:
    if box_dist_cm < 30:
        return "NEAR"

    return "CLEAR"


def classify_environment_objects(tof_dist, detections, img_width):
    if not detections:
        if _tof_wall_display_detected(tof_dist):
            return [{"bbox": None, "state": "WALL", "distance_cm": _tof_dist_to_cm(tof_dist)}]
        return []

    classifications = []
    for bbox in detections:
        distance_cm = 999
        if len(bbox) >= 5:
            distance_cm = float(bbox[4])

        classifications.append(
            {
                "bbox": bbox[:4],
                "state": classify_detection_box(bbox, img_width),
                "distance_cm": distance_cm,
            }
        )

    return classifications


def analyze_environment(tof_dist, detections, img_width):
    """
    Fuse ToF distance with camera bounding boxes.

    detections should contain boxes in [x_min, y_min, x_max, y_max, dist_cm]
    format. If a box has no distance, [x_min, y_min, x_max, y_max], its
    distance is treated as 999 cm.

    tof_dist is still used when the camera has no detections, so the robot can
    classify a ToF-only obstacle as a wall.
    """
    classifications = classify_environment_objects(tof_dist, detections, img_width)
    if _tof_wall_maneuver_detected(tof_dist) and any(item["state"] == "WALL" for item in classifications):
        return "WALL"

    for item in classifications:
        if item["state"] == "CRASH":
            return "CRASH"
        if item["state"] == "NEAR":
            return "NEAR"

    return "CLEAR"


def normalize_environment_state(environment_state):
    if environment_state == "NEAR":
        return ENV_NEAR
    if environment_state == "CRASH":
        return ENV_CRASH
    if environment_state == "WALL":
        return ENV_WALL
    return ENV_CLEAR


def _get_current_environment_state():
    detections, img_width = get_latest_environment_data()
    if img_width is None:
        return ENV_CLEAR

    return normalize_environment_state(
        analyze_environment(get_current_obstacle_dist(), detections, img_width)
    )


def _is_close_obstacle_environment(environment_state):
    return environment_state in (ENV_CRASH, ENV_WALL)


def _check_maneuver_preemption():
    if _active_maneuver_environment is None:
        return

    environment_state = _get_current_environment_state()
    if environment_state not in (ENV_CRASH, ENV_WALL):
        return
    if environment_state == _active_maneuver_environment:
        return
    if _active_maneuver_environment == ENV_CRASH and environment_state == ENV_WALL:
        return

    raise ManeuverPreempted(environment_state)


def update_environment_data(detections, img_width):
    global _latest_detections, _latest_img_width

    with _latest_environment_lock:
        _latest_detections = [list(detection) for detection in detections]
        _latest_img_width = img_width


def get_latest_environment_data():
    with _latest_environment_lock:
        return [list(detection) for detection in _latest_detections], _latest_img_width


def _get_near_side_turn_deg(detections, img_width):
    if img_width is None:
        return None

    left_max = img_width * 0.1
    right_min = img_width * 0.9

    nearest_side_detection = None
    nearest_side_distance_cm = None
    for bbox in detections:
        if len(bbox) < 5:
            continue

        x_min, _y_min, x_max, _y_max = bbox[:4]
        distance_cm = float(bbox[4])
        center_x = (x_min + x_max) / 2.0
        if not (NEAR_SIDE_MIN_DISTANCE_CM <= distance_cm <= NEAR_SIDE_MAX_DISTANCE_CM):
            continue
        if not (center_x < left_max or center_x > right_min):
            continue

        if nearest_side_distance_cm is None or distance_cm < nearest_side_distance_cm:
            nearest_side_detection = center_x
            nearest_side_distance_cm = distance_cm

    if nearest_side_detection is None:
        return None

    if nearest_side_detection < left_max:
        return -NEAR_SIDE_TURN_DEG
    return NEAR_SIDE_TURN_DEG


def _get_staircase_away_turn_deg(detections, img_width):
    if img_width is None or not detections:
        return STAIRCASE_TURN_DEG

    closest_detection = None
    closest_distance_cm = None
    for bbox in detections:
        if len(bbox) < 4:
            continue

        distance_cm = float(bbox[4]) if len(bbox) >= 5 else 999.0
        if closest_distance_cm is None or distance_cm < closest_distance_cm:
            x_min, _y_min, x_max, _y_max = bbox[:4]
            closest_detection = (x_min + x_max) / 2.0
            closest_distance_cm = distance_cm

    if closest_detection is None:
        return STAIRCASE_TURN_DEG

    if closest_detection < img_width / 2.0:
        return -STAIRCASE_TURN_DEG
    return STAIRCASE_TURN_DEG


def _camera_crash_blocked():
    detections, img_width = get_latest_environment_data()
    if img_width is None:
        return False

    return any(
        classify_detection_box(bbox, img_width) == ENV_CRASH
        for bbox in detections
    )


def _staircase_turn_to_heading(turn_deg):
    return turn_to_heading(
        turn_deg,
        tolerance_deg=STAIRCASE_TURN_TOLERANCE_DEG,
        min_speed=STAIRCASE_TURN_MIN_SPEED,
        max_speed=STAIRCASE_TURN_MAX_SPEED,
        speed_slew_step=STAIRCASE_TURN_SLEW_STEP,
    )


def _turn_to_absolute_heading(target_heading):
    current_heading = _get_current_heading()
    if current_heading is None:
        print("[STAIRCASE] Cannot turn back: no heading data")
        return False

    return _staircase_turn_to_heading(_heading_error(target_heading, current_heading))


def _staircase_wall_blocked():
    return _front_wall_close(_get_latest_tof_map())


def _staircase_switch_to_wall_maneuver():
    print("[STAIRCASE] Wall detected in drive direction; switching to wall maneuver")
    return wall_maneuver(ENV_WALL)


def run_forward_controller():
    pass


def adjust_steering(environment_state):
    global _last_near_side_turn_time

    now = time.time()
    if now - _last_near_side_turn_time < NEAR_SIDE_TURN_COOLDOWN_SECONDS:
        return

    detections, img_width = get_latest_environment_data()
    turn_deg = _get_near_side_turn_deg(detections, img_width)
    if turn_deg is None:
        return

    print(f"[NEAR] Side obstacle detected; turning {turn_deg:.1f} deg away")
    set_autonomous_maneuver_active(True)
    try:
        turn_to_heading(turn_deg, tolerance_deg=5.0, min_speed=65, max_speed=120, timeout=2.0)
    finally:
        set_autonomous_maneuver_active(False)
        _last_near_side_turn_time = time.time()


def staircase_avoidance(environment_state):
    original_heading = _get_current_heading()
    if original_heading is None:
        print("[STAIRCASE] Cannot start: no heading data")
        return False

    detections, img_width = get_latest_environment_data()
    away_turn_deg = _get_staircase_away_turn_deg(detections, img_width)

    set_autonomous_maneuver_active(True)
    set_buzzer_active(True)
    try:
        for attempt in range(1, STAIRCASE_MAX_ATTEMPTS + 1):
            print(f"[STAIRCASE] Attempt {attempt}: turn {away_turn_deg:.1f} deg away")
            if not _staircase_turn_to_heading(away_turn_deg):
                return False

            if _staircase_wall_blocked():
                return _staircase_switch_to_wall_maneuver()

            print(f"[STAIRCASE] Attempt {attempt}: drive {STAIRCASE_SIDE_STEP_CM} cm")
            if not drive_distance(STAIRCASE_SIDE_STEP_CM, STAIRCASE_DRIVE_SPEED):
                return False

            print("[STAIRCASE] Returning to original heading")
            if not _turn_to_absolute_heading(original_heading):
                return False

            time.sleep(0.1)
            if _camera_crash_blocked():
                print("[STAIRCASE] Crash still detected; repeating staircase step")
                continue

            if _staircase_wall_blocked():
                return _staircase_switch_to_wall_maneuver()

            print(f"[STAIRCASE] Path clear; drive {STAIRCASE_CLEAR_STEP_CM} cm forward")
            return drive_distance(STAIRCASE_CLEAR_STEP_CM, STAIRCASE_DRIVE_SPEED)

        print("[STAIRCASE] Path still blocked after max attempts")
        return False
    finally:
        set_autonomous_maneuver_active(False)


def _get_latest_tof_map():
    if _sensor_state is None:
        return None

    with _sensor_state.lock:
        if _sensor_state.tof is None:
            return None
        return _sensor_state.tof.copy()


def _point_line_distance_mm(point, line_a, line_b):
    px, pz = point
    ax, az = line_a
    bx, bz = line_b
    dx = bx - ax
    dz = bz - az
    denom = math.hypot(dx, dz)
    if denom <= 1e-6:
        return float("inf")
    return abs((dz * px) - (dx * pz) + (bx * az) - (bz * ax)) / denom


def _fit_line_angle_deg(points):
    if len(points) < 2:
        return None

    mean_x = sum(point[0] for point in points) / len(points)
    mean_z = sum(point[1] for point in points) / len(points)
    s_xx = sum((point[0] - mean_x) ** 2 for point in points)
    s_zz = sum((point[1] - mean_z) ** 2 for point in points)
    s_xz = sum((point[0] - mean_x) * (point[1] - mean_z) for point in points)
    if s_xx + s_zz <= 1e-6:
        return None

    return math.degrees(0.5 * math.atan2(2.0 * s_xz, s_xx - s_zz))


def _dominant_wall_line_angle_deg(points):
    best_inliers = []
    best_score = None

    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            line_a = (points[i][0], points[i][1])
            line_b = (points[j][0], points[j][1])
            if math.hypot(line_b[0] - line_a[0], line_b[1] - line_a[1]) < 40.0:
                continue

            inliers = []
            dist_sum = 0.0
            for x_mm, z_mm, sensor_dist_mm in points:
                point = (x_mm, z_mm)
                line_dist = _point_line_distance_mm(point, line_a, line_b)
                if line_dist <= WALL_LINE_INLIER_MM:
                    inliers.append(point)
                    dist_sum += sensor_dist_mm

            if len(inliers) < WALL_LINE_MIN_INLIERS:
                continue

            span_x = max(point[0] for point in inliers) - min(point[0] for point in inliers)
            span_z = max(point[1] for point in inliers) - min(point[1] for point in inliers)
            span = math.hypot(span_x, span_z)
            avg_dist = dist_sum / len(inliers)
            score = (len(inliers), span, -avg_dist)

            if best_score is None or score > best_score:
                best_score = score
                best_inliers = inliers

    if len(best_inliers) >= WALL_LINE_MIN_INLIERS:
        return _fit_line_angle_deg(best_inliers)

    near_points = [(x_mm, z_mm) for x_mm, z_mm, _dist_mm in points]
    return _fit_line_angle_deg(near_points)


def _estimate_wall_parallel_turn_deg(tof_map):
    if tof_map is None:
        return None

    rows = min(6, tof_map.shape[0])
    cols = tof_map.shape[1]
    if rows <= 0 or cols < 2:
        return None

    points = []
    half_fov = TOF_FOV_H_DEG / 2.0
    col_step = TOF_FOV_H_DEG / cols

    for r in range(rows):
        for c in range(cols):
            dist_mm = float(tof_map[r, c])
            if dist_mm < WALL_MIN_VALID_DISTANCE_MM or dist_mm > WALL_FIT_MAX_DISTANCE_MM:
                continue

            angle_deg = -half_fov + ((c + 0.5) * col_step)
            angle_rad = math.radians(angle_deg)
            x_mm = dist_mm * math.sin(angle_rad)
            z_mm = dist_mm * math.cos(angle_rad)
            points.append((x_mm, z_mm, dist_mm))

    if len(points) < 2:
        return None

    nearest_dist = min(point[2] for point in points)
    wall_points = [
        (x_mm, z_mm, dist_mm)
        for x_mm, z_mm, dist_mm in points
        if dist_mm <= nearest_dist + WALL_FIT_NEAR_BAND_MM
    ]
    if len(wall_points) < 2:
        return None

    wall_angle_from_left_right_axis = _dominant_wall_line_angle_deg(wall_points)
    if wall_angle_from_left_right_axis is None:
        return None

    turn_right_candidate = 90.0 - wall_angle_from_left_right_axis
    turn_left_candidate = -90.0 - wall_angle_from_left_right_axis
    turn_deg = (
        turn_right_candidate
        if abs(turn_right_candidate) <= abs(turn_left_candidate)
        else turn_left_candidate
    )

    turn_deg = -turn_deg
    turn_deg = max(-WALL_PARALLEL_MAX_TURN_DEG, min(WALL_PARALLEL_MAX_TURN_DEG, turn_deg))
    if abs(turn_deg) < WALL_PARALLEL_MIN_TURN_DEG:
        return 0.0

    return turn_deg


def _valid_wall_distances(distances, max_distance_mm):
    return [
        float(dist)
        for dist in distances
        if WALL_MIN_VALID_DISTANCE_MM <= float(dist) <= max_distance_mm
    ]


def _median(values):
    if not values:
        return None

    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def _front_wall_close(tof_map):
    if tof_map is None:
        return False

    rows = min(6, tof_map.shape[0])
    cols = tof_map.shape[1]
    if rows <= 0 or cols <= 0:
        return False

    center_width = max(1, int(round(cols * WALL_FRONT_COLUMN_FRACTION)))
    start_col = max(0, (cols - center_width) // 2)
    end_col = min(cols, start_col + center_width)
    close_limit_mm = WALL_MANEUVER_DISTANCE_CM * 10.0

    close_samples = 0
    close_cols = set()
    for r in range(rows):
        for c in range(start_col, end_col):
            dist_mm = float(tof_map[r, c])
            if WALL_MIN_VALID_DISTANCE_MM <= dist_mm <= close_limit_mm:
                close_samples += 1
                close_cols.add(c)
                min_close_cols = min(WALL_FRONT_MIN_CLOSE_COLUMNS, center_width)
                if (
                    close_samples >= WALL_FRONT_MIN_CLOSE_SAMPLES
                    and len(close_cols) >= min_close_cols
                ):
                    return True

    return False


def _turn_toward_more_open_side_deg(tof_map):
    if tof_map is None:
        return 90.0

    rows = min(6, tof_map.shape[0])
    cols = tof_map.shape[1]
    if rows <= 0 or cols < 2:
        return 90.0

    mid_col = cols // 2
    left_distances = _valid_wall_distances(
        (tof_map[r, c] for r in range(rows) for c in range(0, mid_col)),
        WALL_FIT_MAX_DISTANCE_MM,
    )
    right_distances = _valid_wall_distances(
        (tof_map[r, c] for r in range(rows) for c in range(mid_col, cols)),
        WALL_FIT_MAX_DISTANCE_MM,
    )

    left_space_mm = _median(left_distances)
    right_space_mm = _median(right_distances)
    if left_space_mm is None and right_space_mm is None:
        return 90.0
    if left_space_mm is None:
        return 90.0
    if right_space_mm is None:
        return -90.0

    return 90.0 if left_space_mm > right_space_mm else -90.0


def _turn_with_same_direction(turn_deg, magnitude_deg):
    if turn_deg < 0.0:
        return -abs(magnitude_deg)
    return abs(magnitude_deg)


def _wall_is_safe_to_follow(tof_map):
    return (
        _estimate_wall_parallel_turn_deg(tof_map) == 0.0
        and not _front_wall_close(tof_map)
    )


def turn_parallel_to_wall():
    tof_map = _get_latest_tof_map()
    turn_deg = _estimate_wall_parallel_turn_deg(tof_map)

    if turn_deg is None:
        turn_deg = _turn_toward_more_open_side_deg(tof_map)
        print(f"[WALL] Step 1: could not estimate wall angle; turning {turn_deg:.1f} deg")
    elif turn_deg == 0.0:
        if not _front_wall_close(tof_map):
            print("[WALL] Step 1: already close to parallel")
            return True

        turn_deg = _turn_toward_more_open_side_deg(tof_map)
        print(
            f"[WALL] Step 1: front wall is close but estimate is parallel; "
            f"turning {turn_deg:.1f} deg"
        )
    else:
        print(f"[WALL] Step 1: turning {turn_deg:.1f} deg to be parallel to first wall")

    if not turn_to_heading(turn_deg):
        return False

    time.sleep(WALL_PARALLEL_SETTLE_SECONDS)
    if not _front_wall_close(_get_latest_tof_map()):
        print("[WALL] Step 2: front is clear; no corner turn needed")
        return True

    second_turn_deg = _turn_with_same_direction(turn_deg, WALL_CORNER_SECOND_TURN_DEG)
    print(
        f"[WALL] Step 2: wall still in front, corner detected; "
        f"turning {second_turn_deg:.1f} deg in the same direction"
    )
    return turn_to_heading(second_turn_deg)


def wall_maneuver(environment_state):
    set_buzzer_active(True)
    return turn_parallel_to_wall()


class RobotBehaviorManager:
    def __init__(self):
        self.state = STATE_FORWARD
        self.last_environment_state = None

    def _transition(self, next_state, environment_state):
        if self.state == next_state and self.last_environment_state == environment_state:
            return False

        print(f"[MANAGER] {self.state} -> {next_state} ({environment_state})")
        self.state = next_state
        self.last_environment_state = environment_state
        print(f"[STATE] {self.state}")
        return True

    def _run_maneuver(self, environment_state, maneuver_func):
        global _active_maneuver_environment

        previous_environment = _active_maneuver_environment
        _active_maneuver_environment = environment_state
        try:
            return maneuver_func(environment_state)
        finally:
            _active_maneuver_environment = previous_environment

    def _handle_environment_state(self, environment_state):
        if environment_state == ENV_NEAR:
            self._transition(STATE_FORWARD, environment_state)
            run_forward_controller()
        elif environment_state == ENV_CRASH:
            self._transition(STATE_FORWARD, environment_state)
            run_forward_controller()
        elif environment_state == ENV_WALL:
            if _wall_is_safe_to_follow(_get_latest_tof_map()):
                self._transition(STATE_FORWARD, ENV_CLEAR)
                run_forward_controller()
                return self.state

            entered_state = self._transition(STATE_WALL_MANEUVER, environment_state)
            if entered_state:
                maneuver_done = self._run_maneuver(environment_state, wall_maneuver)
                if maneuver_done:
                    self._transition(STATE_FORWARD, ENV_CLEAR)
                    run_forward_controller()
        else:
            self._transition(STATE_FORWARD, environment_state)
            run_forward_controller()

    def step(self, tof_dist, detections, img_width):
        if img_width is None:
            run_forward_controller()
            return self.state

        environment_state = normalize_environment_state(
            analyze_environment(tof_dist, detections, img_width)
        )

        for _preempt_count in range(3):
            try:
                self._handle_environment_state(environment_state)
                return self.state
            except ManeuverPreempted as preempted:
                send_speed(0, 0, _uart_tx_queue)
                print(f"[MANAGER] Canceling maneuver; starting {preempted.environment_state}")
                self.last_environment_state = None
                environment_state = preempted.environment_state

        print("[MANAGER] Too many maneuver preemptions; stopping")
        send_speed(0, 0, _uart_tx_queue)
        return self.state


def _normalize_angle(angle):
    return angle % 360.0


def _heading_error(target_angle, current_angle):
    return (target_angle - current_angle + 180.0) % 360.0 - 180.0


def _step_toward(current_value, target_value, max_step):
    if current_value < target_value:
        return min(current_value + max_step, target_value)
    if current_value > target_value:
        return max(current_value - max_step, target_value)
    return current_value


def _get_current_heading():
    if _sensor_state is None:
        raise RuntimeError("turn_to_heading needs sensor_state. Start obstacle_avoidance first.")

    with _sensor_state.lock:
        odom_data = dict(_sensor_state.odom or {})

    if "theta" in odom_data and odom_data["theta"] is not None:
        theta = float(odom_data["theta"])
        if ODOM_THETA_IS_RADIANS:
            theta *= 57.29577951308232
        return _normalize_angle(theta)

    return None


def _get_current_pose():
    if _sensor_state is None:
        raise RuntimeError("drive_distance needs sensor_state. Start obstacle_avoidance first.")

    with _sensor_state.lock:
        odom_data = dict(_sensor_state.odom or {})

    x = odom_data.get("x")
    y = odom_data.get("y")
    theta = odom_data.get("theta")
    if x is None or y is None or theta is None:
        return None

    theta = float(theta)
    if ODOM_THETA_IS_RADIANS:
        theta *= 57.29577951308232

    return float(x), float(y), _normalize_angle(theta)


def turn_to_heading(
    target_angle,
    kp=1.25,
    tolerance_deg=5.0,
    min_speed=55,
    max_speed=120,
    timeout=5.0,
    speed_slew_step=8,
):
    """
    Rotate to an absolute heading using P-control.

    Heading is read from odometry theta. In the current Arduino sketch theta is
    already sent in degrees. Set ODOM_THETA_IS_RADIANS=True if firmware changes.
    """
    if _uart_tx_queue is None:
        raise RuntimeError("turn_to_heading needs uart_tx_queue. Start obstacle_avoidance first.")

    target_angle = _normalize_angle(float(_get_current_heading() + target_angle))
    start_time = time.time()
    last_heading = None
    settled_samples = 0
    last_left_speed = 0.0
    last_right_speed = 0.0

    while time.time() - start_time < timeout:
        _check_maneuver_preemption()
        current_heading = _get_current_heading()
        if current_heading is None:
            send_speed(0, 0, _uart_tx_queue)
            time.sleep(0.02)
            continue

        last_heading = current_heading
        error = _heading_error(target_angle, current_heading)

        if abs(error) <= tolerance_deg:
            settled_samples += 1
            if settled_samples >= 3:
                send_speed(0, 0, _uart_tx_queue)
                print(f"[TURN] Reached heading {current_heading:.1f} deg")
                return True
            send_speed(0, 0, _uart_tx_queue)
            last_left_speed = 0.0
            last_right_speed = 0.0
            time.sleep(0.05)
            continue
        else:
            settled_samples = 0

        turn_speed = abs(kp * error)
        if abs(error) < 25.0:
            turn_speed *= max(0.45, abs(error) / 25.0)
        turn_speed = max(min_speed, min(max_speed, turn_speed))

        if error > 0:
            target_left_speed = -turn_speed
            target_right_speed = turn_speed
        else:
            target_left_speed = turn_speed
            target_right_speed = -turn_speed

        left_speed = _step_toward(last_left_speed, target_left_speed, speed_slew_step)
        right_speed = _step_toward(last_right_speed, target_right_speed, speed_slew_step)
        last_left_speed = left_speed
        last_right_speed = right_speed

        send_speed(left_speed, right_speed, _uart_tx_queue)
        time.sleep(0.02)

    send_speed(0, 0, _uart_tx_queue)
    if last_heading is None:
        print("[TURN] Timeout: no heading data available")
    else:
        error = _heading_error(target_angle, last_heading)
        print(f"[TURN] Timeout at {last_heading:.1f} deg, error {error:.1f} deg")
    return False


def drive_distance( cm, speed, heading_kp=1.2, tolerance_cm=1.0, slow_down_cm=8.0, min_speed=60, timeout=None):
    """
    Drive straight for a requested distance using encoder-based odometry.

    Distance is measured from odometry x/y in millimeters. The robot holds the
    starting odometry heading with a small P correction while driving.
    """
    if _uart_tx_queue is None:
        raise RuntimeError("drive_distance needs uart_tx_queue. Start obstacle_avoidance first.")

    target_mm = abs(float(cm)) * 10.0
    if target_mm == 0:
        send_speed(0, 0, _uart_tx_queue)
        return True

    base_speed = abs(float(speed))
    if base_speed == 0:
        send_speed(0, 0, _uart_tx_queue)
        return False

    direction = 1 if float(cm) > 0 else -1
    if float(speed) < 0:
        direction *= -1

    start_pose = None
    start_time = time.time()
    if timeout is None:
        timeout = max(3.0, target_mm / max(base_speed, 1.0) * 4.0)

    while time.time() - start_time < timeout:
        _check_maneuver_preemption()
        start_pose = _get_current_pose()
        if start_pose is not None:
            break
        send_speed(0, 0, _uart_tx_queue)
        time.sleep(0.02)

    if start_pose is None:
        print("[DRIVE] Timeout: no odometry data available")
        return False

    start_x, start_y, start_heading = start_pose
    tolerance_mm = abs(float(tolerance_cm)) * 10.0
    slow_down_mm = max(abs(float(slow_down_cm)) * 10.0, tolerance_mm + 1.0)

    while time.time() - start_time < timeout:
        _check_maneuver_preemption()
        pose = _get_current_pose()
        if pose is None:
            send_speed(0, 0, _uart_tx_queue)
            time.sleep(0.02)
            continue

        x, y, heading = pose
        traveled_mm = ((x - start_x) ** 2 + (y - start_y) ** 2) ** 0.5
        remaining_mm = target_mm - traveled_mm

        if remaining_mm <= tolerance_mm:
            send_speed(0, 0, _uart_tx_queue)
            print(f"[DRIVE] Reached distance {traveled_mm / 10.0:.1f} cm")
            return True

        speed_scale = min(1.0, max(0.35, remaining_mm / slow_down_mm))
        forward_speed = max(min_speed, base_speed * speed_scale) * direction

        heading_error = _heading_error(start_heading, heading)
        correction = heading_kp * heading_error

        left_speed = forward_speed - correction
        right_speed = forward_speed + correction
        send_speed(left_speed, right_speed, _uart_tx_queue)
        time.sleep(0.02)

    send_speed(0, 0, _uart_tx_queue)
    print("[DRIVE] Timeout before reaching target distance")
    return False


def obstacle_avoidance(uart_tx_queue, sensor_state):
    global _uart_tx_queue, _sensor_state
    _uart_tx_queue = uart_tx_queue
    _sensor_state = sensor_state

    FS = 5
    MIN_INTERVAL = 1 / FS
    last_send_time = 0.0
    manager = RobotBehaviorManager()

    while True:
        now = time.time()
        if now - last_send_time >= MIN_INTERVAL:
            last_send_time = now
            detections, img_width = get_latest_environment_data()
            tof_dist = get_current_obstacle_dist()
            current_state = manager.step(tof_dist, detections, img_width)
            should_buzz = current_state in (STATE_STAIRCASE_AVOIDANCE, STATE_WALL_MANEUVER)
            set_autonomous_maneuver_active(
                current_state in (STATE_STAIRCASE_AVOIDANCE, STATE_WALL_MANEUVER)
            )
            set_buzzer_active(should_buzz)

        time.sleep(0.02)

    # while True:
    #     if get_obstacle_detected_final():
    #         now = time.time()
    #         if now - last_send_time >= MIN_INTERVAL:
    #             last_send_time = now
    #             send_buzzer(1, uart_tx_queue)
    #             if get_obstacle_detected():
    #                 final_dist = get_current_obstacle_dist()
    #                 current_stop_dist = get_current_stop_dist()
    #                 trigger_source = get_obstacle_trigger_source()
    #                 print(
    #                     f"[AVOID] STOP! Dist: {final_dist:.0f}mm "
    #                     f"(Limit: {current_stop_dist:.0f}) Src: {trigger_source}"
    #                 )
    #                 #print("hello")
    #                 #turn_to_heading(90)
    #                 #drive_distance(10,120)
    #                 #print("hiuiiiiiiiii")
                    
    #             else:
    #                 print("[AVOID] STOP! Camera obstacle detected")

        # time.sleep(0.02)
