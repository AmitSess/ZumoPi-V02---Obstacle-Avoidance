import math
import time
from collections import deque
from arduino_serial import send_speed
from control_lock import get_autonomous_maneuver_active
from obstacle_detected_ToF import get_current_obstacle_dist, get_obstacle_trigger_source, get_tof_data
from obstacle_avoidance import get_latest_environment_data

# constants
JOY_MAX = 32767
JOY_MIN = -32768
FS = 10
MIN_INTERVAL = 1 / FS
ALPHA = 0.95
DEADZONE = 0.05
WALL_MANEUVER_DISTANCE_CM = 18
WALL_SPEED_LIMIT_DISTANCE_CM = 25
WALL_SPEED_LIMIT = 90
OBJECT_SPEED_LIMIT_START_CM = 30
OBJECT_SPEED_LIMIT_FULL_CM = 15
OBJECT_SPEED_LIMIT = 70
OBJECT_SPEED_LIMIT_DEBUG_ENABLED = False
OBJECT_SPEED_LIMIT_DEBUG_INTERVAL = 1.0
OBJECT_STEER_START_CM = 30
OBJECT_STEER_FULL_CM = 15
OBJECT_STEER_GAIN = 0.55
OBJECT_STEER_ASSIST_WEIGHT = 0.75
OBJECT_STEER_CENTER_DEADBAND = 0.12
START_ATTENUATION_MM = 330
FULL_BLOCK_MM = 90
VFF_MIN_VALID_DIST_MM = 30
VFF_LATERAL_USER_AUTHORITY = 0.25
VFF_SMOOTHING_ALPHA = 0.75
VFF_DEBUG_ENABLED = False
VFF_DEBUG_INTERVAL = 1.0

# state
_last_send_time = 0.0
_last_object_speed_debug_time = 0.0
cmd_queue = deque(maxlen=2)
stick_active = False

def calc_angle_force(x, y):
    angle = math.degrees(math.atan2(y, x))
    if angle < 0:
        angle += 360
    force = ALPHA * math.sqrt(x**2 + y**2)
    return angle, force

def calc_velocity(angle, force):
    joy_y = math.sin(math.radians(angle)) * force * 200
    joy_x = math.cos(math.radians(angle)) * force * 200
    left = round(joy_y + joy_x)
    right = round(joy_y - joy_x)
    return left, right


def calc_velocity_from_axes(joy_x, joy_y):
    left = round((joy_y + joy_x) * 200)
    right = round((joy_y - joy_x) * 200)
    return left, right


def _clamp(value, lower, upper):
    return max(lower, min(upper, value))


class VirtualForceField:
    def __init__(self):
        self.left_resistance = 0.0
        self.right_resistance = 0.0
        self.last_debug_time = 0.0

    def update(self, tof_grid, x_cmd, y_cmd, object_info=None):
        left_distance = self._side_distance(tof_grid, side="left")
        right_distance = self._side_distance(tof_grid, side="right")
        left_raw = self._resistance_for_distance(left_distance)
        right_raw = self._resistance_for_distance(right_distance)

        self.left_resistance = self._smooth(self.left_resistance, left_raw)
        self.right_resistance = self._smooth(self.right_resistance, right_raw)

        original_x_cmd = x_cmd
        original_y_cmd = y_cmd
        modified_x_cmd = x_cmd
        modified_y_cmd = y_cmd
        if x_cmd > 0:
            modified_x_cmd = x_cmd * self._attenuation_scale(self.right_resistance)
        elif x_cmd < 0:
            modified_x_cmd = x_cmd * self._attenuation_scale(self.left_resistance)

        if y_cmd > 0:
            forward_resistance = max(self.left_resistance, self.right_resistance)
            modified_y_cmd = y_cmd * (1.0 - forward_resistance)

        object_turn_direction = None
        object_turn_resistance = 0.0
        object_dist_cm = None
        if y_cmd > 0 and object_info is not None:
            object_dist_cm = object_info.get("distance_cm")
            object_turn_direction = self._object_turn_direction(
                object_info,
                left_distance,
                right_distance,
            )
            object_turn_resistance = self._object_turn_resistance(object_dist_cm)
            if object_turn_direction is not None and object_turn_resistance > 0.0:
                turn_assist = (
                    object_turn_direction *
                    abs(y_cmd) *
                    OBJECT_STEER_GAIN *
                    object_turn_resistance
                )
                modified_x_cmd += turn_assist * OBJECT_STEER_ASSIST_WEIGHT
                modified_x_cmd = _clamp(modified_x_cmd, -1.0, 1.0)

        debug_info = {
            "left_distance": left_distance,
            "right_distance": right_distance,
            "left_resistance": self.left_resistance,
            "right_resistance": self.right_resistance,
            "object_distance_cm": object_dist_cm,
            "object_turn_direction": object_turn_direction,
            "object_turn_resistance": object_turn_resistance,
            "original_x_cmd": original_x_cmd,
            "modified_x_cmd": modified_x_cmd,
            "original_y_cmd": original_y_cmd,
            "modified_y_cmd": modified_y_cmd,
            "wall_avoidance_unchanged": True,
        }
        self._debug_log(debug_info)
        return modified_x_cmd, modified_y_cmd, debug_info

    def _side_distance(self, tof_grid, side):
        if tof_grid is None:
            return None

        try:
            rows, cols = tof_grid.shape
        except ValueError:
            return None

        if rows < 2 or cols < 2:
            return None

        row_start = 1 if rows >= 7 else 0
        row_end = min(7, rows)
        if side == "left":
            zone = tof_grid[row_start:row_end, 0:min(3, cols)]
        else:
            zone = tof_grid[row_start:row_end, max(0, cols - 3):cols]

        valid_values = [
            float(value)
            for value in zone.flatten()
            if VFF_MIN_VALID_DIST_MM <= float(value)
        ]
        if not valid_values:
            return None

        valid_values.sort()
        index = int(math.floor(0.10 * (len(valid_values) - 1)))
        return valid_values[index]

    def _resistance_for_distance(self, distance_mm):
        if distance_mm is None:
            return 0.0

        t = _clamp(
            (START_ATTENUATION_MM - float(distance_mm)) /
            (START_ATTENUATION_MM - FULL_BLOCK_MM),
            0.0,
            1.0,
        )
        return t * t * (3.0 - (2.0 * t))

    def _smooth(self, previous, current):
        if current > previous:
            return current

        return (VFF_SMOOTHING_ALPHA * previous) + ((1.0 - VFF_SMOOTHING_ALPHA) * current)

    def _attenuation_scale(self, resistance):
        return 1.0 - (float(resistance) * (1.0 - VFF_LATERAL_USER_AUTHORITY))

    def _object_turn_resistance(self, distance_cm):
        if distance_cm is None or distance_cm >= OBJECT_STEER_START_CM:
            return 0.0

        return math.sqrt(
            _smooth_resistance(
                OBJECT_STEER_START_CM,
                OBJECT_STEER_FULL_CM,
                float(distance_cm),
            )
        )

    def _object_turn_direction(self, object_info, left_distance, right_distance):
        offset = object_info.get("center_offset")
        if offset is not None:
            if offset > OBJECT_STEER_CENTER_DEADBAND:
                return -1.0
            if offset < -OBJECT_STEER_CENTER_DEADBAND:
                return 1.0

        if left_distance is not None and right_distance is not None:
            if right_distance > left_distance:
                return 1.0
            if left_distance > right_distance:
                return -1.0

        return -1.0

    def _debug_log(self, debug_info):
        if not VFF_DEBUG_ENABLED:
            return

        now = time.time()
        if now - self.last_debug_time < VFF_DEBUG_INTERVAL:
            return

        self.last_debug_time = now
        print(
            "[VFF] "
            f"left_distance={debug_info['left_distance']} "
            f"right_distance={debug_info['right_distance']} "
            f"left_resistance={debug_info['left_resistance']:.2f} "
            f"right_resistance={debug_info['right_resistance']:.2f} "
            f"object_distance_cm={debug_info['object_distance_cm']} "
            f"object_turn_direction={debug_info['object_turn_direction']} "
            f"object_turn_resistance={debug_info['object_turn_resistance']:.2f} "
            f"original_x_cmd={debug_info['original_x_cmd']:.3f} "
            f"modified_x_cmd={debug_info['modified_x_cmd']:.3f} "
            f"original_y_cmd={debug_info['original_y_cmd']:.3f} "
            f"modified_y_cmd={debug_info['modified_y_cmd']:.3f} "
            f"wall_avoidance_unchanged={debug_info['wall_avoidance_unchanged']}"
        )


virtual_force_field = VirtualForceField()


def _tof_dist_to_cm(tof_dist):
    if tof_dist is None:
        return None

    tof_dist_cm = float(tof_dist)
    if tof_dist_cm > 100:
        tof_dist_cm /= 10.0
    return tof_dist_cm


def _clamp_speed(value, limit):
    return max(-limit, min(limit, value))


def _smooth_resistance(start_distance, full_distance, measured_distance):
    t = _clamp(
        (start_distance - measured_distance) / (start_distance - full_distance),
        0.0,
        1.0,
    )
    return t * t * (3.0 - (2.0 * t))


def _nearest_regular_object_info():
    detections, _img_width = get_latest_environment_data()
    nearest_info = None

    for detection in detections:
        if len(detection) < 5:
            continue

        dist_cm = float(detection[4])
        if dist_cm >= 999:
            continue

        if nearest_info is not None and dist_cm >= nearest_info["distance_cm"]:
            continue

        center_offset = None
        if _img_width:
            center_x = (float(detection[0]) + float(detection[2])) / 2.0
            center_offset = ((center_x / float(_img_width)) - 0.5) * 2.0

        nearest_info = {
            "distance_cm": dist_cm,
            "center_offset": center_offset,
            "label": detection[5] if len(detection) >= 6 else None,
        }

    return nearest_info


def _nearest_regular_object_distance_cm():
    nearest_info = _nearest_regular_object_info()
    if nearest_info is None:
        return None

    return nearest_info["distance_cm"]


def _apply_regular_object_speed_limit(left, right, y_cmd):
    global _last_object_speed_debug_time

    if y_cmd <= 0:
        return left, right

    object_dist_cm = _nearest_regular_object_distance_cm()
    if object_dist_cm is None or object_dist_cm >= OBJECT_SPEED_LIMIT_START_CM:
        return left, right

    peak_speed = max(abs(left), abs(right))
    if peak_speed <= OBJECT_SPEED_LIMIT:
        return left, right

    resistance = math.sqrt(
        _smooth_resistance(
            OBJECT_SPEED_LIMIT_START_CM,
            OBJECT_SPEED_LIMIT_FULL_CM,
            object_dist_cm,
        )
    )
    dynamic_limit = peak_speed - (resistance * (peak_speed - OBJECT_SPEED_LIMIT))
    limited_left = _clamp_speed(left, dynamic_limit)
    limited_right = _clamp_speed(right, dynamic_limit)

    if OBJECT_SPEED_LIMIT_DEBUG_ENABLED:
        now = time.time()
        if now - _last_object_speed_debug_time >= OBJECT_SPEED_LIMIT_DEBUG_INTERVAL:
            _last_object_speed_debug_time = now
            print(
                "[OBJECT LIMIT] "
                f"dist_cm={object_dist_cm:.1f} "
                f"resistance={resistance:.2f} "
                f"limit={dynamic_limit:.1f} "
                f"left={left}->{limited_left:.1f} "
                f"right={right}->{limited_right:.1f}"
            )

    return limited_left, limited_right


def _apply_wall_speed_limit(left, right):
    wall_dist_cm = _tof_dist_to_cm(get_current_obstacle_dist())
    if (
        get_obstacle_trigger_source() == "Main"
        and wall_dist_cm is not None
        and WALL_MANEUVER_DISTANCE_CM <= wall_dist_cm < WALL_SPEED_LIMIT_DISTANCE_CM
    ):
        return (
            _clamp_speed(left, WALL_SPEED_LIMIT),
            _clamp_speed(right, WALL_SPEED_LIMIT),
        )

    return left, right

def process_stick(x_val, y_val, uart_tx_queue):
    global _last_send_time, stick_active

    if get_autonomous_maneuver_active():
        cmd_queue.clear()
        stick_active = False
        return

    in_deadzone = abs(x_val) < DEADZONE and abs(y_val) < DEADZONE
    # If joystick just released → stop robot immediately
    if in_deadzone and stick_active:
        cmd_queue.clear()
        send_speed(0, 0, uart_tx_queue)
        stick_active = False
        return
    # controller released
    if in_deadzone and not stick_active:
        return
    # joystick active
    stick_active = True
    angle, force = calc_angle_force(x_val, y_val)
    # print(f"angle {angle} , force: {force}")
    if angle is not None:
        cmd_queue.append((angle, force))
    # rate limit
    if not cmd_queue:
        return
    now = time.time()
    if now - _last_send_time < MIN_INTERVAL:
        return
    _last_send_time = now
    angle, force = cmd_queue.pop()
    cmd_queue.clear()
    joy_y = math.sin(math.radians(angle)) * force
    joy_x = math.cos(math.radians(angle)) * force
    object_info = _nearest_regular_object_info()
    joy_x, joy_y, _debug_info = virtual_force_field.update(
        get_tof_data(),
        joy_x,
        joy_y,
        object_info,
    )
    left, right = calc_velocity_from_axes(joy_x, joy_y)
    left, right = _apply_regular_object_speed_limit(left, right, joy_y)
    left, right = _apply_wall_speed_limit(left, right)
    send_speed(left, right, uart_tx_queue)
