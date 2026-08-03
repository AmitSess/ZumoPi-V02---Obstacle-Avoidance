from threading import Lock


_control_lock = Lock()
_autonomous_maneuver_active = False
_speed_limit = None


def set_autonomous_maneuver_active(active):
    global _autonomous_maneuver_active

    with _control_lock:
        _autonomous_maneuver_active = bool(active)


def get_autonomous_maneuver_active():
    with _control_lock:
        return _autonomous_maneuver_active


def set_speed_limit(speed_limit):
    global _speed_limit

    with _control_lock:
        _speed_limit = None if speed_limit is None else abs(int(speed_limit))


def get_speed_limit():
    with _control_lock:
        return _speed_limit
