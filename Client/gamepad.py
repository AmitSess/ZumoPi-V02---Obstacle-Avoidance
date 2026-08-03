# gamepad.py
from evdev import InputDevice, ecodes, list_devices, ff
import time
from tcp_client import send_binary

DEADZONE = 2000

def find_gamepad(name_hint="Generic X-Box pad"):
    for path in list_devices():
        dev = InputDevice(path)
        if name_hint.lower() in dev.name.lower():
            return dev
    raise Exception("Gamepad not found")

async def read_events(dev):
    print(f"[Gamepad] Reading from {dev.name} at {dev.path}")
    async for event in dev.async_read_loop():

        if event.type == ecodes.EV_ABS:
            code = event.code
            val = event.value

            if code in (
                ecodes.ABS_X,
                ecodes.ABS_Y,
                ecodes.ABS_RX,
                ecodes.ABS_RY
            ):
                if abs(val) < DEADZONE:
                    val = 0

            send_binary(code, val)

        elif event.type == ecodes.EV_KEY:
            code = event.code
            val = event.value
            send_binary(code, val)

            if code == 304 and val == 1:
                vibrate(dev, 500)

def vibrate(dev, duration_ms=500):
    rumble = ff.Rumble(
        strong_magnitude=0x0000,
        weak_magnitude=0xc000
    )
    effect = ff.Effect(
        ecodes.FF_RUMBLE,
        -1,
        0,
        ff.Trigger(0, 0),
        ff.Replay(duration_ms, 0),
        ff.EffectType(ff_rumble_effect=rumble)
    )
    effect_id = dev.upload_effect(effect)
    dev.write(ecodes.EV_FF, effect_id, 1)
    time.sleep(duration_ms / 1000)
    dev.erase_effect(effect_id)
