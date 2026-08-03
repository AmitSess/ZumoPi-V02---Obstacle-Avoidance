import time
import numpy as np


obstacle_detected = None
obstacle_detected_camera = False
current_stop_dist = 0
current_avg_speed = 0.0
FLOOR_LIMIT = 160
MIN_VALID_DIST = 20
tof_data = None
obstacle_detected_final = False
current_obstacle_dist = 9999
obstacle_trigger_source = ""

def get_obstacle_detected():
    return obstacle_detected

def get_obstacle_detected_camera():
    return obstacle_detected_camera

def set_obstacle_detected_camera(value):
    global obstacle_detected_camera
    obstacle_detected_camera = bool(value)

def get_current_stop_dist():
    return current_stop_dist

def get_current_avg_speed():
    return current_avg_speed
    
def get_floor_limit():
    return FLOOR_LIMIT

def get_min_valid_dist():
    return MIN_VALID_DIST

def get_tof_data():
    return tof_data

def get_obstacle_detected_final():
    return obstacle_detected_final

def get_current_obstacle_dist():
    return current_obstacle_dist

def get_obstacle_trigger_source():
    return obstacle_trigger_source

def obstacle_detected_ToF(sensor_state): 
    # , experiment_log):
    # --- Constants ---
    MIN_STATIC_DIST = 315 # mm
    MAX_STOP_DIST = 600   # mm
    LOOKAHEAD_TIME = 0.7
    
    global FLOOR_LIMIT
    FLOOR_LIMIT = 150    # mm
    global MIN_VALID_DIST
    MIN_VALID_DIST = 10   # mm
    
    # =======================
    # ADDED: experiment logging
    # =======================
    # log_time = []
    # log_sensor_dist = []
    # log_odom_dist = []
    # buzzer_times = []   # times [s] of every buzzer activation

    initial_distance = 720.5  # mm – known initial distance to obstacle
    odom_start = None          # (x0, y0)
    theta_start = None 
    # =======================


    while True:
        with sensor_state.lock:
            # copy tof data
            global tof_data
            if sensor_state.tof is None:
                tof_data = None
            else:
                tof_data = np.copy(sensor_state.tof)
            
            # copy odometry data
            if sensor_state.odom is None:
                odom_data = None
            else:
                odom_data = sensor_state.odom.copy()

        if tof_data is None:
            time.sleep(0.02)
            continue

        # Dynamic Stop Distance Calculation
        global current_stop_dist
        current_stop_dist = MIN_STATIC_DIST
       
        global current_avg_speed
        avg_speed = 0.0  # ADDED: safe default
        if odom_data is not None:
            try:
                v_l = odom_data.get('vL', 0)
                v_r = odom_data.get('vR', 0)
                avg_speed = abs((v_l + v_r) / 2.0)
                if v_l<0 and v_r<0:
                    current_stop_dist = MIN_STATIC_DIST
                else:
                    calc_dist = MIN_STATIC_DIST + (avg_speed * LOOKAHEAD_TIME)
                    current_stop_dist = min(calc_dist, MAX_STOP_DIST)
            except Exception:
                pass 
        current_avg_speed = avg_speed

        # tof data split
        roi_main = tof_data[0:6, :]   
        roi_floor = tof_data[6:8, :]  
        
        # --- Processing ---
        main_clean = np.where(roi_main < 10, 9999, roi_main)
        dist_main = np.percentile(main_clean, 10) 

        floor_clean = np.where(roi_floor < 10, 9999, roi_floor)
        dist_floor = np.percentile(floor_clean, 10) 
        
        global obstacle_detected
        obstacle_detected = False
        final_dist = 9999
        trigger_source = ""

        # Logic A: Dynamic distance
        if MIN_VALID_DIST <= dist_main < current_stop_dist:
            obstacle_detected = True
            final_dist = dist_main
            trigger_source = "Main"
            
        # Logic B: Floor bumps
        elif MIN_VALID_DIST <= dist_floor < FLOOR_LIMIT:
            obstacle_detected = True
            final_dist = dist_floor
            trigger_source = "Floor"
        
        # =======================
        # ADDED: odometry distance using x,y
        # =======================
        odom_dist = None
        if odom_data is not None:
            x = odom_data.get("x", None)
            y = odom_data.get("y", None)
            theta = odom_data.get("theta", None)

            if x is not None and y is not None and theta is not None:
                theta = np.deg2rad(theta)  # אם theta במעלות

                if odom_start is None:
                    odom_start = (x, y)
                    theta_start = theta

                dx = x - odom_start[0]
                dy = y - odom_start[1]

                s = dx * np.cos(theta_start) + dy * np.sin(theta_start)
                odom_dist = max(initial_distance - s, 0)
        # =======================

        # =======================
        # ADDED: logging
        # =======================
        # t = time.time() - start_time
        # experiment_log["time"].append(t)
        # experiment_log["sensor_dist"].append(dist_main)
        # experiment_log["odom_dist"].append(odom_dist)
        # experiment_log["dynamic_stop_dist"].append(current_stop_dist)
        # =======================
        global obstacle_detected_final
        obstacle_detected_final = (obstacle_detected_camera or obstacle_detected) and avg_speed > 0

        global current_obstacle_dist
        global obstacle_trigger_source
        current_obstacle_dist = final_dist
        obstacle_trigger_source = trigger_source
        
        time.sleep(0.02)

def obstacle_avoidance(sensor_state, uart_tx_queue=None):
    obstacle_detected_ToF(sensor_state)
