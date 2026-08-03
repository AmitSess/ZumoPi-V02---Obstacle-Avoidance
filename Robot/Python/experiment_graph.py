import matplotlib
matplotlib.use("Agg")  # headless backend
import matplotlib.pyplot as plt


def plot_obstacle_experiment(
    log_time,
    log_sensor_dist,
    log_odom_dist,
    buzzer_times,
    dynamic_stop_dist 
):
    plt.figure(figsize=(11, 6))

    # ToF distance
    plt.plot(
        log_time,
        log_sensor_dist,
        label="ToF distance",
        linewidth=2
    )

    # Odometry distance (ignore None)
    odom_time = []
    odom_dist = []
    for t, d in zip(log_time, log_odom_dist):
        if d is not None:
            odom_time.append(t)
            odom_dist.append(d)

    plt.plot(
        odom_time,
        odom_dist,
        linestyle="--",
        linewidth=2,
        label="Odometry distance (x,y)"
    )

    plt.plot(
    log_time,
    dynamic_stop_dist,
    color="purple",
    linestyle="-.",
    linewidth=2,
    label="Dynamic stop distance"
)

    plt.axhline(
        300,
        color="red",
        linestyle="--",
        linewidth=2,
        label="Stop threshold (300 mm)"
    )

    # Buzzer events with numbering
    for i, t_buzz in enumerate(buzzer_times):
        plt.axvline(t_buzz, linestyle=":",linewidth=3.0, alpha=0.8)
        plt.text(
            t_buzz,
            plt.ylim()[1] * 0.95,
            f"{i+1}",
            rotation=90,
            va="top",
            ha="right",
            fontsize=9
        )

    if buzzer_times:
        plt.plot([], [], linestyle=":", label="Buzzer events")

    plt.xlabel("Time [s]")
    plt.ylabel("Distance to obstacle [mm]")
    plt.title("Obstacle approach: ToF vs Odometry")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("obstacle_experiment.png", dpi=150)
    plt.close()
    print("[PLOT] Saved obstacle_experiment.png")
