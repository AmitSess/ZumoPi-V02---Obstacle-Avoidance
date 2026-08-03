# ZumoPi V02 - Autonomous Obstacle Avoidance

## About The Project
Developed as a fourth-year engineering final project, this repository contains the software and hardware integration files for an autonomous obstacle avoidance system. The project implements a real-time computer vision pipeline and a Virtual Force Field (VFF) algorithm on a differential drive mobile robot (ZumoPi V02). By utilizing a Raspberry Pi 5 communicating with a Zumo 2040 microcontroller, the system actively attenuates manual user inputs to prevent collisions with physical obstacles in dynamic environments.

## Quick Start (Plug & Play Operation)
The system is designed for immediate deployment with no backend configuration required. To operate the robot:

1. **Power On:** Turn on the robot by pressing the main ON button on the vehicle chassis.
2. **Setup the Display:** Connect the control screen to a power source.
3. **Network Connection:** Ensure both the robot and the screen are connected to the same Wi-Fi network (the system is configured to automatically connect to the `controlLab_223` network).
4. **Launch Application:** Tap the client application icon on the screen to launch the user interface.
5. **Establish Link:** Wait a few moments for the TCP/IP communication to establish. You will know the system is ready when the live video feed from the robot appears on the screen.
6. **Take Control:** Press the **'A'** button on the connected controller to initialize manual operation.
7. **Drive:** Use the **Left Joystick** to drive the robot. The autonomous avoidance algorithms run seamlessly in the background to ensure safe operation.
