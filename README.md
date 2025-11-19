aBAJA SAEINDIA 2025 - Autonomous Buggy Project

Welcome to the repository for our aBAJA SAEINDIA 2025 autonomous vehicle project. This repository houses the software stack developed by our team to navigate the dynamic challenges of the aBAJA competition.

⚠️ IMPORTANT DISCLAIMER ⚠️

This code is intended for SHOWCASE and EDUCATIONAL purposes only.

Do not use this code as-is for your own vehicle or competition entry. It is highly specific to our hardware configuration, sensor suite, and vehicle dynamics.

Safety Critical: Autonomous systems involve safety-critical operations. Direct implementation without understanding the underlying logic and hardware dependencies can be dangerous.

Rulebook Reference: The PDF included in this repository is provided solely to help you understand the constraints and rules (aBAJA SAEINDIA) under which this code was developed. It is not a guide for current regulation compliance, as rules change year to year.

🚗 Project Overview

This project targets the autonomous conversion of an electric All-Terrain Vehicle (ATV) for the aBAJA SAEINDIA competition. Our software stack handles perception, path planning, and control to navigate various static and dynamic events without human intervention.

Key Features

We successfully implemented and integrated the following Autonomous Driving Assistant System (ADAS) features:

ACC (Adaptive Cruise Control): Maintains a safe following distance from vehicles ahead, adjusting speed dynamically based on perception data.

AEB (Autonomous Emergency Braking): Detects obstacles or stationary vehicles in the path and engages emergency braking to prevent collisions (complies with dynamic event requirements).

LKA (Lane Keep Assist): Identifies lane boundaries (white lines) using computer vision and provides steering inputs to keep the buggy centered within the track.

TSLD (Traffic Sign & Light Detection): Uses object detection models to identify and classify traffic lights (Red/Green/Amber) and speed limit signs, adjusting vehicle behavior accordingly.

Endurance Mode: A comprehensive integration of all systems to navigate a complex track autonomously for extended periods, managing speed, steering, and obstacle avoidance simultaneously.

📂 Repository Structure

/src - Source code for the autonomous stack (ROS nodes, control logic, drivers).

/docs - Documentation and the Reference Rulebook PDF.

/config - Configuration files for sensors and calibration data.

🛠️ Tech Stack

Language: Python / C++

Middleware: ROS / ROS 2 (Robot Operating System)

Perception: OpenCV, YOLO (for TSLD), LiDAR/RADAR processing

Hardware: [Mention your hardware here, e.g., Jetson Orin/Xavier, ZED Camera, etc.]

📜 License & Usage

This project is open-sourced for viewing and learning. If you wish to reference algorithms or logic for your own academic projects, please ensure you understand the code fully and adapt it to your specific safety requirements.

Do not deploy this code on a physical vehicle without rigorous testing and safety overrides.