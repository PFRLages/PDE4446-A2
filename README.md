# PDE4446 – Sensing and Motion Control: Pan-Tilt Object Tracking System

A real-time, camera-based object tracking system built on a **Raspberry Pi 4** using a **Raspberry Pi HQ Camera (IMX477)**, **YOLOv8n (NCNN)**, and **two MG996R servo motors** driven via hardware PWM. The system detects bottles in the camera frame, allows the user to select a target bottle by clicking its bounding box, and automatically adjusts pan and tilt angles to keep the target centered.

---

## 1. System Design & Architecture

### Hardware Components
* **Controller:** Raspberry Pi 4 Model B
* **Camera:** Raspberry Pi HQ Camera v1.0 (`IMX477`, 12.3 MP sensor) with 6mm 3MP HD IR CS-mount CCTV lens
* **Actuators:** 2 × MG996R high-torque metal-gear servo motors (Pan & Tilt)
* **Power Supply:** Powered directly from the Raspberry Pi 4 5V GPIO header rails (Pins 2 & 4)

### Wiring & Pinout

| Component | Signal / Wire | Raspberry Pi 4 Physical Pin | BCM / Function | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Pan Servo** | PWM Signal | Pin 12 | `GPIO 18` (PWM0) | Hardware PWM Channel 0 |
| **Pan Servo** | VCC (`+5V`) | Pin 2 | `5V` Power Rail | Powered from Pi 5V header |
| **Pan Servo** | Ground (`GND`) | Pin 6 | `GND` | Ground reference |
| **Tilt Servo** | PWM Signal | Pin 35 | `GPIO 19` (PWM1) | Hardware PWM Channel 1 |
| **Tilt Servo** | VCC (`+5V`) | Pin 4 | `5V` Power Rail | Powered from Pi 5V header |
| **Tilt Servo** | Ground (`GND`) | Pin 9 | `GND` | Ground reference |
| **HQ Camera** | CSI Ribbon | Camera CSI Port | CSI-2 Interface | Configured at `2028x1520` full sensor mode |

### Control System Design
1. **Vision Pipeline:** Captures the uncropped `2028x1520` wide-angle sensor output scaled in hardware to `640x480` (`RGB888`) for display, while passing a `320x240` resized frame to the exported **YOLOv8n NCNN** model (`imgsz=320`) for ~6 FPS real-time inference.
2. **Interactive Target Selection:** Detected bottles above the `0.50` confidence threshold are highlighted with **blue** bounding boxes. Left-clicking inside a bounding box locks onto that bottle (turning the box **green**); right-clicking clears the lock.
3. **Proportional Control with Deadband & Step Clamping:**
   * Pixel displacement (`error_x`, `error_y`) is computed between the target center and the frame center (`320, 240`).
   * When displacement exceeds `DEADBAND` (`25 px`), a proportional step (`step = error * KP`) clamped to `±MAX_STEP` (`6.0°`) updates the commanded servo angle.
   * Once centered inside the deadband, the PWM duty cycle is set to `0%` (`change_duty_cycle(0)`) to prevent idle motor buzzing and hunting.

---

## 2. Key Parameters, Thresholds & Assumptions

| Parameter | Value | Purpose |
| :--- | :--- | :--- |
| `CONF_THRESH` | `0.50` | Minimum YOLO confidence score to accept a bottle detection |
| `DEADBAND` | `25 px` | Center tolerance radius where servos stop moving to prevent oscillation |
| `KP` | `0.025` | Proportional gain converting pixel error into angular step (`deg/px`) |
| `MAX_STEP` | `6.0°` | Maximum angular change per frame to prevent overshoot |
| `Pan Limits` | `0.0° – 180.0°` | Safe horizontal travel bounds (`45.0°` initial starting angle) |
| `Tilt Limits` | `20.0° – 85.0°` | Safe vertical travel bounds (capped below `89.3°` physical bracket stop) |
| `PWM Frequency` | `50 Hz` | Standard servo period (`20 ms`), mapped across `0.5 ms – 2.5 ms` (`2.5% – 12.5%` duty cycle) |
| `Lock Radius` | `150 px` | Maximum frame-to-frame centroid jump allowed to maintain target lock |

**Assumptions:**
* Standard MG996R servos operate open-loop without positional feedback encoders; reported `Pan` and `Tilt` angles represent commanded setpoints.
* Lighting remains consistent enough for YOLOv8n to maintain ≥ 50% detection confidence across test locations.

---

## 3. Setup & Installation Instructions

### Step 1: Enable Hardware PWM on Raspberry Pi 4
Hardware PWM is required on `GPIO 18` and `GPIO 19` to eliminate Linux CPU scheduling jitter observed with software PWM (`gpiozero`).
1. Edit the boot firmware configuration:
   ```bash
   sudo nano /boot/firmware/config.txt
   ```
2. Add the following overlay at the end of the file:
   ```text
   dtoverlay=pwm-2chan,pin=18,func=2,pin2=19,func2=2
   ```
3. Save and reboot:
   ```bash
   sudo reboot
   ```

### Step 2: Install Dependencies & Export NCNN Model
```bash
# Activate virtual environment (with system site-packages for picamera2)
python3 -m venv --system-site-packages venv
source venv/bin/activate

# Install required Python packages
pip install ultralytics opencv-python rpi-hardware-pwm ncnn

# Export YOLOv8n to NCNN format at 320px input size
yolo export model=yolov8n.pt format=ncnn imgsz=320
```

### Step 3: Run the Tracking System
```bash
python3 assessment2.py
```
* **Left-click** a blue bottle bounding box to lock and track it (turns green).
* **Right-click** anywhere on the window to unlock the current target.
* Press **`q`** to stop the program and print the test run summary metrics in the terminal.

---

## 4. Testing & Evaluation Results

The system will be evaluated across **three predefined locations on the table** (Left, Center, and Right).

| Test Location | Initial Error `(X, Y)` | Residual Settled Error `(X, Y)` | Avg. Detection Confidence | Pan Velocity `(Min / Max deg/s)` | Tilt Velocity `(Min / Max deg/s)` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Position 1 (Left)** | - | - | - | - | - |
| **Position 2 (Center)** | - | - | - | - | - |
| **Position 3 (Right)** | - | - | - | - | - |

### Iterative Improvements Made During Development
1. **Software PWM to Hardware PWM:** Initial implementation with `gpiozero` triggered `PWMSoftwareFallback` under YOLO CPU load, causing severe servo jitter. Migrating to `rpi-hardware-pwm` on `GPIO 18/19` eliminated idle buzzing and erratic twitching.
2. **Proportional Gain & Step Clamping:** Introducing `KP` scaling and `MAX_STEP` prevented the pan-tilt rig from overshooting and oscillating at ~6 FPS.
3. **NCNN Acceleration & Sensor FOV:** Exporting YOLOv8n to NCNN (`imgsz=320`) and configuring the IMX477 sensor at `2028x1520` increased frame rate from ~2 FPS to ~6 FPS while preserving the full wide-angle field of view.

---

## 5. Limitations & Future Improvements
* **Frame Rate Ceiling (~6 FPS):** CPU-based inference on the Raspberry Pi 4 limits loop frequency, requiring step clamping (`MAX_STEP`) to prevent overshoot during rapid bottle movements. Adding a hardware AI accelerator (e.g., Coral USB TPU or Hailo AI Hat) would enable 30+ FPS tracking.
* **Open-Loop Servo Control:** MG996R servos lack internal position feedback encoders, meaning actual physical velocity can lag behind commanded angular velocity under heavy lens inertia.
* **Single-Frame Centroid Matching:** If two bottles cross paths rapidly or lighting drops confidence below `0.50` for multiple frames, target lock can be lost; integrating a Kalman filter or ByteTrack ID tracker would improve occlusion handling.
