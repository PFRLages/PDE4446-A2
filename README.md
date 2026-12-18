# PDE4446 – Sensing and Motion Control: Pan-Tilt Object Tracking System

A real-time, camera-based object tracking system developed using a **Raspberry Pi 4**, **Raspberry Pi HQ Camera (IMX477)**, **YOLOv8n (NCNN)**, and **two MG996R servo motors** controlled through hardware PWM.

The system detects bottles within the camera frame, allows the user to select a target bottle by clicking its bounding box, and automatically adjusts the pan and tilt angles to keep the selected target centred in the camera view.

The project demonstrates the integration of computer vision, object detection, target selection, proportional motion control, and hardware interfacing on an embedded computing platform.

---

## 1. System Design & Architecture

### Hardware Components

- **Controller:** Raspberry Pi 4 Model B
- **Camera:** Raspberry Pi HQ Camera v1.0 (IMX477, 12.3 MP sensor) with 6mm 3MP HD IR CS-mount CCTV lens
- **Actuators:** 2 × MG996R high-torque metal-gear servo motors (Pan & Tilt)
- **Power Supply:** During development, the servos were powered directly from the Raspberry Pi 4 5V GPIO header rails (Pins 2 & 4)

**Power Supply Consideration:** MG996R servos can draw substantial current, particularly during movement or under mechanical load. Powering both servos directly from the Raspberry Pi GPIO 5V rails can introduce voltage drops, instability, or damage if the supply and wiring cannot safely support the combined current. A suitable external regulated 5V–6V servo power supply with a common ground connection is recommended for future implementations.

### Wiring & Pinout

| Component | Signal / Wire | Raspberry Pi 4 Physical Pin | BCM / Function | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Pan Servo** | PWM Signal | Pin 12 | `GPIO 18` (PWM0) | Hardware PWM Channel 0 |
| **Pan Servo** | VCC (+5V) | Pin 2 | `5V` Power Rail | Powered from Pi 5V header during development |
| **Pan Servo** | Ground (GND) | Pin 6 | `GND` | Ground reference |
| **Tilt Servo** | PWM Signal | Pin 35 | `GPIO 19` (PWM1) | Hardware PWM Channel 1 |
| **Tilt Servo** | VCC (+5V) | Pin 4 | `5V` Power Rail | Powered from Pi 5V header during development |
| **Tilt Servo** | Ground (GND) | Pin 9 | `GND` | Ground reference |
| **HQ Camera** | CSI Ribbon | Camera CSI Port | CSI-2 Interface | Configured with a `2028x1520` sensor output |

### Control System Design

The system consists of three main components: object detection, target selection and matching, and pan-tilt motion control.

#### 1. Vision Pipeline

The Raspberry Pi HQ Camera captures images using the IMX477 sensor, configured with a `2028x1520` sensor output.

The camera provides a `640x480` RGB888 frame for display and processing.

A resized `320x240` copy is passed to the exported **YOLOv8n NCNN** model using `imgsz=320` to reduce computational requirements.

During development, this configuration achieved an approximate processing rate of **6 FPS**, compared with approximately **2 FPS** before the NCNN optimisation.

The system filters YOLO detections to identify objects classified as bottles with a confidence score of at least `0.50`.

#### 2. Interactive Target Selection

Detected bottles are displayed using blue bounding boxes.

The user can:

- **Left-click** inside a detected bottle's bounding box to select it.
- **Right-click** anywhere in the display window to clear the selection.

When a bottle is selected, its bounding box changes to green.

The system stores the selected bottle's centre coordinates and attempts to maintain the selection between consecutive frames using nearest-centroid matching.

For each new frame, the detected bottle closest to the previously stored target position is identified.

The target remains active if the distance between the previous position and the new detection is less than `150 pixels`.

This method provides basic frame-to-frame target association but does not assign persistent object identities.

#### 3. Proportional Pan-Tilt Control

The system calculates the horizontal and vertical displacement between the selected bottle's centre and the camera frame centre.

For a `640x480` frame, the reference centre is:

- Horizontal centre: `320 px`
- Vertical centre: `240 px`

The tracking errors are calculated as:

```python
error_x = object_center_x - frame_center_x
error_y = object_center_y - frame_center_y
```

A proportional controller converts these pixel errors into angular adjustments:

```python
step = error * KP
```

The resulting adjustment is limited to prevent excessive movement:

```python
step = max(-MAX_STEP, min(MAX_STEP, error * KP))
```

The controller uses:

- **Proportional Gain (`KP`):** `0.025`
- **Deadband (`DEADBAND`):** `25 pixels`
- **Maximum Angular Step (`MAX_STEP`):** `6.0°`

When the displacement exceeds the deadband, the corresponding servo angle is adjusted.

When the displacement falls within the deadband, the PWM duty cycle for that servo is set to `0%` using:

```python
change_duty_cycle(0)
```

This disables PWM output to reduce idle buzzing and unnecessary servo activity.

However, disabling PWM also removes the active position-holding signal, meaning the servo may move under external mechanical load.

#### 4. Servo Control

The pan and tilt servos are controlled using the `rpi-hardware-pwm` Python library.

Hardware PWM is configured on:

- `GPIO 18`: Pan servo
- `GPIO 19`: Tilt servo

Both channels operate at `50 Hz`, corresponding to a `20 ms` PWM period.

The implemented duty-cycle mapping uses pulse widths ranging from approximately `0.5 ms` to `2.5 ms`.

Servo angles are converted to PWM duty cycles using:

```python
def angle_to_duty(angle):
    return 2.5 + (angle / 180.0) * 10.0
```

The commanded servo positions are constrained to:

- **Pan:** `0° to 180°`
- **Tilt:** `20° to 85°`

The tilt limit was introduced to avoid the physical stop of the mechanical mounting bracket.

---

## 2. Key Parameters, Thresholds & Assumptions

| Parameter | Value | Purpose |
| :--- | :--- | :--- |
| `CONF_THRESH` | `0.50` | Minimum YOLO confidence score required to accept a bottle detection |
| `DEADBAND` | `25 px` | Centre tolerance used to reduce unnecessary servo movement |
| `KP` | `0.025` | Proportional gain converting pixel displacement into angular adjustment |
| `MAX_STEP` | `6.0°` | Maximum angular adjustment per processing iteration |
| `Pan Limits` | `0.0° – 180.0°` | Commanded horizontal travel limits |
| `Tilt Limits` | `20.0° – 85.0°` | Commanded vertical travel limits |
| `Initial Pan Angle` | `45.0°` | Initial commanded pan position |
| `Initial Tilt Angle` | `45.0°` | Initial commanded tilt position |
| `PWM Frequency` | `50 Hz` | Servo PWM frequency |
| `PWM Duty Cycle` | `2.5% – 12.5%` | Implemented pulse-width mapping |
| `Lock Radius` | `150 px` | Maximum permitted centroid displacement for target association |
| `Display Resolution` | `640x480` | Camera display and control coordinate system |
| `Inference Resolution` | `320x240` | Resized image supplied to YOLOv8n NCNN |

### Assumptions

- The MG996R servos are controlled without external positional feedback. Reported pan and tilt angles represent commanded setpoints rather than independently measured physical positions.
- The system assumes adequate lighting and visibility for YOLOv8n to detect bottles above the configured confidence threshold of `0.50`.
- The nearest-centroid matching algorithm assumes that the selected bottle does not move more than `150 pixels` between successful detections.
- The system assumes that the selected bottle remains sufficiently distinguishable from other detected bottles.
- The proportional controller assumes that changes in servo angle produce the expected direction of movement in the camera frame.
- The configured PWM pulse-width range and angular limits are assumed to be suitable for the servo installation. Actual safe mechanical limits depend on the servo and mounting arrangement.

---

## 3. Setup & Installation Instructions

### Prerequisites

The system was developed for a Raspberry Pi 4 running Raspberry Pi OS with Python 3.

The following hardware and software components are required:

**Hardware:**
- Raspberry Pi 4 Model B
- Raspberry Pi HQ Camera (IMX477)
- 2 × MG996R servo motors
- Pan-tilt mounting mechanism
- Appropriate power supply and wiring

**Software:**
- Python 3
- Picamera2
- Ultralytics YOLO
- OpenCV
- rpi-hardware-pwm
- NCNN runtime support

The Raspberry Pi camera interface must be correctly configured, and the camera must be accessible through Picamera2.

The `python3-picamera2` package should be installed through the Raspberry Pi operating system package manager if it is not already available.

### Step 1: Enable Hardware PWM on Raspberry Pi 4

Hardware PWM is used on `GPIO 18` and `GPIO 19` to avoid the timing instability encountered with software PWM during development.

1. Edit the boot firmware configuration:

```bash
sudo nano /boot/firmware/config.txt
```

2. Add the following overlay:

```text
dtoverlay=pwm-2chan,pin=18,func=2,pin2=19,func2=2
```

3. Save the configuration and reboot:

```bash
sudo reboot
```

The PWM overlay configuration must be compatible with the installed Raspberry Pi OS version.

### Step 2: Install Dependencies & Export NCNN Model

Install Picamera2 through the operating system package manager if necessary:

```bash
sudo apt update
sudo apt install python3-picamera2
```

Create a Python virtual environment with access to system-installed packages:

```bash
python3 -m venv --system-site-packages venv
```

Activate the environment:

```bash
source venv/bin/activate
```

Install the required Python packages:

```bash
pip install ultralytics opencv-python rpi-hardware-pwm ncnn
```

Export the YOLOv8n model to NCNN format using an input image size of `320`:

```bash
yolo export model=yolov8n.pt format=ncnn imgsz=320
```

The exported model directory should be named:

```text
yolov8n_ncnn_model
```

The Python program expects this directory to be accessible from the working directory.

### Step 3: Run the Tracking System

Run the Python application:

```bash
python3 assessment2.py
```

The application opens an OpenCV window displaying the camera feed and detected bottles.

**Controls:**

- **Left-click:** Select a detected bottle for tracking.
- **Right-click:** Clear the current target selection.
- **q:** Exit the application.

When a bottle is selected, the controller attempts to keep it centred by adjusting the pan and tilt servos.

The application displays:

- Detected bottle bounding boxes
- Detection confidence scores
- Selected target indication
- Camera frame centre
- Deadband circle
- Tracking displacement line
- Approximate processing FPS
- Target lock status

When the application exits, it stops the camera, disables PWM output, and closes the OpenCV display window.

The program also prints a summary of recorded detection confidence and calculated servo angular velocity values.

These values are generated from the application's internal calculations. The angular velocities are derived from commanded angle changes rather than independent measurements of physical servo motion.

---

## 4. Iterative Improvements Made During Development

Several modifications were introduced during development to address performance and motion-control issues.

### 4.1 Software PWM to Hardware PWM

The initial implementation used software-based PWM through `gpiozero`.

Under the computational load of YOLO inference, the system encountered `PWMSoftwareFallback` and unstable servo behaviour.

This resulted in noticeable servo jitter and unwanted movement.

The implementation was changed to use `rpi-hardware-pwm` on `GPIO 18` and `GPIO 19`.

Hardware PWM reduced the influence of Linux CPU scheduling on the servo control signals and improved the observed stability of the pan-tilt mechanism.

### 4.2 Proportional Gain, Deadband & Step Clamping

The control algorithm was modified to use proportional angular adjustments based on the target's displacement from the camera frame centre.

The proportional gain (`KP = 0.025`) determines the angular adjustment requested for each pixel of displacement.

A maximum angular step of `6.0°` was introduced to limit abrupt movements.

A `25-pixel` deadband was also implemented to reduce unnecessary corrections when the target was already close to the frame centre.

These changes were intended to reduce overshoot, oscillation, and repeated small servo movements.

### 4.3 NCNN Acceleration & Camera Field of View

The original YOLOv8n implementation experienced limited inference performance on the Raspberry Pi 4.

The model was exported to NCNN format using an input size of `320`.

The camera configuration was also adjusted to use the IMX477 sensor output at `2028x1520`, with a `640x480` display frame and a resized `320x240` inference frame.

During development, these changes increased the approximate processing rate from `2 FPS` to `6 FPS`.

The configuration was intended to balance detection performance, computational requirements, and the camera's available field of view.

---

## 5. Limitations & Future Improvements

### 5.1 Object Tracking Limitations

The implemented system uses YOLOv8n for object detection and a custom nearest-centroid matching algorithm to associate the selected bottle between consecutive frames.

Although this approach allows the user to select and follow a detected bottle, it does not assign persistent object identities.

The system can lose the selected target when:

- The bottle moves more than `150 pixels` between successful detections.
- YOLO temporarily fails to detect the bottle.
- Detection confidence falls below the configured threshold of `0.50`.
- Multiple bottles move close together or cross paths.
- The camera moves rapidly enough to produce large changes in object position between frames.

Because the algorithm selects the closest detected bottle to the previously stored target position, it may also incorrectly associate the target with another bottle.

### 5.2 Ultralytics Multi-Object Tracking

A potential improvement would be to replace the custom nearest-centroid matching method with Ultralytics' integrated object tracking functionality.

Ultralytics supports tracking algorithms such as **ByteTrack** and **BoT-SORT**, which maintain object identities across video frames.

For example, tracking could be introduced using:

```python
results = model.track(
    small_frame,
    imgsz=320,
    persist=True,
    tracker="bytetrack.yaml",
    verbose=False
)
```

The `persist=True` parameter allows tracking information to be maintained between consecutive frames.

Persistent tracking IDs could help the application maintain the identity of the selected bottle and reduce unintended target switching.

However, this would require changes to the target-selection logic so that the application stores and follows the selected tracking ID rather than relying only on centroid proximity.

Tracking performance would still depend on detection quality, frame rate, camera movement, and object visibility.

**This functionality was identified as a potential improvement but was not implemented or evaluated in the submitted system.**

### 5.3 Frame Rate Limitations

The Raspberry Pi 4 performs YOLO inference primarily using CPU resources.

During development, the NCNN implementation achieved approximately `6 FPS`.

This processing rate limits the frequency at which the system can update object detections and issue new servo commands.

Rapid object movement may therefore result in larger displacement between frames and increase the likelihood of losing the selected target.

A compatible hardware AI accelerator could improve inference speed and tracking responsiveness.

However, the achievable performance would depend on the accelerator, model compatibility, and implementation.

### 5.4 Open-Loop Servo Control

The MG996R servos are controlled using PWM commands without independent position feedback to the Raspberry Pi.

Consequently, the software cannot directly verify whether the servos have reached their commanded angles.

The actual physical movement may differ from the commanded movement because of:

- Mechanical load
- Servo response time
- Supply voltage variation
- Mechanical friction
- Camera and lens inertia

Future improvements could include servos with accessible positional feedback or additional sensors to measure the actual pan and tilt angles.

### 5.5 Target Motion Prediction

The current nearest-centroid algorithm does not estimate the target's velocity or predict its future position.

A Kalman filter could be introduced to estimate object position and motion between frames.

This could improve target association during brief detection interruptions or rapid movement.

Combining motion prediction with persistent object tracking IDs could provide a more robust tracking system.

### 5.6 Further Evaluation

The system was developed and modified through practical implementation, but a complete quantitative evaluation was not obtained.

Consequently, no formal conclusions are presented regarding:

- Tracking accuracy
- Target-centering error
- Settling time
- Physical servo angular velocity
- Tracking robustness under different lighting conditions
- Performance during object occlusion

Future work should include controlled experiments to measure these characteristics and compare the implemented nearest-centroid approach with a persistent-ID tracking algorithm such as ByteTrack.

---
