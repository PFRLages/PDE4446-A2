from picamera2 import Picamera2
from ultralytics import YOLO
from rpi_hardware_pwm import HardwarePWM
import cv2
import time

# Setup hardware PWM (GPIO 18 = channel 0, GPIO 19 = channel 1)
pan = HardwarePWM(pwm_channel=0, hz=50, chip=0)
tilt = HardwarePWM(pwm_channel=1, hz=50, chip=0)

# Convert angle (0-180 deg) to duty cycle (2.5% - 12.5% for 0.5ms - 2.5ms at 50Hz)
def angle_to_duty(angle):
    return 2.5 + (angle / 180.0) * 10.0

# Move both servos to starting position
pan_angle = 45.0
tilt_angle = 45.0
pan.start(angle_to_duty(pan_angle))
tilt.start(angle_to_duty(tilt_angle))
time.sleep(0.5)

# Cut PWM signal so motors stop buzzing when still
pan.change_duty_cycle(0)
tilt.change_duty_cycle(0)

# Control tuning values for 640x480 display frame
DEADBAND = 25    # Ignore small errors near the center
KP = 0.025       # Controls how fast the servos react to error
MAX_STEP = 6.0   # Max degrees to move per frame
CONF_THRESH = 0.5

# Load the exported NCNN YOLO model (exported at imgsz=320)
model = YOLO("yolov8n_ncnn_model")

# Capture full wide-angle HQ sensor scaled in hardware to 640x480 RGB888
picam2 = Picamera2()
picam2.configure(
    picam2.create_preview_configuration(
        main={"size": (640, 480), "format": "RGB888"},
        sensor={"output_size": (2028, 1520)}
    )
)
picam2.start()

# Ensure 100% of the 4056x3040 sensor is used without any digital crop
picam2.set_controls({"ScalerCrop": (0, 0, 4056, 3040)})

# Mouse selection state
current_bottles = []         # List of detected bottles in current frame
selected_target_pos = None   # (cx, cy) of the bottle picked by mouse click

# Lists to record test metrics for README documentation
conf_history = []
pan_velocities = []
tilt_velocities = []

# Helper to draw crisp, high-contrast text with a dark background box
def draw_label(img, text, x, y, text_color=(255, 255, 255), bg_color=(0, 0, 0)):
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.55
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    y = max(th + 6, y)
    cv2.rectangle(img, (x, y - th - 6), (x + tw + 6, y + 2), bg_color, -1)
    cv2.putText(img, text, (x + 3, y - 3), font, scale, text_color, thickness, cv2.LINE_AA)

# Mouse callback: left-click inside a bottle box to lock target, right-click to clear
def on_mouse_click(event, x, y, flags, param):
    global selected_target_pos
    if event == cv2.EVENT_LBUTTONDOWN:
        for b in current_bottles:
            x1, y1, x2, y2 = b["box"]
            if x1 <= x <= x2 and y1 <= y <= y2:
                selected_target_pos = b["center"]
                print(f"\n--> Target bottle locked at {selected_target_pos}\n")
                break
    elif event == cv2.EVENT_RBUTTONDOWN:
        selected_target_pos = None
        print("\n--> Target unlocked (right-click)\n")

WINDOW_NAME = "YOLO Object Tracking"
cv2.namedWindow(WINDOW_NAME)
cv2.setMouseCallback(WINDOW_NAME, on_mouse_click)

prev_time = time.time()
print("Ready: Left-click a blue bottle box to track it (turns green). Right-click to unlock. Press 'q' to quit.\n")

try:
    while True:
        # Grab crisp 640x480 wide-angle frame
        frame = picam2.capture_array()

        # Calculate time elapsed since last frame (dt)
        curr_time = time.time()
        dt = curr_time - prev_time
        prev_time = curr_time
        fps = 1.0 / dt if dt > 0 else 0.0

        # Shrink a copy to 320x240 so YOLO NCNN stays fast (~6 FPS)
        small_frame = cv2.resize(frame, (320, 240))
        results = model(small_frame, imgsz=320, verbose=False)

        # Find the center of the 640x480 display frame
        frame_h, frame_w = frame.shape[:2]
        frame_cx = frame_w // 2
        frame_cy = frame_h // 2

        # Draw crisp center dot and deadband circle on screen
        cv2.circle(frame, (frame_cx, frame_cy), 5, (0, 0, 255), -1)
        cv2.circle(frame, (frame_cx, frame_cy), DEADBAND, (0, 0, 255), 1)

        # Collect only detected bottles
        detected = []
        for result in results:
            for box in result.boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                name = model.names[cls]

                if name == "bottle" and conf >= CONF_THRESH:
                    x1, y1, x2, y2 = [int(v * 2) for v in box.xyxy[0]]
                    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                    detected.append({
                        "box": (x1, y1, x2, y2),
                        "center": (cx, cy),
                        "conf": conf
                    })

        current_bottles = detected

        # Match the clicked target bottle to the closest detected bottle in this frame
        active_target = None
        if selected_target_pos is not None and current_bottles:
            tx, ty = selected_target_pos
            closest_bottle = min(
                current_bottles,
                key=lambda b: (b["center"][0] - tx) ** 2 + (b["center"][1] - ty) ** 2
            )
            dist = ((closest_bottle["center"][0] - tx) ** 2 + (closest_bottle["center"][1] - ty) ** 2) ** 0.5
            # Keep lock if bottle moved smoothly within 150px between frames
            if dist < 150:
                active_target = closest_bottle
                selected_target_pos = closest_bottle["center"]

        # Draw all detected bottles (BLUE = unselected, GREEN = active target)
        for i, b in enumerate(current_bottles):
            x1, y1, x2, y2 = b["box"]
            cx, cy = b["center"]
            conf = b["conf"]

            if b is active_target:
                color = (0, 255, 0)  # Green for selected target
                label = f"TARGET {conf:.2f}"
            else:
                color = (255, 0, 0)  # Blue for unselected bottles
                label = f"Bottle #{i+1} {conf:.2f}"

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.circle(frame, (cx, cy), 4, color, -1)
            draw_label(frame, label, x1, y1 - 4, text_color=(255, 255, 255), bg_color=color)

        # Move pan and tilt servos only when a target bottle is locked
        if active_target is not None:
            conf_history.append(active_target["conf"])
            obj_cx, obj_cy = active_target["center"]

            error_x = obj_cx - frame_cx
            error_y = obj_cy - frame_cy

            prev_pan = pan_angle
            prev_tilt = tilt_angle

            # Adjust pan angle if outside deadband
            if abs(error_x) > DEADBAND:
                step_x = max(-MAX_STEP, min(MAX_STEP, error_x * KP))
                pan_angle = max(0.0, min(180.0, pan_angle - step_x))
                pan.change_duty_cycle(angle_to_duty(pan_angle))
            else:
                pan.change_duty_cycle(0)

            # Adjust tilt angle if outside deadband (max 85 deg to avoid physical stop)
            if abs(error_y) > DEADBAND:
                step_y = max(-MAX_STEP, min(MAX_STEP, error_y * KP))
                tilt_angle = max(20.0, min(85.0, tilt_angle - step_y))
                tilt.change_duty_cycle(angle_to_duty(tilt_angle))
            else:
                tilt.change_duty_cycle(0)

            # Record instantaneous servo angular velocities (deg/s)
            if dt > 0:
                pan_vel = abs(pan_angle - prev_pan) / dt
                tilt_vel = abs(tilt_angle - prev_tilt) / dt
                if pan_vel > 0:
                    pan_velocities.append(pan_vel)
                if tilt_vel > 0:
                    tilt_velocities.append(tilt_vel)

            # Print displacement and angles in terminal
            print(
                f"Err X={error_x:4d} Y={error_y:4d} | "
                f"Pan={pan_angle:5.1f} Tilt={tilt_angle:5.1f}",
                end="\r"
            )

            # Draw tracking line from center to locked bottle
            cv2.line(frame, (frame_cx, frame_cy), (obj_cx, obj_cy), (0, 255, 255), 2)
        else:
            # Cut PWM pulses when no target is selected or target is lost
            pan.change_duty_cycle(0)
            tilt.change_duty_cycle(0)

        # Draw crisp top-left status bar
        status = "LOCKED" if active_target else "CLICK A BOTTLE"
        draw_label(frame, f"FPS: {fps:.1f} | {status}", 10, 25, text_color=(0, 255, 0), bg_color=(0, 0, 0))

        # Display crisp 640x480 video window
        cv2.imshow(WINDOW_NAME, frame)

        # Press 'q' to quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    # Stop servos and close camera safely
    pan.change_duty_cycle(0)
    tilt.change_duty_cycle(0)
    picam2.stop()
    cv2.destroyAllWindows()

    # Print summary metrics for README documentation
    print("\n\n--- TEST RUN SUMMARY (FOR README) ---")
    if conf_history:
        avg_conf = sum(conf_history) / len(conf_history)
        print(f"Average Detection Confidence : {avg_conf:.3f} ({avg_conf*100:.1f}%)")
    else:
        print("Average Detection Confidence : N/A (no detections)")

    if pan_velocities:
        print(f"Pan Servo Velocity (deg/s)   : Min = {min(pan_velocities):.2f}, Max = {max(pan_velocities):.2f}")
    else:
        print("Pan Servo Velocity (deg/s)   : 0.00 (no movement)")

    if tilt_velocities:
        print(f"Tilt Servo Velocity (deg/s)  : Min = {min(tilt_velocities):.2f}, Max = {max(tilt_velocities):.2f}")
    else:
        print("Tilt Servo Velocity (deg/s)  : 0.00 (no movement)")