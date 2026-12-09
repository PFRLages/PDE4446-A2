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

# Control tuning values for 320x240 frame
DEADBAND = 15    # Ignore small errors near the center
KP = 0.035       # Controls how fast the servos react to error
MAX_STEP = 6.0   # Max degrees to move per frame

# Load the YOLO model
model = YOLO("yolov8n.pt")

# Setup the Raspberry Pi camera at 320x240 for faster inference
picam2 = Picamera2()
picam2.configure(
    picam2.create_preview_configuration(
        main={"size": (320, 240)}
    )
)
picam2.start()

try:
    while True:
        # Grab a frame from the camera
        frame = picam2.capture_array()

        # Run YOLO detection on the frame
        results = model(frame, verbose=False)

        # Find the center of the camera frame
        frame_h, frame_w = frame.shape[:2]
        frame_cx = frame_w // 2
        frame_cy = frame_h // 2

        # Draw center dot and deadband circle on screen
        cv2.circle(frame, (frame_cx, frame_cy), 5, (0, 0, 255), -1)
        cv2.circle(frame, (frame_cx, frame_cy), DEADBAND, (0, 0, 255), 1)

        # Pick the bottle with the highest confidence
        best_bottle = None
        best_conf = 0.0

        for result in results:
            for box in result.boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                name = model.names[cls]

                if name == "bottle" and conf >= 0.5 and conf > best_conf:
                    best_conf = conf
                    best_bottle = box

        # Move pan and tilt servos if a bottle is found
        if best_bottle is not None:
            x1, y1, x2, y2 = map(int, best_bottle.xyxy[0])
            bottle_cx = (x1 + x2) // 2
            bottle_cy = (y1 + y2) // 2

            # Calculate distance from frame center
            error_x = bottle_cx - frame_cx
            error_y = bottle_cy - frame_cy

            # Adjust pan angle if outside deadband
            if abs(error_x) > DEADBAND:
                step_x = max(-MAX_STEP, min(MAX_STEP, error_x * KP))
                pan_angle = max(0.0, min(180.0, pan_angle - step_x))
                pan.change_duty_cycle(angle_to_duty(pan_angle))
            else:
                pan.change_duty_cycle(0)

            # Adjust tilt angle if outside deadband (direction inverted to match mount)
            if abs(error_y) > DEADBAND:
                step_y = max(-MAX_STEP, min(MAX_STEP, error_y * KP))
                tilt_angle = max(20.0, min(120.0, tilt_angle - step_y))
                tilt.change_duty_cycle(angle_to_duty(tilt_angle))
            else:
                tilt.change_duty_cycle(0)

            # Print error and current servo angles in terminal
            print(
                f"Err X={error_x:4d} Y={error_y:4d} | "
                f"Pan={pan_angle:5.1f} Tilt={tilt_angle:5.1f}",
                end="\r"
            )

            # Draw bounding box, center dot, and tracking line
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.circle(frame, (bottle_cx, bottle_cy), 5, (255, 0, 0), -1)
            cv2.line(frame, (frame_cx, frame_cy), (bottle_cx, bottle_cy), (0, 255, 255), 2)
            cv2.putText(
                frame,
                f"bottle {best_conf:.2f}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )
        else:
            # Cut PWM pulses if no bottle is in view
            pan.change_duty_cycle(0)
            tilt.change_duty_cycle(0)

        # Show the video feed
        cv2.imshow("YOLO Bottle Tracking", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

        # Press 'q' to quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    # Stop servos and close camera safely
    pan.change_duty_cycle(0)
    tilt.change_duty_cycle(0)
    picam2.stop()
    cv2.destroyAllWindows()