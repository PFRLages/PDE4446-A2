from picamera2 import Picamera2
from ultralytics import YOLO
import cv2

# Load the YOLO model
model = YOLO("yolov8n.pt")

# Setup the Raspberry Pi camera
picam2 = Picamera2()
picam2.configure(
    picam2.create_preview_configuration(
        main={"size": (640, 480)}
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

        # Draw a red dot at the center of the screen
        cv2.circle(frame, (frame_cx, frame_cy), 5, (0, 0, 255), -1)

        # Loop through everything YOLO detected
        for result in results:
            for box in result.boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                name = model.names[cls]

                # Only look at bottles with at least 50% confidence
                if name != "bottle" or conf < 0.5:
                    continue

                # Get bounding box corners and find bottle center
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                bottle_cx = (x1 + x2) // 2
                bottle_cy = (y1 + y2) // 2

                # Calculate how far the bottle is from the center of the frame
                error_x = bottle_cx - frame_cx
                error_y = bottle_cy - frame_cy

                # Print the X and Y distance in the terminal
                print(f"X={error_x:4d}  Y={error_y:4d}", end="\r")

                # Draw box around bottle, center dot, and line to frame center
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.circle(frame, (bottle_cx, bottle_cy), 5, (255, 0, 0), -1)
                cv2.line(frame, (frame_cx, frame_cy), (bottle_cx, bottle_cy), (0, 255, 255), 2)
                cv2.putText(
                    frame,
                    f"{name} {conf:.2f}",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

        # Show the video feed (convert RGB to BGR for OpenCV)
        cv2.imshow("YOLO Bottle Tracking", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

        # Press 'q' to quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    # Clean up camera and windows when closing
    picam2.stop()
    cv2.destroyAllWindows()