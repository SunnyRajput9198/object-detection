import cv2
import mediapipe as mp
from ultralytics import YOLO

# Use webcam instead of video file
cap = cv2.VideoCapture(0)   # 0 = default camera, use 1/2 for external cameras

USE_MEDIAPIPE = True
USE_YOLO = True

mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils

pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=2,
    smooth_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) if USE_MEDIAPIPE else None

yolo_model = YOLO("yolov8n.pt") if USE_YOLO else None

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Run YOLO
    if yolo_model:
        results = yolo_model(frame, verbose=False)
        frame = results[0].plot()

    # Run Mediapipe
    if pose:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose.process(rgb)

        if res.pose_landmarks:
            mp_draw.draw_landmarks(
                frame,
                res.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                mp_draw.DrawingSpec(color=(255, 255, 255), thickness=2, circle_radius=2),
                mp_draw.DrawingSpec(color=(255, 255, 255), thickness=2)
            )

    # Show the frame in real-time
    cv2.imshow("YOLO + MediaPipe Live", frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
