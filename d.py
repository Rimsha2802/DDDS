import cv2
import dlib
import numpy as np
from scipy.spatial import distance
import mediapipe as mp
from pygame import mixer

# Initialize mixer for alert sound
mixer.init()
mixer.music.load("music.wav")

# Function to calculate the Eye Aspect Ratio (EAR)
def eye_aspect_ratio(eye):
    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    C = distance.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)

# Parameters
EAR_THRESHOLD = 0.22
FRAME_CHECK = 50

# Initialize dlib's face detector and facial landmark predictor
predictor_path = "shape_predictor_68_face_landmarks.dat"
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor(predictor_path)

# Initialize Mediapipe for Face Mesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(min_detection_confidence=0.7, min_tracking_confidence=0.7)

# Initialize video capture object
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Unable to access the camera.")
    exit()

# Detection loop
flag = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Mediapipe face mesh detection
    results = face_mesh.process(rgb_frame)
    faces = detector(frame)  # Dlib face detection

    if faces:
        # Find the largest face based on area (width * height)
        largest_face = None
        largest_area = 0
        for face in faces:
            x1, y1, x2, y2 = face.left(), face.top(), face.right(), face.bottom()
            area = (x2 - x1) * (y2 - y1)
            if area > largest_area:
                largest_area = area
                largest_face = face

        if largest_face:
            # Draw rectangle around the largest face
            x1, y1, x2, y2 = largest_face.left(), largest_face.top(), largest_face.right(), largest_face.bottom()
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)  # Green rectangle around the face

            # Dlib face landmarks detection for the largest face
            landmarks = predictor(frame, largest_face)
            left_eye = []
            right_eye = []

            # Left eye landmarks (dlib indices)
            for i in range(36, 42):
                left_eye.append((landmarks.part(i).x, landmarks.part(i).y))

            # Right eye landmarks (dlib indices)
            for i in range(42, 48):
                right_eye.append((landmarks.part(i).x, landmarks.part(i).y))

            # Calculate EAR for both eyes
            left_ear = eye_aspect_ratio(left_eye)
            right_ear = eye_aspect_ratio(right_eye)
            ear = (left_ear + right_ear) / 2.0

            # Draw eye landmarks and contours
            for point in left_eye:
                cv2.circle(frame, (point[0], point[1]), 1, (0, 255, 0), -1)
            for point in right_eye:
                cv2.circle(frame, (point[0], point[1]), 1, (0, 255, 0), -1)

            # Check for drowsiness
            if ear < EAR_THRESHOLD:
                flag += 1
                if flag >= FRAME_CHECK:
                    cv2.putText(frame, "****************ALERT!****************", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    if not mixer.music.get_busy():
                        mixer.music.play()
            else:
                flag = 0

    cv2.imshow("Driver Drowsiness Detection", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):  # Press 'q' to quit
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()











