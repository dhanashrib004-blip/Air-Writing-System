import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import cv2
import mediapipe as mp
import numpy as np
import pytesseract

# Set Tesseract Path (CHANGE if needed)
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# Initialize MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

canvas = None
prev_x, prev_y = 0, 0
draw_color = (255, 0, 0)

def fingers_up(hand_landmarks):
    fingers = []

    # Thumb
    if hand_landmarks.landmark[4].x < hand_landmarks.landmark[3].x:
        fingers.append(1)
    else:
        fingers.append(0)

    # Other fingers
    tips = [8, 12, 16, 20]
    for tip in tips:
        if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[tip - 2].y:
            fingers.append(1)
        else:
            fingers.append(0)

    return fingers

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)

    if canvas is None:
        canvas = np.zeros_like(frame)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:

            h, w, c = frame.shape
            x = int(hand_landmarks.landmark[8].x * w)
            y = int(hand_landmarks.landmark[8].y * h)

            finger_status = fingers_up(hand_landmarks)

            # Two fingers up = Drawing Mode
            if finger_status[1] == 1 and finger_status[2] == 1:

                cv2.circle(frame, (x, y), 8, draw_color, -1)

                if prev_x == 0 and prev_y == 0:
                    prev_x, prev_y = x, y

                cv2.line(canvas, (prev_x, prev_y), (x, y), draw_color, 5)
                prev_x, prev_y = x, y

            else:
                prev_x, prev_y = 0, 0

            # Color Selection (Top Area)
            if y < 100:
                if x < 200:
                    draw_color = (255, 0, 0)  # Blue
                elif x < 400:
                    draw_color = (0, 255, 0)  # Green
                elif x < 600:
                    draw_color = (0, 0, 255)  # Red

            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    # Draw Color Buttons
    cv2.rectangle(frame, (0, 0), (200, 100), (255, 0, 0), -1)
    cv2.rectangle(frame, (200, 0), (400, 100), (0, 255, 0), -1)
    cv2.rectangle(frame, (400, 0), (600, 100), (0, 0, 255), -1)

    combined = cv2.add(frame, canvas)
    cv2.imshow("Advanced AI Air Writing", combined)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('c'):
        canvas = np.zeros_like(frame)

    if key == ord('s'):
        cv2.imwrite("air_writing_output.png", canvas)
        print("Image Saved!")

    if key == ord('t'):
        gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        text = pytesseract.image_to_string(gray)
        print("Recognized Text:", text)

    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
