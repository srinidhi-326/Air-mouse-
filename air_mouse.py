import cv2
import mediapipe as mp
import pyautogui
import numpy as np

# Screen size
screen_width, screen_height = pyautogui.size()

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

while True:
    success, img = cap.read()
    img = cv2.flip(img, 1)
    h, w, c = img.shape

    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(imgRGB)

    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(img, handLms, mp_hands.HAND_CONNECTIONS)

            landmarks = handLms.landmark

            # Index finger tip (ID 8)
            x = int(landmarks[8].x * w)
            y = int(landmarks[8].y * h)

            # Convert to screen coordinates
            screen_x = np.interp(x, [0, w], [0, screen_width])
            screen_y = np.interp(y, [0, h], [0, screen_height])

            pyautogui.moveTo(screen_x, screen_y)

            # Thumb tip (ID 4)
            thumb_x = int(landmarks[4].x * w)
            thumb_y = int(landmarks[4].y * h)

            # Distance between index & thumb
            distance = np.hypot(thumb_x - x, thumb_y - y)

            if distance < 30:
                pyautogui.click()

    cv2.imshow("Air Mouse", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()