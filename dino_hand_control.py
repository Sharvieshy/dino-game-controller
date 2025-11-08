import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import math
import time
from collections import deque

pyautogui.FAILSAFE = False


CONTROL_HAND = "Right"   
OPEN_THRESHOLD = 0.30      
CLOSE_THRESHOLD = 0.26     
JUMP_COOLDOWN = 0.3         
SMOOTH_FRAMES = 4           

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.6)

cap = cv2.VideoCapture(0)
last_jump_time = 0
started = False

recent_openness = deque(maxlen=SMOOTH_FRAMES)
hand_state = "NONE"
prev_state = "NONE"

def hand_openness(landmarks):
    tips = [4, 8, 12, 16, 20]
    wrist = landmarks[0]
    dists = [math.dist([landmarks[t].x, landmarks[t].y], [wrist.x, wrist.y]) for t in tips]
    return np.mean(dists)

print(f"[*] Using {CONTROL_HAND} hand for control.")
print("[*] Open hand → Jump, Closed fist → Duck.")
print("[*] Show open hand once to start the game.")
print("[*] Focus Chrome Dino in browser (click it), then wait 3 seconds...")
time.sleep(3)  

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        open_val = None
        current_time = time.time()

        if result.multi_hand_landmarks and result.multi_handedness:
            for hand_landmarks, handedness in zip(result.multi_hand_landmarks, result.multi_handedness):
                label = handedness.classification[0].label
                if label == CONTROL_HAND:
                    mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                    open_val = hand_openness(hand_landmarks.landmark)
                    break

        if open_val is not None:
            recent_openness.append(open_val)
            smooth_open = np.mean(recent_openness)

            if not started and smooth_open > OPEN_THRESHOLD:
                pyautogui.press("space")
                started = True
                print("[+] Game started!")
                time.sleep(1)

            if started:
                if smooth_open > OPEN_THRESHOLD:
                    if current_time - last_jump_time > JUMP_COOLDOWN:
                        pyautogui.press("space")
                        last_jump_time = current_time
                        hand_state = "JUMP"
                    pyautogui.keyUp("down")

                elif smooth_open < CLOSE_THRESHOLD:
                    pyautogui.keyDown("down")
                    hand_state = "DUCK"
                else:
                    pyautogui.keyUp("down")
                    hand_state = "NONE"
        else:
            pyautogui.keyUp("down")
            hand_state = "NONE"

        cv2.putText(frame, f"State: {hand_state}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
        if open_val:
            cv2.putText(frame, f"Openness: {open_val:.3f}", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)

        cv2.imshow("Chrome Dino - Hand Control", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    pyautogui.keyUp("down")
    cap.release()
    cv2.destroyAllWindows()
    print("\n[!] Camera and windows released cleanly.")


        
                

    

                
        