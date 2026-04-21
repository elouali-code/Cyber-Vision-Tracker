import os
import math
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), # Pouce
    (0, 5), (5, 6), (6, 7), (7, 8), # Index
    (5, 9), (9, 10), (10, 11), (11, 12), # Majeur
    (9, 13), (13, 14), (14, 15), (15, 16), # Annulaire
    (13, 17), (17, 18), (18, 19), (19, 20), # Auriculaire
    (0, 17) # Base
]

class HandAnalyzer:
    def __init__(self, model_path='hand_landmarker.task'):
        if not os.path.exists(model_path):
            print(f"Erreur: Le modèle '{model_path}' est introuvable.")
            print("Veuillez patienter pendant le téléchargement (recommencez le script après)...")
            exit(1)
            
        base_options_hands = python.BaseOptions(model_asset_path=model_path)
        options_hands = vision.HandLandmarkerOptions(
            base_options=base_options_hands,
            num_hands=2,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.6,
            min_tracking_confidence=0.6)
        self.hand_detector = vision.HandLandmarker.create_from_options(options_hands)

    def analyze_hands(self, image, mp_image, img_w, img_h, canvas_manager):
        hand_result = self.hand_detector.detect(mp_image)
        right_hand_found = False
        
        if len(hand_result.hand_landmarks) > 0:
            for hand_landmarks, handedness in zip(hand_result.hand_landmarks, hand_result.handedness):
                # À cause du cv2.flip
                is_right_hand = (handedness[0].category_name == 'Left')
                hand_color = (150, 255, 50) if is_right_hand else (80, 80, 255)
                
                lm_list = []
                for id, lm in enumerate(hand_landmarks):
                    cx, cy = int(lm.x * img_w), int(lm.y * img_h)
                    lm_list.append((id, cx, cy))
                    cv2.circle(image, (cx, cy), 2, hand_color, -1)
                
                for conn in HAND_CONNECTIONS:
                    pt1 = (lm_list[conn[0]][1], lm_list[conn[0]][2])
                    pt2 = (lm_list[conn[1]][1], lm_list[conn[1]][2])
                    cv2.line(image, pt1, pt2, hand_color, 1)
                
                if is_right_hand:
                    right_hand_found = True
                    fingers = []
                    for tip_id in [8, 12, 16, 20]:
                        if lm_list[tip_id][2] < lm_list[tip_id - 2][2]:
                            fingers.append(1)
                        else:
                            fingers.append(0)
                            
                    x_index, y_index = lm_list[8][1], lm_list[8][2]
                    x_thumb, y_thumb = lm_list[4][1], lm_list[4][2]
                    
                    distance = math.hypot(x_index - x_thumb, y_index - y_thumb)
                    draw_x = int((x_index + x_thumb) / 2)
                    draw_y = int((y_index + y_thumb) / 2)
                    
                    if fingers == [1, 1, 1, 1]:
                        x_mid, y_mid = lm_list[9][1], lm_list[9][2]
                        canvas_manager.erase(image, x_mid, y_mid)
                    elif distance < 40:
                        canvas_manager.draw(image, draw_x, draw_y)
                    else:
                        canvas_manager.hover(image, draw_x, draw_y)

        if not right_hand_found:
            canvas_manager.reset()
