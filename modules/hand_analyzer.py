import os
import math
import time
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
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
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.6,
            min_tracking_confidence=0.6)
        self.hand_detector = vision.HandLandmarker.create_from_options(options_hands)
        self.is_drawing = False
        self.pinch_start_distance = 45
        self.pinch_stop_distance = 65
        self.draw_release_frames = 0
        self.max_draw_release_frames = 3
        self.left_gesture_candidate = None
        self.left_gesture_frames = 0
        self.left_gesture_confirm_frames = 4

    def _draw_hand_overlay(self, image, lm_list, color):
        for _, x, y in lm_list:
            cv2.circle(image, (x, y), 2, color, -1)

        for start_idx, end_idx in HAND_CONNECTIONS:
            start_point = (lm_list[start_idx][1], lm_list[start_idx][2])
            end_point = (lm_list[end_idx][1], lm_list[end_idx][2])
            cv2.line(image, start_point, end_point, color, 1)

    def _get_raised_fingers(self, lm_list, is_right_hand):
        raised_fingers = 0

        for tip_id in [8, 12, 16, 20]:
            if lm_list[tip_id][2] < lm_list[tip_id - 2][2]:
                raised_fingers += 1

        if is_right_hand:
            thumb_is_open = lm_list[4][1] > lm_list[3][1]
        else:
            thumb_is_open = lm_list[4][1] < lm_list[3][1]

        return raised_fingers + int(thumb_is_open)

    def _is_open_palm(self, lm_list, is_right_hand):
        raised_without_thumb = 0

        for tip_id in [8, 12, 16, 20]:
            if lm_list[tip_id][2] < lm_list[tip_id - 2][2]:
                raised_without_thumb += 1

        if is_right_hand:
            thumb_is_open = lm_list[4][1] > lm_list[3][1]
        else:
            thumb_is_open = lm_list[4][1] < lm_list[3][1]

        return raised_without_thumb == 4 or (raised_without_thumb >= 3 and thumb_is_open)

    def analyze_hands(self, image, mp_image, img_w, img_h, canvas_manager):
        timestamp_ms = int(time.monotonic() * 1000)
        hand_result = self.hand_detector.detect_for_video(mp_image, timestamp_ms)
        drawing_hand_found = False
        left_gesture_seen = False
        
        if len(hand_result.hand_landmarks) > 0:
            for hand_landmarks, handedness in zip(hand_result.hand_landmarks, hand_result.handedness):
                # À cause du cv2.flip
                is_right_hand = (handedness[0].category_name == 'Left')
                hand_color = (150, 255, 50) if is_right_hand else (80, 80, 255)
                lm_list = []
                for id, lm in enumerate(hand_landmarks):
                    cx, cy = int(lm.x * img_w), int(lm.y * img_h)
                    lm_list.append((id, cx, cy))

                self._draw_hand_overlay(image, lm_list, hand_color)
                 
                if is_right_hand:
                    drawing_hand_found = True
                    x_index, y_index = lm_list[8][1], lm_list[8][2]
                    x_thumb, y_thumb = lm_list[4][1], lm_list[4][2]
                    
                    distance = math.hypot(x_index - x_thumb, y_index - y_thumb)
                    draw_x = x_index
                    draw_y = y_index
                    
                    if self.is_drawing and distance < self.pinch_stop_distance:
                        self.draw_release_frames = 0
                        canvas_manager.draw(image, draw_x, draw_y)
                    elif not self.is_drawing and distance < self.pinch_start_distance:
                        self.is_drawing = True
                        self.draw_release_frames = 0
                        canvas_manager.draw(image, draw_x, draw_y)
                    else:
                        if self.is_drawing and self.draw_release_frames < self.max_draw_release_frames:
                            self.draw_release_frames += 1
                            canvas_manager.draw(image, draw_x, draw_y)
                        else:
                            self.is_drawing = False
                            self.draw_release_frames = 0
                            canvas_manager.hover(image, draw_x, draw_y)
                            canvas_manager.stop_stroke()
                else:
                    left_gesture_seen = True
                    raised_fingers = self._get_raised_fingers(lm_list, is_right_hand)
                    gesture_name = "erase" if self._is_open_palm(lm_list, is_right_hand) else f"color_{raised_fingers}"

                    if gesture_name == self.left_gesture_candidate:
                        self.left_gesture_frames += 1
                    else:
                        self.left_gesture_candidate = gesture_name
                        self.left_gesture_frames = 1

                    if self.left_gesture_frames >= self.left_gesture_confirm_frames:
                        if gesture_name == "erase":
                            x_mid, y_mid = lm_list[9][1], lm_list[9][2]
                            canvas_manager.erase(image, x_mid, y_mid)
                        elif raised_fingers in [0, 1, 2, 3, 4]:
                            canvas_manager.set_pen_color(raised_fingers)

        if not left_gesture_seen:
            self.left_gesture_candidate = None
            self.left_gesture_frames = 0

        if not drawing_hand_found:
            self.is_drawing = False
            self.draw_release_frames = 0
            canvas_manager.stop_stroke()
            canvas_manager.reset()
