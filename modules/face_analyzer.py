import os
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

class FaceAnalyzer:
    def __init__(self, model_path='face_landmarker.task'):
        if not os.path.exists(model_path):
            print(f"Erreur: Le modèle '{model_path}' est introuvable.")
            print("Veuillez patienter pendant le téléchargement (recommencez le script après)...")
            exit(1)
            
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=True,
            num_faces=1)
        self.detector = vision.FaceLandmarker.create_from_options(options)

    def draw_face_hud(self, image, mp_image, img_w, img_h):
        detection_result = self.detector.detect(mp_image)
        
        if len(detection_result.face_landmarks) > 0:
            for i, face_landmarks in enumerate(detection_result.face_landmarks):
                has_matrix = False
                x_pitch, y_yaw = 0.0, 0.0
                
                # Matrice de transformation
                if hasattr(detection_result, 'facial_transformation_matrixes') and detection_result.facial_transformation_matrixes is not None:
                    if len(detection_result.facial_transformation_matrixes) > i:
                        matrix = detection_result.facial_transformation_matrixes[i]
                        rmat = matrix[0:3, 0:3]
                        angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)
                        x_pitch = angles[0]
                        y_yaw = angles[1]
                        has_matrix = True
                
                if not has_matrix:
                    nose_tip = face_landmarks[1]
                    chin = face_landmarks[152]
                    left_eye = face_landmarks[33]
                    right_eye = face_landmarks[263]
                    left_mouth = face_landmarks[61]
                    right_mouth = face_landmarks[291]
                    
                    image_points = np.array([
                        (nose_tip.x * img_w, nose_tip.y * img_h),
                        (chin.x * img_w, chin.y * img_h),
                        (left_eye.x * img_w, left_eye.y * img_h),
                        (right_eye.x * img_w, right_eye.y * img_h),
                        (left_mouth.x * img_w, left_mouth.y * img_h),
                        (right_mouth.x * img_w, right_mouth.y * img_h)
                    ], dtype=np.float64)

                    model_points = np.array([
                        (0.0, 0.0, 0.0), (0.0, -330.0, -65.0),
                        (-225.0, 170.0, -135.0), (225.0, 170.0, -135.0),
                        (-150.0, -150.0, -125.0), (150.0, -150.0, -125.0)
                    ], dtype=np.float64)

                    focal_length = 1.0 * img_w
                    cam_matrix = np.array([[focal_length, 0, img_w / 2],
                                           [0, focal_length, img_h / 2],
                                           [0, 0, 1]], dtype=np.float64)
                    dist_matrix = np.zeros((4, 1), dtype=np.float64)

                    success_pnp, rot_vec, _ = cv2.solvePnP(model_points, image_points, cam_matrix, dist_matrix)
                    rmat, _ = cv2.Rodrigues(rot_vec)
                    angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)
                    x_pitch = angles[0]
                    y_yaw = angles[1]

                # Bords
                x_coords = [int(lm.x * img_w) for lm in face_landmarks]
                y_coords = [int(lm.y * img_h) for lm in face_landmarks]
                
                x_min, x_max = min(x_coords), max(x_coords)
                y_min, y_max = min(y_coords), max(y_coords)
                
                margin = 20
                x_min, y_min = max(0, x_min - margin), max(0, y_min - margin)
                x_max, y_max = min(img_w, x_max + margin), min(img_h, y_max + margin)

                if (abs(x_pitch) < 15) and (abs(y_yaw) < 15):
                    face_color = (255, 200, 50) # Cyan clair pro
                    text = "En face"
                else:
                    face_color = (50, 120, 255) # Corail
                    text = "Tourne"
                
                # Masque 3D
                for lm in face_landmarks:
                    fcx, fcy = int(lm.x * img_w), int(lm.y * img_h)
                    cv2.circle(image, (fcx, fcy), 1, face_color, -1)
                
                info_text = f"{text}  P:{int(x_pitch)} Y:{int(y_yaw)}"
                font = cv2.FONT_HERSHEY_SIMPLEX
                text_scale = 0.5
                text_size = cv2.getTextSize(info_text, font, text_scale, 1)[0]
                
                bg_x, bg_y = x_min, max(0, y_min - 30)
                cv2.rectangle(image, (bg_x, bg_y), (bg_x + text_size[0] + 10, bg_y + text_size[1] + 10), (30, 30, 30), cv2.FILLED)
                cv2.putText(image, info_text, (bg_x + 5, bg_y + text_size[1] + 5), font, text_scale, (255, 255, 255), 1)
