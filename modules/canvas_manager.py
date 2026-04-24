import cv2
import numpy as np

class CanvasManager:
    def __init__(self, width, height):
        self.width = width
        self.height = height
        self.canvas = np.zeros((height, width, 3), dtype=np.uint8)
        self.prev_x, self.prev_y = 0, 0
        self.smooth_x, self.smooth_y = 0, 0
        self.available_colors = {
            0: (255, 120, 220),
            1: (255, 230, 50),
            2: (120, 255, 120),
            3: (80, 200, 255),
            4: (255, 120, 0),
        }
        self.color_names = {
            0: "Rose",
            1: "Jaune",
            2: "Vert",
            3: "Bleu",
            4: "Orange",
        }
        self.current_color_slot = 1
        self.pen_color = self.available_colors[1]
        self.brush_radius = 5

    def set_pen_color(self, color_slot):
        if color_slot in self.available_colors:
            self.current_color_slot = color_slot
            self.pen_color = self.available_colors[color_slot]

    def get_current_color_name(self):
        return self.color_names.get(self.current_color_slot, "Inconnue")

    def get_current_color(self):
        return self.pen_color
        
    def _smooth(self, draw_x, draw_y):
        if self.smooth_x == 0 and self.smooth_y == 0:
            self.smooth_x, self.smooth_y = draw_x, draw_y
        else:
            self.smooth_x = int(0.5 * draw_x + 0.5 * self.smooth_x)
            self.smooth_y = int(0.5 * draw_y + 0.5 * self.smooth_y)
            
    def draw(self, image, x, y):
        self._smooth(x, y)
        cv2.circle(image, (self.smooth_x, self.smooth_y), self.brush_radius, self.pen_color, cv2.FILLED, lineType=cv2.LINE_AA)
        
        if self.prev_x == 0 and self.prev_y == 0:
            self.prev_x, self.prev_y = self.smooth_x, self.smooth_y

        
        cv2.line(
            self.canvas,
            (self.prev_x, self.prev_y),
            (self.smooth_x, self.smooth_y),
            self.pen_color,
            self.brush_radius * 2,
            lineType=cv2.LINE_AA,
        )
        cv2.circle(self.canvas, (self.prev_x, self.prev_y), self.brush_radius, self.pen_color, cv2.FILLED, lineType=cv2.LINE_AA)
        cv2.circle(self.canvas, (self.smooth_x, self.smooth_y), self.brush_radius, self.pen_color, cv2.FILLED, lineType=cv2.LINE_AA)
        self.prev_x, self.prev_y = self.smooth_x, self.smooth_y
        
    def hover(self, image, x, y):
        self._smooth(x, y)
        cv2.circle(image, (self.smooth_x, self.smooth_y), 6, (200, 200, 200), 2)

    def stop_stroke(self):
        self.prev_x, self.prev_y = 0, 0
        
    def erase(self, image, x, y): # image not strictly needed here but kept for signature
        cv2.circle(self.canvas, (x, y), 50, (0, 0, 0), cv2.FILLED)
        self.reset()
        
    def reset(self):
        self.prev_x, self.prev_y = 0, 0
        self.smooth_x, self.smooth_y = 0, 0
        
    def overlay_on(self, image):
        canvas_gray = cv2.cvtColor(self.canvas, cv2.COLOR_BGR2GRAY)
        _, img_inv = cv2.threshold(canvas_gray, 10, 255, cv2.THRESH_BINARY_INV)
        img_inv = cv2.cvtColor(img_inv, cv2.COLOR_GRAY2BGR)
        
        image = cv2.bitwise_and(image, img_inv)
        image = cv2.bitwise_or(image, self.canvas)
        return image
