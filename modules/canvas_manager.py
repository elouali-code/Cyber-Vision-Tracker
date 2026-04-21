import cv2
import numpy as np

class CanvasManager:
    def __init__(self, width, height):
        self.width = width
        self.height = height
        self.canvas = np.zeros((height, width, 3), dtype=np.uint8)
        self.prev_x, self.prev_y = 0, 0
        self.smooth_x, self.smooth_y = 0, 0
        self.pen_color = (255, 230, 50)
        
    def _smooth(self, draw_x, draw_y):
        if self.smooth_x == 0 and self.smooth_y == 0:
            self.smooth_x, self.smooth_y = draw_x, draw_y
        else:
            self.smooth_x = int(0.5 * draw_x + 0.5 * self.smooth_x)
            self.smooth_y = int(0.5 * draw_y + 0.5 * self.smooth_y)
            
    def draw(self, image, x, y):
        self._smooth(x, y)
        cv2.circle(image, (self.smooth_x, self.smooth_y), 8, self.pen_color, cv2.FILLED)
        
        if self.prev_x == 0 and self.prev_y == 0:
            self.prev_x, self.prev_y = self.smooth_x, self.smooth_y
            
        cv2.line(self.canvas, (self.prev_x, self.prev_y), (self.smooth_x, self.smooth_y), self.pen_color, 8)
        self.prev_x, self.prev_y = self.smooth_x, self.smooth_y
        
    def hover(self, image, x, y):
        self._smooth(x, y)
        cv2.circle(image, (self.smooth_x, self.smooth_y), 6, (200, 200, 200), 2)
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
