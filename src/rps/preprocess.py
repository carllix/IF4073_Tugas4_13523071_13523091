import cv2
import numpy as np

SIZE = (160, 96)  # width, height


def preprocess(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, SIZE, interpolation=cv2.INTER_AREA)
