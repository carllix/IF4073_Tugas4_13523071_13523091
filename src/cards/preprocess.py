import cv2
import numpy as np

CARD_SIZE = (200, 300)  # width, height
CORNER = (36, 84)  # rank + suit index crop
MAX_SIDE = 700


def local_std(gray: np.ndarray, window: int = 5) -> np.ndarray:
    gray = gray.astype(np.float32)
    mean = cv2.blur(gray, (window, window))
    return np.sqrt(np.maximum(cv2.blur(gray * gray, (window, window)) - mean * mean, 0))


def card_mask(
    image: np.ndarray,
    sat_max: int = 15,
    val_min: int = 130,
    std_max: float = 3,
    close: int = 9,
    open_: int = 21,
    hulls: bool = False,
) -> np.ndarray:
    # card face is neutral white and flat, backgrounds are coloured or textured
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    white = cv2.inRange(hsv, (0, 0, val_min), (180, sat_max, 255))
    flat = (local_std(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)) <= std_max).astype(np.uint8) * 255
    mask = cv2.bitwise_and(white, flat)
    if hulls:  # face cards only leave a broken white frame
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close, close)))
    mask = fill_holes(mask, hulls)
    # cut thin bridges to bright background
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_, open_)))


def fill_holes(mask: np.ndarray, hulls: bool = False) -> np.ndarray:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if hulls:
        contours = [cv2.convexHull(c) for c in contours]
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, contours, -1, 255, cv2.FILLED)
    return filled


def locate(image: np.ndarray, **params) -> tuple[np.ndarray, np.ndarray | None]:
    mask = card_mask(image, **params)
    corners = find_card(mask)
    if corners is None:
        mask = card_mask(image, hulls=True, **params)
        corners = find_card(mask)
    return mask, corners


def find_card(mask: np.ndarray, min_area: float = 0.02) -> np.ndarray | None:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = mask.shape
    best, best_score = None, 0.0
    for contour in contours:
        contour = cv2.convexHull(contour)  # pips on the edge leave notches
        area = cv2.contourArea(contour)
        if area < min_area * h * w:
            continue
        rect = cv2.minAreaRect(contour)
        rw, rh = rect[1]
        if rw == 0 or rh == 0:
            continue
        aspect = min(rw, rh) / max(rw, rh)
        fill = area / (rw * rh)  # rounded corners keep this under 1
        if not 0.45 < aspect < 0.95 or fill < 0.75:
            continue
        if area > best_score:
            best, best_score = contour, area
    if best is None:
        return None
    return refine_corners(best)


def refine_corners(contour: np.ndarray) -> np.ndarray:
    hull = cv2.convexHull(contour)
    poly = cv2.approxPolyDP(hull, 0.02 * cv2.arcLength(hull, True), True)
    if len(poly) == 4:
        return poly.reshape(4, 2).astype(np.float32)
    return cv2.boxPoints(cv2.minAreaRect(contour)).astype(np.float32)


def order_corners(pts: np.ndarray) -> np.ndarray:
    # tl, tr, br, bl with the long side vertical
    center = pts.mean(0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    pts = pts[np.argsort(angles)]  # clockwise
    pts = np.roll(pts, -int(np.argmin(pts.sum(1))), 0)
    if np.linalg.norm(pts[1] - pts[0]) > np.linalg.norm(pts[2] - pts[1]):
        pts = np.roll(pts, -1, 0)  # landscape
    return pts


def warp_card(image: np.ndarray, corners: np.ndarray, size=CARD_SIZE) -> np.ndarray:
    w, h = size
    dst = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    M = cv2.getPerspectiveTransform(order_corners(corners), dst)
    return cv2.warpPerspective(image, M, size, flags=cv2.INTER_AREA)


def corner_crops(card: np.ndarray) -> list[np.ndarray]:
    # top-left and bottom-right index, the card looks the same after a 180 turn
    cw, ch = CORNER
    return [card[:ch, :cw], cv2.rotate(card, cv2.ROTATE_180)[:ch, :cw]]


def resize(image: np.ndarray) -> tuple[np.ndarray, float]:
    scale = min(1.0, MAX_SIDE / max(image.shape[:2]))
    if scale == 1.0:
        return image, scale
    size = (round(image.shape[1] * scale), round(image.shape[0] * scale))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA), scale
