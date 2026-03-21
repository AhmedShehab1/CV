import numpy as np
import cv2


def initialize_circular_contour(center, radius, num_points):
    """
    Generates a set of points in a circle around a center coordinate
    """

    angles = np.linspace(0, 2 * np.pi, num_points, endpoint=False)


    x = center[0] + radius * np.cos(angles)
    y = center[1] + radius * np.sin(angles)

    contour = np.column_stack((x, y))

    return contour


def initialize_contour_from_image(image, num_points, fallback_ratio=0.35):
    """
    Build an initial circular contour around the largest foreground component.
    Falls back to a centered circle if no foreground component is found.
    """
    if image is None:
        raise ValueError("Input image is None")

    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    h, w = gray.shape
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # Binary mask for white-background object images (apple/fish style)
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        largest = max(contours, key=cv2.contourArea)
        (cx, cy), encl_radius = cv2.minEnclosingCircle(largest)

        if encl_radius > 1:
            center = (cx, cy)
            radius = max(5.0, encl_radius * 0.9)
            return initialize_circular_contour(center, radius, num_points)

    # Fallback: centered circle sized to the image
    center = (w / 2.0, h / 2.0)
    radius = fallback_ratio * min(w, h)
    return initialize_circular_contour(center, radius, num_points)

