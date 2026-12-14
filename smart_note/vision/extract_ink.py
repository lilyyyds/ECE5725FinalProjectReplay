"""Image preprocessing and dependency-light Zhang-Suen skeletonization."""
import cv2
import numpy as np


def extract_ink(image, min_area=8, threshold='otsu'):
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError('Expected a nonempty BGR color image')
    if min(image.shape[:2]) < 3 or min_area < 1:
        raise ValueError('Image must be at least 3x3; min_area must be positive')
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if threshold == 'adaptive':
        block = min(41, min(gray.shape) // 2 * 2 - 1)
        binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                      cv2.THRESH_BINARY_INV, max(3, block), 12)
    elif threshold == 'otsu':
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    else:
        raise ValueError('Threshold must be otsu or adaptive')
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    keep = np.zeros(count, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    mask = keep[labels]
    if not mask.any():
        raise ValueError('No ink found; check the crop, lighting, or minimum component area')
    return mask


def skeletonize(mask):
    """Thin foreground while retaining topology, including border pixels."""
    image = np.pad(np.asarray(mask, dtype=np.uint8), 1)
    while True:
        changed = False
        for step in (0, 1):
            p = [image[:-2, 1:-1], image[:-2, 2:], image[1:-1, 2:],
                 image[2:, 2:], image[2:, 1:-1], image[2:, :-2],
                 image[1:-1, :-2], image[:-2, :-2]]
            neighbors = sum(p)
            transitions = sum((p[i] == 0) & (p[(i + 1) % 8] == 1) for i in range(8))
            if step == 0:
                safe = (p[0] * p[2] * p[4] == 0) & (p[2] * p[4] * p[6] == 0)
            else:
                safe = (p[0] * p[2] * p[6] == 0) & (p[0] * p[4] * p[6] == 0)
            remove = (image[1:-1, 1:-1] == 1) & (neighbors >= 2) & (neighbors <= 6) & (transitions == 1) & safe
            if remove.any():
                image[1:-1, 1:-1][remove] = 0
                changed = True
        if not changed:
            result = image[1:-1, 1:-1].astype(bool)
            # Parallel thinning can erase a tiny symmetric component (e.g. 2x2).
            # Retain a representative foreground pixel for every input component.
            count, labels, stats, centroids = cv2.connectedComponentsWithStats(
                np.asarray(mask, dtype=np.uint8), connectivity=8)
            represented = set(labels[result].tolist())
            for label in range(1, count):
                if label not in represented:
                    x, y, w, h = stats[label, :4]
                    local_y, local_x = np.nonzero(labels[y:y + h, x:x + w] == label)
                    distances = ((local_x + x - centroids[label, 0]) ** 2 +
                                 (local_y + y - centroids[label, 1]) ** 2)
                    index = distances.argmin()
                    result[local_y[index] + y, local_x[index] + x] = True
            return result
