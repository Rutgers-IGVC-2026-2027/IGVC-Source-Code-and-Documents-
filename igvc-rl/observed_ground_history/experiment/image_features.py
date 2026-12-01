"""Lazy common image operations scoped to ONE immutable control observation.

The controller creates a fresh object each tick. Detectors retain their masks,
thresholds, projection and state; no stamp-based or cross-frame cache is used.
"""
import cv2

class ImageFeatures:
    def __init__(self, image):
        self.image = image
        self._hsv = None
        self._blur7 = None

    @property
    def hsv(self):
        if self._hsv is None:
            self._hsv = cv2.cvtColor(self.image, cv2.COLOR_BGR2HSV)
        return self._hsv

    @property
    def blur7(self):
        if self._blur7 is None:
            self._blur7 = cv2.GaussianBlur(self.hsv[:, :, 2], (0, 0), 7)
        return self._blur7


def for_image(image, features=None):
    """Mismatched images never reuse features from another observation."""
    return features if isinstance(features, ImageFeatures) and features.image is image else ImageFeatures(image)
