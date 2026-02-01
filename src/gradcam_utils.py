import cv2
import numpy as np


def overlay_heatmap(image, cam):
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    overlay = heatmap * 0.4 + image
    return np.uint8(overlay)

