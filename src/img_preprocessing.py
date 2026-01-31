# src/img_preprocessing.py
import cv2
import numpy as np
from PIL import Image


def preprocess(img):
    # convert PIL → grayscale numpy
    img = np.array(img.convert("L"))

    # convert to uint8 if necessary
    img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # local contrast enhancement
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    img = clahe.apply(img)

    # edge-preserving denoise
    img = cv2.bilateralFilter(img, d=5, sigmaColor=50, sigmaSpace=50)

    # light unsharp mask
    blur = cv2.GaussianBlur(img, (0, 0), 2)
    img = cv2.addWeighted(img, 1.2, blur, -0.2, 0)

    # convert back to RGB PIL for embedding
    img = Image.fromarray(img).convert("RGB")

    return img
