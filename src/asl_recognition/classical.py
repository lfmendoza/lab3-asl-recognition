import numpy as np
from skimage.feature import hog
from sklearn.svm import LinearSVC


def hog_features(images: np.ndarray, pixels_per_cell: tuple[int, int] = (8, 8), cells_per_block: tuple[int, int] = (2, 2)) -> np.ndarray:
    return np.stack([hog(image, orientations=9, pixels_per_cell=pixels_per_cell, cells_per_block=cells_per_block, channel_axis=-1, feature_vector=True) for image in images])


def fit_linear_svm(features: np.ndarray, labels: np.ndarray, c: float = 1.0) -> LinearSVC:
    return LinearSVC(C=c, dual="auto", random_state=19644).fit(features, labels)

