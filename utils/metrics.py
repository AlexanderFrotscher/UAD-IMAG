__author__ = "Alexander Frotscher"
__email__ = "alexander.frotscher@student.uni-tuebingen.de"

import numpy as np
from scipy.ndimage import label, generate_binary_structure

def dice(pred: np.ndarray, truth: np.ndarray) -> float:
    pred = pred.reshape(pred.shape[0], -1)
    truth = truth.reshape(truth.shape[0], -1)
    num = 2 * (np.sum((pred * truth), axis=(-1)))
    den = (np.sum(pred,axis=(-1)) + np.sum(truth,axis=(-1)))
    return num / den

def fpr(pred: np.ndarray, truth: np.ndarray)-> float:
    fp = np.sum(np.logical_and(pred == 1, truth == 0))
    tn = np.sum(np.logical_and(pred == 0, truth == 0))
    return np.round(fp/(fp+tn),5)

def betti0(mask: np.ndarray) -> int:
    """
    Compute Betti-0 (number of connected components) for a binary mask.

    Parameters
    ----------
    mask : np.ndarray
        array (foreground = 1/True, background = 0/False)
    Returns
    -------
    int
        Number of connected components
    """
    assert mask.ndim == 2 or mask.ndim == 3, 'Expected a 2D or 3D array!'
    mask = mask.astype(bool)
    if mask.ndim == 2:
        structure = generate_binary_structure(rank=2, connectivity=2)
        _, n_components = label(mask, structure=structure)
    elif mask.ndim == 3:
        structure = generate_binary_structure(rank=3, connectivity=2)
        _, n_components = label(mask, structure=structure)
    return int(n_components)


def betti0_error(pred: np.ndarray, truth: np.ndarray) -> int:
    b0_pred = []
    b0_truth = []
    for p, t in zip(pred, truth):
        b0_pred.append(betti0(p))
        b0_truth.append(betti0(t))
    return np.abs(np.asanyarray(b0_pred) - np.asanyarray(b0_truth))


