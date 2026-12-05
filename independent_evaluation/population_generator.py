import numpy as np
from scipy.stats import qmc

def generate():
    lower = np.array([0.94, 2.9, 0.020, 0.11, 0.03])
    upper = np.array([1.00, 3.2, 0.024, 0.14, 0.08])
    unit = qmc.LatinHypercube(d=5, seed=20261101).random(n=200)
    return qmc.scale(unit, lower, upper)
