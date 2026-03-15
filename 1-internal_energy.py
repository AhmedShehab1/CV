import numpy as np


def get_continuity_energy(current_point, next_point, avg_distance):
    """
    Calculate Euclidean distance between points
    """
    dist = np.linalg.norm(next_point - current_point)
    return np.abs(avg_distance - dist)

def get_curvature_energy(prev_point, current_point, next_point):
    """
    Squared magnitude of the second derivative
    """
    res = prev_point - 2 * current_point + next_point
    return np.sum(res**2)
