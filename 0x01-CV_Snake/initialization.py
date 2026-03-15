import numpy as np


def initialize_circular_contour(center, radius, num_points):
    """
    Generates a set of points in a circle around a center coordinate
    """

    angles = np.linspace(0, 2 * np.pi, num_points, endpoint=False)


    x = center[0] + radius * np.cos(angles)
    y = center[1] + radius * np.sin(angles)

    contour = np.column_stack((x, y))

    return contour

