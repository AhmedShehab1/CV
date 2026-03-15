import numpy as np


def get_chain_code(contour):
    chain_code = []

    # mapping: 0=E, 1=NE, 2=N, 3=NW, 4=W, 5=SW, 6=S, 7=SE
    lookup = {
        (1, 0): 0, (1, -1): 1, (0, -1): 2, (-1, -1): 3, (-1, 0): 4, (-1, 1): 5, (0, 1): 6, (1, 1): 7
    }

    for i in range(len(contour)):
        p1 = contour[i]
        p2 = contour[(i + 1) % len(contour)]

        dx = np.sign(p2[0] - p1[0])
        dy = np.sign(p2[1] - p1[1])

        code = lookup.get((dx, dy), 0)
        chain_code.append(code)

    return chain_code


def get_perimeter(contour):
    perimeter = 0
    for i in range(len(contour)):
        p1 = contour[i]
        p2 = contour[(i + 1) % len(contour)]
        perimeter += np.linalg.norm(p1 - p2)
    return perimeter

def get_area(contour):
    x = contour[:, 0]
    y = contour[:, 1]

    return 0.5 * np.abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))