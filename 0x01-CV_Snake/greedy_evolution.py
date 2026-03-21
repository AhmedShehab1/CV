import numpy as np
from internal_energy import get_curvature_energy, get_continuity_energy


def evolve_snake(contour, image_energy_map, alpha, beta, gamma, iterations):
    """
    Evolves the snake contour by minimizing internal and external energies
    """
    contour = np.array(contour, dtype=np.int32)
    h, w = image_energy_map.shape
    num_points = len(contour)

    for _ in range(iterations):
        dists = []

        for i in range(num_points):
            p1 = contour[i]
            p2 = contour[(i + 1) % num_points]
            dists.append(np.linalg.norm(p1 - p2))
        
        avg_dist = np.mean(dists)

        new_contour = np.copy(contour)

        for i in range(num_points):
            prev_pt = new_contour[(i - 1) % num_points]
            curr_pt = new_contour[(i) % num_points]
            next_pt = new_contour[(i + 1) % num_points]

            min_energy = float('inf')
            best_pixel = curr_pt

            for dx in [-1, 0, 1]:
                for dy in [-1, 0, 1]:
                    # Contour points are represented as (x, y)
                    neighbor = curr_pt + np.array([dx, dy])

                    if 0 <= neighbor[0] < w and 0 <= neighbor[1] < h:

                        e_cont = get_continuity_energy(neighbor, next_pt, avg_dist)
                        e_curv = get_curvature_energy(prev_pt, neighbor, next_pt)
                        e_img = image_energy_map[neighbor[1], neighbor[0]]

                        total_energy = (alpha * e_cont) + (beta * e_curv) + (gamma * e_img)

                        if total_energy < min_energy:
                            min_energy = total_energy
                            best_pixel = neighbor

            new_contour[i] = best_pixel
        contour = new_contour

    return contour
