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

            neighbors_data = []

            for dx in [-1, 0, 1]:
                for dy in [-1, 0, 1]:
                    # Contour points are represented as (x, y)
                    neighbor = curr_pt + np.array([dx, dy])

                    if 0 <= neighbor[0] < w and 0 <= neighbor[1] < h:
                        e_cont = get_continuity_energy(neighbor, next_pt, avg_dist)
                        e_curv = get_curvature_energy(prev_pt, neighbor, next_pt)
                        e_img = image_energy_map[neighbor[1], neighbor[0]]

                        neighbors_data.append({
                            "pt": neighbor,
                            "cont": e_cont,
                            "curv": e_curv,
                            "img": e_img,
                        })

            if not neighbors_data:
                new_contour[i] = curr_pt
                continue

            min_cont = min(d["cont"] for d in neighbors_data)
            max_cont = max(d["cont"] for d in neighbors_data)
            min_curv = min(d["curv"] for d in neighbors_data)
            max_curv = max(d["curv"] for d in neighbors_data)
            min_img = min(d["img"] for d in neighbors_data)
            max_img = max(d["img"] for d in neighbors_data)

            eps = 1e-5
            min_total_energy = float('inf')
            best_pixel = curr_pt

            for d in neighbors_data:
                norm_cont = (d["cont"] - min_cont) / (max_cont - min_cont + eps)
                norm_curv = (d["curv"] - min_curv) / (max_curv - min_curv + eps)
                norm_img = (d["img"] - min_img) / (max_img - min_img + eps)

                total_energy = (alpha * norm_cont) + (beta * norm_curv) + (gamma * norm_img)

                if total_energy < min_total_energy:
                    min_total_energy = total_energy
                    best_pixel = d["pt"]

            new_contour[i] = best_pixel
        contour = new_contour

    return contour
