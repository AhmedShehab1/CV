import cv2
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from image_energy import  get_image_energy
from initialization import initialize_circular_contour
from metrics import get_area, get_chain_code, get_perimeter
from greedy_evolution import evolve_snake


basedir = Path(__file__).resolve().parent



def main():
    image_path = basedir / "fish.png"
    alpha, beta, gamma = 0.01, 1.0, 5.0
    num_iter = 100
    num_points = 60
    
    energy_map = get_image_energy(image_path)
    orig_img = cv2.imread(image_path)
    img_rgb = cv2.cvtColor(orig_img, cv2.COLOR_BGR2RGB)

    h, w = energy_map.shape
    center = (w // 2, h // 2)
    initial_snake = initialize_circular_contour(center, radius=80, num_points=num_points)
    final_snake = evolve_snake(initial_snake, energy_map, alpha, beta, gamma, num_iter)

    area = get_area(final_snake)
    perimeter = get_perimeter(final_snake)
    chain = get_chain_code(final_snake)


    print(f"--- Results for {image_path} ---")
    print(f"Area: {area:.2f}")
    print(f"Perimeter: {perimeter:.2f}")
    print(f"Chain Code (first 10): {chain[:10]}...")

    plt.figure(figsize=(8, 8))
    plt.imshow(img_rgb)

    initial_closed = np.vstack([initial_snake, initial_snake[0]])
    plt.plot(initial_closed[:, 0], initial_closed[:, 1], '--b', label='Initial')

    final_closed = np.vstack([final_snake, final_snake[0]])
    plt.plot(final_closed[:, 0], final_closed[:, 1], '-r', linewidth=2, label='Final Snake')

    plt.title(f"Snake Evolution: {image_path}")
    plt.legend()
    plt.axis('off')
    plt.show()
    
if __name__ == "__main__":
    main()
