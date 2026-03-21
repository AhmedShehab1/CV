import cv2
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# Import your functions (assuming they are in the same folder or file)
from image_energy import get_image_energy
from initialization import initialize_contour_from_image
from greedy_evolution import evolve_snake
from metrics import get_area, get_perimeter, get_chain_code

basedir = Path(__file__).resolve().parent

def main():
    # 1. Setup Parameters
    image_path = basedir / 'fish.png'  # or 'apple.png', 'phantom.png'
    alpha, beta, gamma = 1.0, 1.0, 1.2  # Balanced defaults with local normalization
    num_iterations = 100
    num_points = 60
    
    # 2. Image Processing & Energy Map
    energy_map = get_image_energy(image_path)
    original_img = cv2.imread(image_path)
    img_rgb = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)
    
    # 3. Initialization
    initial_snake = initialize_contour_from_image(original_img, num_points=num_points)
    
    # 4. Evolution
    final_snake = evolve_snake(initial_snake, energy_map, alpha, beta, gamma, num_iterations)
    
    # 5. Calculate Metrics
    area = get_area(final_snake)
    perimeter = get_perimeter(final_snake)
    chain = get_chain_code(final_snake)
    
    print(f"--- Results for {image_path} ---")
    print(f"Area: {area:.2f}")
    print(f"Perimeter: {perimeter:.2f}")
    print(f"Chain Code (first 10): {chain[:10]}...")

    # 6. Visualization
    plt.figure(figsize=(8, 8))
    plt.imshow(img_rgb)
    
    # Draw initial snake (dashed blue)
    initial_closed = np.vstack([initial_snake, initial_snake[0]])
    plt.plot(initial_closed[:, 0], initial_closed[:, 1], '--b', label='Initial')
    
    # Draw final snake (solid red)
    final_closed = np.vstack([final_snake, final_snake[0]])
    plt.plot(final_closed[:, 0], final_closed[:, 1], '-r', linewidth=2, label='Final Snake')
    
    plt.title(f"Snake Evolution: {image_path}")
    plt.legend()
    plt.axis('off')
    plt.show()

if __name__ == "__main__":
    main()
