import cv2
from pathlib import Path
import numpy as np



def get_image_energy(image_path):
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f'Could not load image at {image_path}')
    
    gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray_img = cv2.GaussianBlur(gray_img, (15, 15), 0)

    # 1. Compute gradients in x and y
    sobelx = cv2.Sobel(gray_img, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray_img, cv2.CV_64F, 0, 1, ksize=3)
    mag_sq = sobelx**2 + sobely**2

    energy = -mag_sq

    e_min = np.min(energy)
    e_max = np.max(energy)

    if e_max - e_min == 0:
        return np.zeros_like(energy)
    
    energy_normalized = (energy - e_min) / (e_max - e_min)
    
    return energy_normalized


# basedir = Path(__file__).resolve().parent

# image_path = basedir / 'image.png'


# import matplotlib.pyplot as plt

# def visualize_energy(image_path):
#     # Get the normalized energy map from your previous function
#     energy_map = get_image_energy(image_path)
    
#     # Create the figure
#     plt.figure(figsize=(10, 5))
    
#     # Plot 1: Original Image
#     plt.subplot(1, 2, 1)
#     original = cv2.imread(str(image_path))
#     plt.imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
#     plt.title("Original Image")
#     plt.axis("off")
    
#     # Plot 2: Energy Map
#     plt.subplot(1, 2, 2)
#     # Using 'magma' colormap: Darker colors = Lower values (Edges)
#     im = plt.imshow(energy_map, cmap='magma')
#     plt.title("Energy Map (Edges = Valleys)")
#     plt.axis("off")
    
#     # Add a colorbar to see the 0 to 1 scale
#     plt.colorbar(im, fraction=0.046, pad=0.04)
    
#     plt.tight_layout()
#     plt.show()

# visualize_energy(image_path)
