import numpy as np

def conv(img, kernel):
    kh, kw = kernel.shape
    padded = np.pad(img, ((kh // 2, kh // 2), (kw // 2, kw // 2)), mode="reflect")
    windows = np.lib.stride_tricks.sliding_window_view(padded, window_shape=(kh, kw))
    return np.einsum("ijkl,kl->ij", windows, kernel)

def gaussian_kernel(size=5, sigma=1.0):
    ax = np.arange(-(size // 2), size // 2 + 1)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2.0 *sigma**2))
    return kernel / np.sum(kernel)

def harris(img, k=0.04, threshold=1e-5):
    # Compute gradients
    Ix = conv(img, np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]]))
    Iy = conv(img, np.array([[1, 1, 1], [0, 0, 0], [-1, -1, -1]]))

    # Compute products of derivatives
    Ixx = Ix * Ix
    Ixy = Ix * Iy
    Iyy = Iy * Iy

    # Apply Gaussian filter 
    Sxx = conv(Ixx, gaussian_kernel())
    Sxy = conv(Ixy, gaussian_kernel())
    Syy = conv(Iyy, gaussian_kernel())

    # Harris response
    detM = (Sxx * Syy) - (Sxy ** 2)
    traceM = Sxx + Syy
    R = detM - k * (traceM ** 2)

    # non maximum supression
    R_padded = np.pad(R, 1, mode='constant', constant_values=-np.inf)
    local_max = np.lib.stride_tricks.sliding_window_view(R_padded, (3, 3)).max(axis=(-2, -1))

    # Thresholding
    corners = (R== local_max) & (R > threshold * R.max())
    return np.argwhere(corners)

from PIL import Image
image = Image.open("spiderman.jpg").convert("L")
corners = harris(np.array(image, dtype=np.float64))
print(len(corners))

import matplotlib.pyplot as plt
plt.figure(figsize=(10, 8))
plt.imshow(image, cmap="gray")
plt.scatter(corners[:, 1], corners[:, 0], c="red", s=15, marker="x")
plt.axis("off")
plt.tight_layout()
plt.show()