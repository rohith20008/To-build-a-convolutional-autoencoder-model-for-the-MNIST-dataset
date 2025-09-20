import matplotlib.pyplot as plt
import tensorflow as tf
import numpy as np
import os

# Load test set
(_, _), (test_x, _) = tf.keras.datasets.mnist.load_data()
test_x = (test_x.astype("float32") / 255.0)[..., np.newaxis]

# Load trained model
model = tf.keras.models.load_model("outputs/mnist_conv_autoencoder.keras")

# Reconstruct first 10 test images
n = 10
samples = test_x[:n]
recons = model.predict(samples, verbose=0)

# Plot originals (top row) vs reconstructions (bottom row)
plt.figure(figsize=(n, 2))
for i in range(n):
    # Original
    ax = plt.subplot(2, n, i + 1)
    plt.imshow(samples[i].squeeze(), cmap="gray")
    plt.axis("off")
    if i == 0:
        ax.set_title("Original")

    # Reconstructed
    ax = plt.subplot(2, n, i + 1 + n)
    plt.imshow(recons[i].squeeze(), cmap="gray")
    plt.axis("off")
    if i == 0:
        ax.set_title("Reconstructed")

plt.tight_layout()
os.makedirs("outputs", exist_ok=True)
plt.savefig("outputs/reconstructions.png", dpi=150)
print("Saved outputs/reconstructions.png")
