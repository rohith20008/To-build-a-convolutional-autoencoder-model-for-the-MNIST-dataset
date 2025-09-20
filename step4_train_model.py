import os
import tensorflow as tf
from tensorflow.keras import callbacks
import numpy as np

# Load MNIST again and preprocess (same as Step 2)
(train_x, _), (test_x, _) = tf.keras.datasets.mnist.load_data()
train_x = (train_x.astype("float32") / 255.0)[..., np.newaxis]
test_x  = (test_x.astype("float32")  / 255.0)[..., np.newaxis]

val_split = 0.1
num_val = int(len(train_x) * val_split)
x_val = train_x[:num_val]
x_train = train_x[num_val:]

# Build model again (same as Step 3)
LATENT_CHANNELS = 128
inputs = tf.keras.Input(shape=(28, 28, 1))
x = tf.keras.layers.Conv2D(32, 3, activation="relu", padding="same")(inputs)
x = tf.keras.layers.MaxPooling2D(2, padding="same")(x)
x = tf.keras.layers.Conv2D(64, 3, activation="relu", padding="same")(x)
x = tf.keras.layers.MaxPooling2D(2, padding="same")(x)
x = tf.keras.layers.Conv2D(LATENT_CHANNELS, 3, activation="relu", padding="same")(x)
encoded = x

x = tf.keras.layers.Conv2DTranspose(64, 3, strides=2, activation="relu", padding="same")(encoded)
x = tf.keras.layers.Conv2DTranspose(32, 3, strides=2, activation="relu", padding="same")(x)
outputs = tf.keras.layers.Conv2D(1, 3, activation="sigmoid", padding="same")(x)

autoencoder = tf.keras.Model(inputs, outputs, name="mnist_conv_autoencoder")
autoencoder.compile(optimizer="adam", loss="binary_crossentropy", metrics=["mse"])

# Early stopping
early_stop = callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)

# Train model
history = autoencoder.fit(
    x_train, x_train, 
    epochs=15,
    batch_size=128,
    validation_data=(x_val, x_val),
    callbacks=[early_stop],
    verbose=2
)

# Save model
os.makedirs("outputs", exist_ok=True)
autoencoder.save("outputs/mnist_conv_autoencoder.keras")

print("Model saved to outputs/mnist_conv_autoencoder.keras")
