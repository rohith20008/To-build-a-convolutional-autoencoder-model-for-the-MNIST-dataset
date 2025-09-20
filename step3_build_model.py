from tensorflow.keras import layers, Model, Input

LATENT_CHANNELS = 128  # depth at bottleneck

# Encoder
inputs = Input(shape=(28, 28, 1))
x = layers.Conv2D(32, 3, activation="relu", padding="same")(inputs)  # -> 28x28x32
x = layers.MaxPooling2D(2, padding="same")(x)  # -> 14x14x32
x = layers.Conv2D(64, 3, activation="relu", padding="same")(x)  # -> 14x14x64
x = layers.MaxPooling2D(2, padding="same")(x)  # -> 7x7x64
x = layers.Conv2D(LATENT_CHANNELS, 3, activation="relu", padding="same")(x)  # -> 7x7x128
encoded = x

# Decoder
x = layers.Conv2DTranspose(64, 3, strides=2, activation="relu", padding="same")(encoded)  # -> 14x14x64
x = layers.Conv2DTranspose(32, 3, strides=2, activation="relu", padding="same")(x)  # -> 28x28x32
outputs = layers.Conv2D(1, 3, activation="sigmoid", padding="same")(x)  # -> 28x28x1

autoencoder = Model(inputs, outputs, name="mnist_conv_autoencoder")
autoencoder.compile(optimizer="adam", loss="binary_crossentropy", metrics=["mse"])
autoencoder.summary()
