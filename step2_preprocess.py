import numpy as np
import tensorflow as tf

# 1) Load MNIST (downloads automatically if needed)
(train_x, _), (test_x, _) = tf.keras.datasets.mnist.load_data()
print("raw shapes:", train_x.shape, test_x.shape)  # expect (60000, 28, 28), (10000, 28, 28)

# 2) Convert to float32 and scale to [0,1]
train_x = train_x.astype("float32") / 255.0
test_x  = test_x.astype("float32")  / 255.0

# 3) Add channel dimension for Conv2D: (N, 28, 28) -> (N, 28, 28, 1)
train_x = train_x[..., np.newaxis]
test_x  = test_x[..., np.newaxis]
print("after add channel:", train_x.shape, test_x.shape)  # expect (60000, 28, 28, 1)

# 4) Create validation set (10% of training)
val_split = 0.1
num_val = int(len(train_x) * val_split)
x_val = train_x[:num_val]
x_train = train_x[num_val:]
print("train/val/test shapes:", x_train.shape, x_val.shape, test_x.shape)
