############
#
# Regularized Deep Autoencoder 
# (with L2 weight decay)
#
############

### Import libraries
import tensorflow as tf
from tensorflow import keras
from keras import layers, regularizers
import matplotlib.pyplot as plt
import numpy as np

### Load MNIST dataset
(x_train, _), (x_test, _) = keras.datasets.mnist.load_data()

# Normalize pixel values to range 0–1
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Flatten images from 28x28 → 784 pixels
x_train = x_train.reshape((-1, 784))
x_test = x_test.reshape((-1, 784))

### Hyperparameters
input_dim = 784          # 28x28 images
encoding_dim1 = 512       # first hidden layer
encoding_dim2 = 256       # second hidden layer (bottleneck)
encoding_dim3 = 128       # third hidden layer (optional smaller bottleneck)
reg_factor = 1e-4        # L2 regularization factor

### Encoder
input_img = keras.Input(shape=(input_dim,))

# First hidden layer with L2 regularization
encoded = layers.Dense(
    encoding_dim1, 
    activation="relu",
    kernel_regularizer=regularizers.l2(reg_factor)
)(input_img)

# Second hidden layer
encoded = layers.Dense(
    encoding_dim2, 
    activation="relu",
    kernel_regularizer=regularizers.l2(reg_factor)
)(encoded)

# Third hidden layer (bottleneck)
encoded = layers.Dense(
    encoding_dim3, 
    activation="relu",
    kernel_regularizer=regularizers.l2(reg_factor)
)(encoded)

### Decoder
# Mirror the encoder architecture
decoded = layers.Dense(
    encoding_dim2, 
    activation="relu",
    kernel_regularizer=regularizers.l2(reg_factor)
)(encoded)

decoded = layers.Dense(
    encoding_dim1, 
    activation="relu",
    kernel_regularizer=regularizers.l2(reg_factor)
)(decoded)

# Output layer reconstructs original 784-pixel image
decoded = layers.Dense(
    input_dim, 
    activation="sigmoid",
    kernel_regularizer=regularizers.l2(reg_factor)
)(decoded)

### Autoencoder model
autoencoder = keras.Model(inputs=input_img, outputs=decoded)

### Compile model
# optimizer=adam → standard choice for training deep networks
# loss=binary_crossentropy → works well for normalized pixel values
autoencoder.compile(optimizer="adam", loss="binary_crossentropy")

### Train model
history = autoencoder.fit(
    x_train, x_train,             # input = output for autoencoder
    epochs=20,
    batch_size=256,
    shuffle=True,
    validation_data=(x_test, x_test)
)

### Reconstruct test images
decoded_imgs = autoencoder.predict(x_test)

### Plot original vs reconstructed images
n = 10  # number of images to display
plt.figure(figsize=(20,4))
for i in range(n):
    # Original image
    ax = plt.subplot(2, n, i+1)
    plt.imshow(x_test[i].reshape(28,28), cmap="gray")
    plt.axis("off")

    # Reconstructed image
    ax = plt.subplot(2, n, i+n+1)
    plt.imshow(decoded_imgs[i].reshape(28,28), cmap="gray")
    plt.axis("off")

plt.show()