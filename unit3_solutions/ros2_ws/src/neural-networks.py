import tensorflow as tf
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input, Flatten, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.utils import plot_model
import matplotlib.pyplot as plt
import numpy as np
import random
import tkinter as tk
from tkinter import *

# Load the dataset
(X_train, y_train), (X_test, y_test) = mnist.load_data()

# Normalize the data (scale pixel values to 0-1)
X_train, X_test = X_train / 255.0, X_test / 255.0

# Build a neural network model with additional improvements
# Model definition
model = Sequential([
    Input(shape=(28, 28)),                                # Define the input shape for the model
    Flatten(),                                            # Flatten the 28x28 image to a 1D vector
    Dense(128, activation='relu'),                        # First hidden layer with 128 units and ReLU activation
    BatchNormalization(),                                 # Normalize activations to stabilize learning
    Dropout(0.3),                                         # Dropout layer to reduce overfitting
    Dense(64, activation='relu'),                         # Additional hidden layer with 64 units
    BatchNormalization(),                                 # Normalize activations to stabilize learning
    Dropout(0.3),                                         # Dropout layer to reduce overfitting
    Dense(10, activation='softmax')                       # Output layer with 10 units (one for each class) and softmax activation
])
# Compile the model with optimizer, loss function, and metrics
model.compile(optimizer='adam',                              # Adam optimizer
              loss='sparse_categorical_crossentropy',         # Loss function for multi-class classification
              metrics=['accuracy'])                          # Metric to monitor accuracy

# Set up callbacks
callbacks = [
    EarlyStopping(patience=3, monitor='val_loss', restore_best_weights=True),  # Stop training if val_loss doesn't improve after 3 epochs
    ModelCheckpoint('best_model.keras', save_best_only=True, monitor='val_loss')  # Save the best model during training
]

# Train the model with validation split and early stopping
model.fit(X_train, y_train, epochs=20, batch_size=64, 
          validation_split=0.2, callbacks=callbacks, verbose=2)  # Validation split of 20% of training data

# Evaluate the model on the test set
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=2)
print(f"Test accuracy: {test_acc:.2f}")

# Save the final model after training (optional, as ModelCheckpoint already saves the best one)
model.save('final_model.keras')

# Visualize the model architecture
plot_model(model, to_file='model_architecture.png', show_shapes=True, show_layer_names=True)

# Display the image for students
img = plt.imread('model_architecture.png')
plt.figure(figsize=(10, 10))
plt.imshow(img)
plt.axis('off')  # Hide the axes
plt.show()



def visualize_prediction(index=None):
    # Choose a random index from the test set if not provided
    if index is None:
        index = random.randint(0, X_test.shape[0] - 1)
    
    # Get the image and the actual label
    img = X_test[index]
    actual_label = y_test[index]
    
    # Predict the digit using the model
    prediction = model.predict(np.expand_dims(img, axis=0))
    predicted_label = np.argmax(prediction)

    # Display the image
    plt.figure(figsize=(4, 4))
    plt.imshow(img, cmap='gray')
    plt.title(f"Actual: {actual_label}, Predicted: {predicted_label}")
    plt.axis('off')
    plt.show()

# Visualize a random prediction
visualize_prediction()