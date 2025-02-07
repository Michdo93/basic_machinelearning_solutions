import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
import matplotlib.image as mpimg
#
# Load the Wine dataset
wine = load_wine()
X, y = wine.data[:, :2], wine.target  # Only use the first two features for visualization purposes
#
# Simplify to a binary classification problem (class 0 and class 1)
X, y = X[y != 2], y[y != 2]
#
# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
#
# Standardize the features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
#
# Create and train an MLP model with one hidden layer of 10 neurons
mlp = MLPClassifier(hidden_layer_sizes=(10,), max_iter=1000, random_state=42)
mlp.fit(X_train, y_train)
#
# Make predictions and evaluate the model
y_pred_mlp = mlp.predict(X_test)
accuracy = accuracy_score(y_test, y_pred_mlp)
print(f'MLP Accuracy: {accuracy:.2f}')
#
# Additional metrics
precision = precision_score(y_test, y_pred_mlp)
recall = recall_score(y_test, y_pred_mlp)
f1 = f1_score(y_test, y_pred_mlp)
conf_matrix = confusion_matrix(y_test, y_pred_mlp)
#
print(f'Precision: {precision:.2f}')
print(f'Recall: {recall:.2f}')
print(f'F1 Score: {f1:.2f}')
print('Confusion Matrix:')
print(conf_matrix)
#
# Function to plot the decision boundary with wine images as markers
def plot_decision_boundary_with_images(X, y, y_pred, model, title, img_paths):
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02),
                         np.arange(y_min, y_max, 0.02))
#
    # Create figure and axis
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Plot decision boundary
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    ax.contourf(xx, yy, Z, alpha=0.8)
    ax.set_xlabel('Feature 1')
    ax.set_ylabel('Feature 2')
    ax.set_title(title)
#
    # Load images for each wine class
    img_class_0 = mpimg.imread(img_paths[0])
    img_class_1 = mpimg.imread(img_paths[1])
#
    # Calculate zoom level based on figure DPI
    zoom_level = 1.0 * fig.get_dpi() / 100  # Adjust zoom dynamically based on DPI
#
    # Create OffsetImages for each class
    img_offset_0 = OffsetImage(img_class_0, zoom=zoom_level)  # Adjust zoom as needed
    img_offset_1 = OffsetImage(img_class_1, zoom=zoom_level)
#
    # Plot each data point as an image using AnnotationBbox
    for i in range(len(X)):
        # Dynamic font size based on figure DPI
        fontsize = 4 * fig.get_dpi() / 50
        # Determine the image based on the true label
        if y[i] == 0:
            img_box = AnnotationBbox(img_offset_0, (X[i, 0], X[i, 1]), frameon=False)
        else:
            img_box = AnnotationBbox(img_offset_1, (X[i, 0], X[i, 1]), frameon=False)
        
        ax.add_artist(img_box)
#
        # Check if the prediction is correct or wrong
        if y_pred[i] == y[i]:
            annotation = "OK"
            color = "green"
            # Annotate with "OK" or "WRONG" next to the image
            ax.text(X[i, 0] - 0.05, X[i, 1] + 0.3, annotation, color=color, fontsize=fontsize + 2, weight='bold')
        else:
            annotation = "WRONG"
            color = "red"
            # Annotate with "OK" or "WRONG" next to the image
            ax.text(X[i, 0] - 0.1, X[i, 1] + 0.3, annotation, color=color, fontsize=fontsize, weight='bold')
#
    plt.show()
#
# Define the image paths for each wine class (update these paths to match your actual image locations)
img_paths = {
    0: './images/wine_1.png',  # Replace with the actual path to class 0 image
    1: './images/wine_2.png'   # Replace with the actual path to class 1 image
}
#
# Plot the decision boundary with images and annotations
plot_decision_boundary_with_images(X_test, y_test, y_pred_mlp, mlp, "MLP Decision Boundary with Images", img_paths)
