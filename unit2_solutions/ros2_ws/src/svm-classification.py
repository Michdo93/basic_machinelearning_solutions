###################################################################################################################
# Import necessary libraries
###################################################################################################################

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
import matplotlib.image as mpimg

###################################################################################################################
## Load and prepare the dataset ##
###################################################################################################################

iris = load_iris()
X = iris.data[:, :2]  # Use only 2 features for visualization (sepal length and sepal width)
y = iris.target

# Feature scaling for better convergence
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

###################################################################################################################
## Split the dataset into training and test sets ##
###################################################################################################################

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42)

###################################################################################################################
## Train a Support Vector Classifier with linear and RBF kernels ##
###################################################################################################################

linear_svm = SVC(kernel='linear')  # Linear kernel
linear_svm.fit(X_train, y_train)

rbf_svm = SVC(kernel='rbf', gamma='scale')  # RBF kernel with automatic gamma scaling
rbf_svm.fit(X_train, y_train)

###################################################################################################################
## Evaluate both SVM models ##
###################################################################################################################

linear_predictions = linear_svm.predict(X_test)
rbf_predictions = rbf_svm.predict(X_test)

print('Linear SVM Classification Report:')
print(classification_report(y_test, linear_predictions))

print('RBF SVM Classification Report:')
print(classification_report(y_test, rbf_predictions))

###################################################################################################################
## Function to plot decision boundaries for visualization with images and annotations ##
###################################################################################################################

def plot_decision_boundary_with_images(model, X, y, y_pred, title, img_paths):
    h = .02  # Step size in the mesh
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))

    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Plot decision boundary
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])  # Predict class labels for each point in the grid
    Z = Z.reshape(xx.shape)
    ax.contourf(xx, yy, Z, alpha=0.8)

    # Load images for each class
    img_setosa = mpimg.imread(img_paths[0])
    img_versicolor = mpimg.imread(img_paths[1])
    img_virginica = mpimg.imread(img_paths[2])

    # Calculate zoom level based on figure DPI
    zoom_level = 1.0 * fig.get_dpi() / 100  # Adjust zoom dynamically based on DPI

    # Create OffsetImages for each class
    img_offset_0 = OffsetImage(img_setosa, zoom=zoom_level)
    img_offset_1 = OffsetImage(img_versicolor, zoom=zoom_level)
    img_offset_2 = OffsetImage(img_virginica, zoom=zoom_level)

    # Plot each data point as an image using AnnotationBbox
    for i in range(len(X)):
        # Dynamic font size based on figure DPI
        fontsize = 4 * fig.get_dpi() / 50

        # Determine the image based on the true label
        if y[i] == 0:
            img_box = AnnotationBbox(img_offset_0, (X[i, 0], X[i, 1]), frameon=False)
        elif y[i] == 1:
            img_box = AnnotationBbox(img_offset_1, (X[i, 0], X[i, 1]), frameon=False)
        else:
            img_box = AnnotationBbox(img_offset_2, (X[i, 0], X[i, 1]), frameon=False)
        
        ax.add_artist(img_box)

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
            ax.text(X[i, 0] - 0.15, X[i, 1] + 0.3, annotation, color=color, fontsize=fontsize, weight='bold')


    ax.set_xlabel('Sepal length')
    ax.set_ylabel('Sepal width')
    ax.set_title(title)
    plt.show()

###################################################################################################################
## Image Paths ##
###################################################################################################################

# Define the image paths for each iris class (replace with actual paths to your images)
img_paths = {
    0: './images/iris_setosa.png',      # Path to Iris setosa image
    1: './images/iris_versicolor.png',  # Path to Iris versicolor image
    2: './images/iris_virginica.png'    # Path to Iris virginica image
}

###################################################################################################################
## Plot decision boundaries for both linear and RBF SVM models with images ##
###################################################################################################################

# Plot decision boundary for linear SVM with predictions
plot_decision_boundary_with_images(linear_svm, X_train, y_train, linear_svm.predict(X_train), 
                                   'Linear SVM Decision Boundary', img_paths)

# Plot decision boundary for RBF SVM with predictions
plot_decision_boundary_with_images(rbf_svm, X_train, y_train, rbf_svm.predict(X_train), 
                                   'RBF SVM Decision Boundary', img_paths)
