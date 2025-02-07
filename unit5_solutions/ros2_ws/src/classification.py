###################################################################################################################
# Import necessary libraries
###################################################################################################################

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
import matplotlib.image as mpimg

###################################################################################################################
## Load and prepare the dataset ##
###################################################################################################################

wine = load_wine()
X = wine.data
y = wine.target

# Select only 2 features for visualization
X_reduced = X[:, [0, 1]]  # e.g., using 'alcohol' and 'malic_acid'

# Feature names for labeling
feature_1_name = wine.feature_names[0]  # 'alcohol'
feature_2_name = wine.feature_names[1]  # 'malic_acid'

###################################################################################################################
## Split the dataset into training and test sets ##
###################################################################################################################

X_train_red, X_test_red, y_train, y_test = train_test_split(X_reduced, y, test_size=0.3, random_state=42)

###################################################################################################################
## Train the Logistic Regression model ##
###################################################################################################################

model = LogisticRegression(max_iter=3850)
model.fit(X_train_red, y_train)

###################################################################################################################
## Make predictions on the test set ##
###################################################################################################################

y_pred_red = model.predict(X_test_red)

###################################################################################################################
## Evaluate the model using common metrics ##
###################################################################################################################

accuracy_red = accuracy_score(y_test, y_pred_red)
precision_red = precision_score(y_test, y_pred_red, average='macro')
recall_red = recall_score(y_test, y_pred_red, average='macro')
f1_red = f1_score(y_test, y_pred_red, average='macro')
conf_matrix_red = confusion_matrix(y_test, y_pred_red)

print(f'Accuracy: {accuracy_red:.2f}')
print(f'Precision: {precision_red:.2f}')
print(f'Recall: {recall_red:.2f}')
print(f'F1 Score: {f1_red:.2f}')
print('Confusion Matrix:')
print(conf_matrix_red)

###################################################################################################################
## Function to Plot Decision Boundary with Images and Annotations ##
###################################################################################################################

def plot_decision_boundary_with_images(X, y, model, title, xlabel, ylabel, img_paths):
    h = .02  # step size in the mesh
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))

    # Create figure and axis
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Plot decision boundary
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    ax.contourf(xx, yy, Z, alpha=0.8)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    # Re-plot the test data points to make the decision boundary clearer
    ax.scatter(X[:, 0], X[:, 1], c=y, edgecolors='k', marker='o', s=10, alpha=0.2)

    # Load the images for each class
    img_class_0 = mpimg.imread(img_paths[0])
    img_class_1 = mpimg.imread(img_paths[1])
    img_class_2 = mpimg.imread(img_paths[2])

    # Calculate zoom level based on figure DPI
    zoom_level = 1.0 * fig.get_dpi() / 100  # Adjust zoom dynamically based on DPI

    # Create OffsetImages for each class with dynamic zoom
    img_offset_0 = OffsetImage(img_class_0, zoom=zoom_level)
    img_offset_1 = OffsetImage(img_class_1, zoom=zoom_level)
    img_offset_2 = OffsetImage(img_class_2, zoom=zoom_level)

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
        if y_pred_red[i] == y[i]:
            annotation = "OK"
            color = "green"
            # Annotate with "OK" or "WRONG" next to the image
            ax.text(X[i, 0] - 0.05, X[i, 1] + 0.3, annotation, color=color, fontsize=fontsize + 2, weight='bold')
        else:
            annotation = "WRONG"
            color = "red"
            # Annotate with "OK" or "WRONG" next to the image
            ax.text(X[i, 0] - 0.1, X[i, 1] + 0.3, annotation, color=color, fontsize=fontsize, weight='bold')

    plt.show()

###################################################################################################################
## Image Paths ##
###################################################################################################################

# Define the image paths for each wine class
img_paths = {
    0: './images/wine_1.png',
    1: './images/wine_2.png',
    2: './images/wine_3.png'
}

###################################################################################################################
## Plot the Decision Boundary with Images and Annotations ##
###################################################################################################################

plot_decision_boundary_with_images(X_test_red, y_test, model, "Logistic Regression Decision Boundary with Images",
                                   feature_1_name, feature_2_name, img_paths)