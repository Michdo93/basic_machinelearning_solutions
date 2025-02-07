###################################################################################################################
# Import necessary libraries
###################################################################################################################

import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from mpl_toolkits.mplot3d import Axes3D  # For 3D plotting

###################################################################################################################
## Generate a synthetic 3D dataset ##
###################################################################################################################

np.random.seed(42)  # Set seed for reproducibility
X_3d = np.random.rand(100, 3)  # Generate 100 random points in 3D space

###################################################################################################################
## Visualize the 3D dataset before projection ##
###################################################################################################################

fig = plt.figure(figsize=(8, 6))  # Create a figure with custom size
ax = fig.add_subplot(111, projection='3d')  # Add a 3D subplot for 3D scatter plot
ax.scatter(X_3d[:, 0], X_3d[:, 1], X_3d[:, 2], c='b', marker='o')  # Plot the 3D points
ax.set_title('Original 3D Dataset')  # Title of the plot
ax.set_xlabel('X1')  # Label for the X-axis
ax.set_ylabel('X2')  # Label for the Y-axis
ax.set_zlabel('X3')  # Label for the Z-axis
plt.show()  # Show the 3D plot

###################################################################################################################
## Apply PCA to reduce from 3D to 2D ##
###################################################################################################################

pca = PCA(n_components=2)  # Initialize PCA to reduce to 2 dimensions
X_2d = pca.fit_transform(X_3d)  # Apply PCA to project 3D data into 2D

###################################################################################################################
## Visualize the 2D projection of the dataset ##
###################################################################################################################

plt.figure(figsize=(8, 6))  # Create a figure with custom size
plt.scatter(X_2d[:, 0], X_2d[:, 1], c='r', marker='o')  # Plot the 2D points
plt.title('2D Projection of 3D Dataset')  # Title of the plot
plt.xlabel('PCA Component 1')  # Label for the X-axis (1st principal component)
plt.ylabel('PCA Component 2')  # Label for the Y-axis (2nd principal component)
plt.show()  # Show the 2D plot