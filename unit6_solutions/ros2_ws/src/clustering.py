###################################################################################################################
# Import necessary libraries from scikit-learn and other tools
###################################################################################################################

# Import the necessary libraries for clustering, dimensionality reduction, and plotting
from sklearn.datasets import load_digits  # Load a dataset of handwritten digits
from sklearn.cluster import KMeans  # Perform K-Means clustering
from sklearn.decomposition import PCA  # Reduce data dimensionality with Principal Component Analysis (PCA)
import matplotlib.pyplot as plt  # Plotting library
import seaborn as sns  # Statistical data visualization library
from matplotlib.offsetbox import AnnotationBbox, OffsetImage  # Used to place images on specific coordinates
import matplotlib.patches as mpatches  # Used to draw custom shapes, like circles, on plots

###################################################################################################################
## Load and prepare the dataset ##
###################################################################################################################

# Load the digits dataset (contains 8x8 images of digits 0-9) 
digits = load_digits()
X = digits.data  # Extract the feature data (each image is flattened to a vector of 64 features, representing 8x8 pixels)

###################################################################################################################
## Perform PCA to reduce dimensionality to 2 components for better visualization ##
###################################################################################################################

# Perform PCA to reduce the data to 2 components (for easy 2D visualization)
pca = PCA(n_components=2)  # Set up PCA to reduce data to 2 dimensions
X_pca = pca.fit_transform(X)  # Apply PCA transformation to reduce dimensionality

###################################################################################################################
## Perform K-Means clustering ##
###################################################################################################################

# Use K-Means clustering to find patterns in the data, setting 10 clusters for the digits 0-9
kmeans = KMeans(n_clusters=10, random_state=42)  # Initialize K-Means with 10 clusters and a fixed random state for reproducibility
clusters = kmeans.fit_predict(X)  # Fit K-Means to the data and get cluster labels for each sample

###################################################################################################################
## Plot the clusters in the reduced 2D space (PCA components) ##
###################################################################################################################

# Create a figure and axis for the scatter plot
fig, ax = plt.subplots(figsize=(10, 8))  # Set up a figure with a specified size (10x8 inches)
# Plot the PCA-reduced data points, coloring them by their cluster labels
scatter = sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=clusters, palette='tab10', legend=False, ax=ax)
plt.title('K-Means Clustering of Digits Dataset (PCA-reduced)')  # Add a title to the plot
plt.xlabel('PCA Component 1')  # Label the x-axis
plt.ylabel('PCA Component 2')  # Label the y-axis

###################################################################################################################
## Overlay cluster center images at cluster centroids in the PCA space ##
###################################################################################################################

# Get the cluster centers in the original high-dimensional space and transform them to PCA space
centroids_original_space = kmeans.cluster_centers_  # Access the K-Means cluster centers in the original 64-dimensional space
centroids_pca_space = pca.transform(centroids_original_space)  # Project the cluster centers onto the 2D PCA space

# Reshape the cluster centers to 8x8 images (as they represent digit-like patterns)
centroids_images = centroids_original_space.reshape(10, 8, 8)  # Reshape each cluster center into an 8x8 image

# Plot each cluster center image at its corresponding PCA-reduced location
for i, (x, y) in enumerate(centroids_pca_space):  # Loop over each cluster center's PCA coordinates
    # Convert the cluster center image to an OffsetImage for easy placement on the plot
    imagebox = OffsetImage(centroids_images[i], cmap='gray', zoom=3.0)  # Set the zoom level for visibility
    ab = AnnotationBbox(imagebox, (x, y), frameon=False)  # Position the image at the centroid location, without a frame
    ax.add_artist(ab)  # Add the image to the plot

###################################################################################################################
## Custom Legend with Dots and Images ##
###################################################################################################################

# Define colors for each cluster using a predefined color palette ('tab10')
colors = sns.color_palette('tab10', 10)  # This provides a consistent set of colors for the 10 clusters

# Set up initial position for the legend on the right side of the plot
x_legend = 1.1  # Set the x position (just outside the main plot area)
y_legend_start = 0.9  # Set the starting y position for the first legend entry
y_offset = 0.08  # Vertical spacing between each legend entry

# Loop over each cluster to add a corresponding image and colored dot to the custom legend
for i in range(10):
    # Add the image for each cluster
    img = OffsetImage(centroids_images[i], cmap='gray', zoom=3.5)  # Set up the image with adjusted zoom for visibility in the legend
    ab = AnnotationBbox(img, (x_legend - 0.05, y_legend_start - i * y_offset), xycoords='axes fraction', frameon=False)
    ax.add_artist(ab)  # Add the image to the plot

    # Add a filled circle (dot) next to each image to indicate the cluster color
    dot_x = x_legend - 0.1  # Position the dot slightly to the left of the image
    dot_y = y_legend_start - i * y_offset  # Vertically space each dot
    circle = mpatches.Circle((dot_x, dot_y), 0.02, color=colors[i], transform=ax.transAxes, zorder=10)  # Create a filled circle
    ax.add_patch(circle)  # Add the filled circle to the plot

# Display the final plot with custom legend and clustered data points
plt.show()