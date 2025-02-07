# Final Exercise: Integrating Data Augmentation and Feature Engineering

# Part 1: Importing Necessary Libraries
import os  # For handling file paths
import pandas as pd  # For loading and manipulating the dataset
import numpy as np  # For numerical computations
import matplotlib.pyplot as plt  # For data visualization
from matplotlib import cm  # For generating distinct colors
from sklearn.cluster import KMeans  # For performing K-Means clustering

# Part 2: Define Dataset Name and Path
# Dataset options: Uncomment the dataset to use
# dataset_name = "synthetic_lidar_data0.csv"
# dataset_name = "synthetic_lidar_data1.csv"
dataset_name = "realistic_lidar_data.csv"  # Current dataset

# Construct the dataset path
dataset_path = os.path.join(
    os.path.expanduser('~'), 'ros2_ws', 'src',
    'ml_turtlebot4_supervised', 'data', dataset_name
)

# Check if the dataset exists
if not os.path.exists(dataset_path):
    raise FileNotFoundError(f"The dataset file {dataset_path} was not found. Ensure the path is correct.")

# Load the dataset into a Pandas DataFrame
data = pd.read_csv(dataset_path)

# Part 3: Data Augmentation
def augment_data(data):
    """
    Introduce Gaussian noise to valid readings and handle invalid readings.
    Replace invalid (-1) readings with NaN for filtering.
    """
    noise_std = 0.05  # Standard deviation for Gaussian noise
    augmented_data = data.copy()  # Create a copy to avoid modifying the original

    # Replace invalid readings (-1) with NaN
    augmented_data = augmented_data.replace(-1, np.nan)

    # Add Gaussian noise to valid readings
    augmented_data = augmented_data.apply(
        lambda x: x + np.random.normal(0, noise_std, len(x)), axis=0
    )

    return augmented_data

# Apply data augmentation to the dataset
augmented_data = augment_data(data)

# Part 4: Prepare Data for Clustering
def prepare_data_for_clustering(data):
    """
    Convert polar coordinates to Cartesian coordinates for clustering.
    Returns an array of [x, y] coordinates.
    """
    lidar_sweep = data.iloc[0, :].dropna()  # Use the first row as an example sweep
    angles = np.linspace(-np.pi, np.pi, len(lidar_sweep))  # Generate simulated angles

    # Convert to Cartesian coordinates
    x_coords = lidar_sweep.values * np.cos(angles)
    y_coords = lidar_sweep.values * np.sin(angles)

    return np.column_stack((x_coords, y_coords))  # Combine x and y into a single array

# Prepare augmented data for clustering
clustering_data = prepare_data_for_clustering(augmented_data)

# Part 5: Apply K-Means Clustering
n_clusters = 4  # Number of clusters
kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)  # Initialize K-Means
kmeans.fit(clustering_data)  # Fit the clustering model

# Extract cluster centers and labels
cluster_centers = kmeans.cluster_centers_  # Coordinates of cluster centers
labels = kmeans.labels_  # Labels assigned to each data point

# Part 6: Feature Engineering
def summarize_clusters(cluster_centers, clustering_data, labels):
    """
    Summarize clustering results: cluster centers, number of points, and mean distance.
    """
    summary = []  # List to store summaries for each cluster
    for i in range(len(cluster_centers)):
        cluster_points = clustering_data[labels == i]  # Points belonging to the cluster
        mean_distance = np.mean(
            np.linalg.norm(cluster_points - cluster_centers[i], axis=1)
        )  # Compute mean distance to the cluster center
        summary.append({
            'Cluster': i,
            'Center_X': cluster_centers[i][0],
            'Center_Y': cluster_centers[i][1],
            'Num_Points': len(cluster_points),
            'Mean_Distance': mean_distance
        })

    return pd.DataFrame(summary)  # Convert the summary to a DataFrame

# Generate cluster summary
cluster_summary = summarize_clusters(cluster_centers, clustering_data, labels)

# Part 7: Visualization
def plot_clusters(clustering_data, labels, cluster_centers):
    """
    Visualize clusters and their centers with enhanced visuals.
    """
    plt.figure(figsize=(10, 8))  # Set figure size
    colors = cm.rainbow(np.linspace(0, 1, n_clusters))  # Generate distinct colors for clusters

    # Plot each cluster
    for i in range(n_clusters):
        cluster_points = clustering_data[labels == i]  # Points in the cluster
        plt.scatter(cluster_points[:, 0], cluster_points[:, 1],
                    color=colors[i], label=f'Cluster {i}', s=30)

    # Plot cluster centers and robot center
    plt.scatter(cluster_centers[:, 0], cluster_centers[:, 1],
                color='red', marker='x', s=200, label='Cluster Centers')
    plt.scatter(0, 0, color='blue', label='Robot Center', s=300)  # Origin as robot center
    plt.title("Clustering of LiDAR Data")
    plt.xlabel("X (m)")
    plt.ylabel("Y (m)")
    plt.legend()
    plt.grid()
    plt.show()

# Visualize the clusters
plot_clusters(clustering_data, labels, cluster_centers)

# Part 8: Analysis
def analyze_results(cluster_summary):
    """
    Analyze the spatial layout of the environment based on clustering results.
    """
    # Classify clusters as dense or sparse based on mean distance
    dense_clusters = cluster_summary[cluster_summary['Mean_Distance'] < 1.0]
    sparse_clusters = cluster_summary[cluster_summary['Mean_Distance'] > 2.0]

    print("Cluster Analysis:")
    print(cluster_summary)
    print("\nDense Clusters (Close Obstacles):")
    print(dense_clusters)
    print("\nSparse Clusters (Open Spaces):")
    print(sparse_clusters)
    print("\nInsights:")
    print("- Dense clusters represent areas with close obstacles requiring careful navigation.")
    print("- Sparse clusters indicate open spaces suitable for movement.")
    print("- The robot can use these insights to avoid collisions and optimize its path.")

# Analyze and print results
analyze_results(cluster_summary)

# Part 9: Save Results
# Save the cluster summary to a CSV file
cluster_summary.to_csv("cluster_summary.csv", index=False)  # Save summary to CSV
