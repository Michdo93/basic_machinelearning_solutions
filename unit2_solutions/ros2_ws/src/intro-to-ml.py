###################################################################################################################
# Import necessary libraries
###################################################################################################################
#
# This imports the Iris dataset, a built-in dataset for classification tasks
from sklearn.datasets import load_iris
# This function splits the data into training and test sets
from sklearn.model_selection import train_test_split
# This class implements a Decision Tree for classification
from sklearn.tree import DecisionTreeClassifier
# This function calculates the accuracy of the model's predictions
from sklearn.metrics import accuracy_score
# Import the Decision Tree module from scikit-learn
from sklearn import tree
#
# Import matplotlib for plotting visualizations
import matplotlib.pyplot as plt
# Import Graphviz for rendering decision trees
import graphviz
# Import pydotplus for additional graph manipulation and visualization functionalities
import pydotplus
#

###################################################################################################################
## Load and prepare the dataset ##
###################################################################################################################
#
# Load the Iris dataset into the 'data' variable
data = load_iris()
# Store the feature matrix (flower measurements) into 'X'
X = data.data
# Store the target vector (flower species) into 'y'
y = data.target
#

###################################################################################################################
## Split the dataset into training and test sets ##
###################################################################################################################
#
# Split the data into 70% training and 30% testing to train the model and evaluate its performance on unseen data
# 'random_state=42' ensures that the split is reproducible across runs
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
#

###################################################################################################################
## Train a Decision Tree classifier ##
###################################################################################################################
#
# Create an instance of the DecisionTreeClassifier
clf = DecisionTreeClassifier()
#
# Train the Decision Tree classifier on the training data
# Fit the model on 'X_train' (features) and 'y_train' (labels)
clf.fit(X_train, y_train)
#

###################################################################################################################
## Make predictions on the test set ##
###################################################################################################################
#
# Use the trained model to predict the labels for 'X_test' (the test features)
y_pred = clf.predict(X_test)
#

###################################################################################################################
## Evaluate the model's accuracy ##
###################################################################################################################
#
# Calculate the accuracy by comparing predicted labels to actual test labels
accuracy = accuracy_score(y_test, y_pred)
#
# Print the accuracy of the model with two decimal places
print(f"Accuracy: {accuracy:.2f}")
#

###################################################################################################################
## Visualize the Decision Tree ##
###################################################################################################################

# Plot the decision tree to understand how the model makes decisions
plt.figure(figsize=(12, 8))
tree.plot_tree(clf, feature_names=data.feature_names, class_names=data.target_names, filled=True)
plt.title("Decision Tree Visualization for Iris Dataset")
plt.show()
# Export the decision tree to a PNG image using graphviz
dot_data = tree.export_graphviz(clf, out_file=None,
                                feature_names=data.feature_names,
                                class_names=data.target_names,
                                filled=True, rounded=True,
                                special_characters=True)
graph = pydotplus.graph_from_dot_data(dot_data)
graph.write_png("iris_decision_tree.png")
#
