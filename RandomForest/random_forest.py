"""
Random Forest Lab

Name
Section
Date
"""
import numpy as np
import graphviz
import os
from time import time
from uuid import uuid4
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# Problem 1


class Question:
    """Questions to use in construction and display of Decision Trees.
    Attributes:
        column (int): which column of the data this question asks
        value (int/float): value the question asks about
        features (str): name of the feature asked about
    Methods:
        match: returns boolean of if a given sample answered T/F"""
    def __init__(self, column, value, feature_names):
        self.column = column
        self.value = value
        self.features = feature_names[self.column]

    def match(self, sample):
        """Returns T/F depending on how the sample answers the question
        Parameters:
            sample ((n,), ndarray): New sample to classify
        Returns:
            (bool): How the sample compares to the question"""

        return sample[self.column] >= self.value

    def __repr__(self):
        return "Is %s >= %s?" % (self.features, str(self.value))


def partition(data, question):
    """Splits the data into left (true) and right (false)
    Parameters:
        data ((m,n), ndarray): data to partition
        question (Question): question to split on
    Returns:
        left ((j,n), ndarray): Portion of the data matching the question
        right ((m-j, n), ndarray): Portion of the data NOT matching the question
    """

    # Create answer arrays
    left = []
    right = []

    # Partition
    for d in data:
        if question.match(d):
            left.append(d)
        else:
            right.append(d)

    left = np.array(left) if len(left) != 0 else None
    right = np.array(right) if len(right) != 0 else None

    return np.array(left), np.array(right)


def partition_safe(data, question):
    """Splits the data into left (true) and right (false)
        DOES NOT RETURN NONE IF A PARTITION IS EMPTY
    Parameters:
        data ((m,n), ndarray): data to partition
        question (Question): question to split on
    Returns:
        left ((j,n), ndarray): Portion of the data matching the question
        right ((m-j, n), ndarray): Portion of the data NOT matching the question
    """

    # Create answer arrays
    left = []
    right = []

    # Partition
    for d in data:
        if question.match(d):
            left.append(d)
        else:
            right.append(d)

    return np.array(left), np.array(right)


# Problem 2
def gini(data):
    """Return the Gini impurity of given array of data.
    Parameters:
        data (ndarray): data to examine
    Returns:
        (float): Gini impurity of the data"""

    # Dictionary to store groups
    groups = {}

    # Separate data into groups
    for d in data:
        label = d[-1]
        if label in groups:
            groups[label].append(d)
        else:
            groups[label] = [d]

    # Calculate size of sets
    group_sizes = [len(g) for g in groups.values()]
    total_size = sum(group_sizes)

    # Final calculation
    return 1 - sum([(s / total_size)**2 for s in group_sizes])


def info_gain(left, right, G):
    """Return the info gain of a partition of data.
    Parameters:
        left (ndarray): left split of data
        right (ndarray): right split of data
        G (float): Gini impurity of unsplit data
    Returns:
        (float): info gain of the data"""

    # Compute total size
    D_L = len(left)
    D_R = len(right)
    D = len(left) + len(right)

    # Return the value
    return G - (D_L / D * gini(left)) - (D_R / D * gini(right))


# Problem 3, Problem 7
def find_best_split(data,
                    feature_names,
                    min_samples_leaf=5,
                    random_subset=False):
    """Find the optimal split
    Parameters:
        data (ndarray): Data in question
        feature_names (list of strings): Labels for each column of data
        min_samples_leaf (int): minimum number of samples per leaf
        random_subset (bool): for Problem 7
    Returns:
        (float): Best info gain
        (Question): Best question"""

    best_question = None
    best_gain = 0

    # Determine the random subset
    total_features = len(feature_names) - 1
    columns = range(total_features)
    if random_subset:
        n_features = int(np.sqrt(total_features))
        columns = np.random.choice(total_features, n_features)

    # Loop through each feature
    for column in columns:
        # Get unique column values
        values = set(data[:, column])

        # Try out each value
        for value in values:
            Q = Question(column, value, feature_names)
            l, r = partition_safe(data, Q)
            gain = info_gain(l, r, gini(data))

            # Enforce min samples
            if len(l) < min_samples_leaf or len(r) < min_samples_leaf:
                continue

            # Decide whether to replace the best question
            if gain > best_gain:
                best_gain = gain
                best_question = Q

    return best_gain, best_question


# Problem 4
class Leaf:
    """Tree leaf node
    Attribute:
        prediction (dict): Dictionary of labels at the leaf"""
    def __init__(self, data):

        # Create the dictionary
        prediction = {}

        # Loop through data
        for d in data:
            label = d[-1]
            if label in prediction:
                prediction[label] += 1
            else:
                prediction[label] = 1

        self.prediction = prediction


class Decision_Node:
    """Tree node with a question
    Attributes: question (Question): Question associated with node
        left (Decision_Node or Leaf): child branch
        right (Decision_Node or Leaf): child branch"""
    def __init__(self, question, right_branch, left_branch):
        self.question = question
        self.left = left_branch
        self.right = right_branch


# Code to draw a tree
def draw_node(graph, my_tree):
    """Helper function for drawTree"""
    node_id = uuid4().hex
    # If it's a leaf, draw an oval and label with the prediction
    if isinstance(my_tree, Leaf):
        graph.node(node_id, shape="oval", label="%s" % my_tree.prediction)
        return node_id
    else:  # If it's not a leaf, make a question box
        graph.node(node_id, shape="box", label="%s" % my_tree.question)
        left_id = draw_node(graph, my_tree.left)
        graph.edge(node_id, left_id, label="T")
        right_id = draw_node(graph, my_tree.right)
        graph.edge(node_id, right_id, label="F")
        return node_id


def draw_tree(my_tree):
    """Draws a tree"""
    # Remove the files if they already exist
    for file in ["Digraph.gv", "Digraph.gv.pdf"]:
        if os.path.exists(file):
            os.remove(file)
    graph = graphviz.Digraph(comment="Decision Tree")
    draw_node(graph, my_tree)
    graph.render(view=True)  # This saves Digraph.gv and Digraph.gv.pdf


# Prolem 5
def build_tree(
    data,
    feature_names,
    min_samples_leaf=5,
    max_depth=4,
    current_depth=0,
    random_subset=False,
):
    """Build a classification tree using the classes Decision_Node and Leaf
    Parameters:
        data (ndarray)
        feature_names(list or array)
        min_samples_leaf (int): minimum allowed number of samples per leaf
        max_depth (int): maximum allowed depth
        current_depth (int): depth counter
        random_subset (bool): whether or not to train on a random subset of features
    Returns:
        Decision_Node (or Leaf)"""

    # Get the best split available using the random data
    gain, Q = find_best_split(data, feature_names, random_subset=random_subset)

    # Make sure there is a useful split
    if gain == 0:
        return Leaf(data)

    # Partition the data
    l, r = partition_safe(data, Q)

    # Check to see if we should have leaf nodes
    if (len(l) < min_samples_leaf or len(r) < min_samples_leaf
            or current_depth == max_depth):
        return Leaf(data)

    # We are clear to make a decision node
    return Decision_Node(
        Q,
        build_tree(
            r,
            feature_names,
            min_samples_leaf=min_samples_leaf,
            max_depth=max_depth,
            current_depth=current_depth + 1,
            random_subset=random_subset,
        ),
        build_tree(
            l,
            feature_names,
            min_samples_leaf=min_samples_leaf,
            max_depth=max_depth,
            current_depth=current_depth + 1,
            random_subset=random_subset,
        ),
    )


# Problem 6
def predict_tree(sample, my_tree):
    """Predict the label for a sample given a pre-made decision tree
    Parameters:
        sample (ndarray): a single sample
        my_tree (Decision_Node or Leaf): a decision tree
    Returns:
        Label to be assigned to new sample"""

    # If this is a leaf, return the answer
    if type(my_tree) == Leaf:
        prediction = my_tree.prediction

        return max(prediction, key=prediction.get)

    # Check whether the sample matches
    Q = my_tree.question
    if Q.match(sample):
        return predict_tree(sample, my_tree.left)
    else:
        return predict_tree(sample, my_tree.right)


def analyze_tree(dataset, my_tree):
    """Test how accurately a tree classifies a dataset
    Parameters:
        dataset (ndarray): Labeled data with the labels in the last column
        tree (Decision_Node or Leaf): a decision tree
    Returns:
        (float): Proportion of dataset classified correctly"""

    correct = 0

    # Loop through dataset
    for d in dataset:
        label = predict_tree(d, my_tree)

        # Count correct labels
        if label == d[-1]:
            correct += 1

    return correct / len(dataset)


# Problem 7
def predict_forest(sample, forest):
    """Predict the label for a new sample, given a random forest
    Parameters:
        sample (ndarray): a single sample
        forest (list): a list of decision trees
    Returns:
        Label to be assigned to new sample"""
    # Store each tree's predictions
    predictions = {}

    for tree in forest:
        label = predict_tree(sample, tree)
        if label in predictions:
            predictions[label] += 1
        else:
            predictions[label] = 1

    # Take the label with the most votes
    best_label = max(predictions, key=predictions.get)

    return best_label


def analyze_forest(dataset, forest):
    """Test how accurately a forest classifies a dataset
    Parameters:
        dataset (ndarray): Labeled data with the labels in the last column
        forest (list): list of decision trees
    Returns:
        (float): Proportion of dataset classified correctly"""
    correct = 0

    # Loop through dataset
    for d in dataset:
        label = predict_forest(d, forest)

        # Count correct labels
        if label == d[-1]:
            correct += 1

    return correct / len(dataset)


# Problem 8
def prob8():
    """Use the file parkinsons.csv to analyze a 5 tree forest.

    Create a forest with 5 trees and train on 100 random samples from the dataset.
    Use 30 random samples to test using analyze_forest() and SkLearn's
    RandomForestClassifier.

    Create a 5 tree forest using 80% of the dataset and analzye using
    RandomForestClassifier.

    Return three tuples, one for each test.

    Each tuple should include the accuracy and time to run: (accuracy, running time)
    """
    data = np.loadtxt("parkinsons.csv", delimiter=",")
    features = np.loadtxt("parkinsons_features.csv",
                          delimiter=",",
                          dtype=str,
                          comments=None)[1:]

    # Random results every time
    np.random.shuffle(data)

    # Remove id column
    data = data[:, 1:]

    # Select train and test data
    train_data = data[:100]
    test_data = data[100:130]

    # Create the forest
    n_trees = 5

    # Train and test my forest
    start_time = time()
    forest = [
        build_tree(train_data,
                   features,
                   min_samples_leaf=15,
                   random_subset=True) for n in range(n_trees)
    ]
    forest_accuracy = analyze_forest(test_data, forest)
    my_time = time() - start_time

    # Train and test sklearn with small sample
    start_time = time()
    forest = RandomForestClassifier(n_estimators=n_trees,
                                    min_samples_leaf=15,
                                    max_depth=4)
    forest.fit(train_data[:, :-1], train_data[:, -1])
    sk_small_accuracy = forest.score(test_data[:, :-1], test_data[:, -1])
    sk_small_time = time() - start_time

    # Create test train split
    train_data, test_data = train_test_split(data, test_size=0.8)

    # Train and test sklearn with entire dataset
    start_time = time()
    forest = RandomForestClassifier(n_estimators=5,
                                    min_samples_leaf=15,
                                    max_depth=4)
    forest.fit(train_data[:, :-1], train_data[:, -1])
    sk_large_accuracy = forest.score(test_data[:, :-1], test_data[:, -1])
    sk_large_time = time() - start_time

    return (forest_accuracy, my_time), (sk_small_accuracy,
                                        sk_small_time), (sk_large_accuracy,
                                                         sk_large_time)
