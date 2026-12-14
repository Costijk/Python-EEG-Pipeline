import numpy as np
from collections import Counter

def euclidean_distance(a: list[float], b: list[float]) -> float:
    a = np.asarray(a, dtype=float)
    # Convert the list into a numpy array so we can do math on all elements at once
    b = np.asarray(b, dtype=float)

    if a.shape != b.shape:
        raise ValueError(f"Vectors must have the same length, got {a.shape} and {b.shape}")
    # Subtracting vectors of different lengths makes no sense, so reject it early

    return float(np.sqrt(np.sum((a - b) ** 2)))
    # a - b: difference for each pair; ** 2: square each difference
    # np.sum: add them up; np.sqrt: take the square root; float(): plain Python float

def majority_vote(labels: list[str]) -> str:
    counts = Counter(labels)
    # Counter builds a dict-like object: {"b": 2, "a": 1}

    return counts.most_common(1)[0][0]
    # most_common(1) returns [("b", 2)]: a list with the top (label, count) pair
    # [0] takes that pair, the second [0] takes just the label

def knn_predict(train_x: list[list[float]], train_y: list[str], x: list[float], k: int = 3) -> str:
    if len(train_x) != len(train_y):
        # Each training point needs exactly one label
        raise ValueError("The number of training examples must match the number of labels")
    
    if k % 2 == 0:
        # K must be odd to help avoid tied majority votes
        raise ValueError("K must be a positive odd number")

    if k > len(train_x):
        # There cannot be more neighbors than training examples
        raise ValueError(f"K must not exceed the number of training examples ({len(train_x)})")

    distances = []
    # Compare the new point with every point in the training data
    for point, label in zip(train_x, train_y):
        d = euclidean_distance(point, x)    
        # Keep the distance and label together so sorting preserves their relationship
        distances.append((d, label))

    # Sort from the nearest point to the farthest point
    distances.sort()
    # Select the K nearest labels and let majority voting choose the prediction
    return majority_vote([label for _, label in distances[:k]])

    