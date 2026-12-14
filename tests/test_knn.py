import pytest
from src.eegpipe.knn import euclidean_distance
from src.eegpipe.knn import knn_predict


def test_known_distance():
    # classic 3-4-5 right triangle
    assert euclidean_distance([0, 0], [3, 4]) == 5.0


def test_distance_to_itself_is_zero():
    # A point has zero distance from itself.
    assert euclidean_distance([0.2, 0.6, 0.2], [0.2, 0.6, 0.2]) == 0.0


def test_is_symmetric():
    # Distance should be the same in both directions.
    a, b = [1.0, 2.0, 3.0], [4.0, 0.0, 1.0]
    assert euclidean_distance(a, b) == euclidean_distance(b, a)


def test_different_lengths():
    # Points with different dimensions cannot be compared.
    with pytest.raises(ValueError):
        euclidean_distance([1, 2], [1, 2, 3])

TRAIN_X = [[0.0, 0.0], [0.1, 0.1], [0.2, 0.0], [5.0, 5.0], [5.1, 4.9], [4.8, 5.2]]
TRAIN_Y = ["open", "open", "open", "closed", "closed", "closed"]


def test_near_first_cluster():
    assert knn_predict(TRAIN_X, TRAIN_Y, [0.1, 0.0], k=3) == "open"


def test_near_second_cluster():
    assert knn_predict(TRAIN_X, TRAIN_Y, [5.0, 5.0], k=3) == "closed"


def test_majority_beats_nearest():
    # the single nearest point is "a", but 2 of the 3 nearest are "b"
    x = [[0.0], [1.0], [1.1], [9.0]]
    y = ["a", "b", "b", "a"]
    assert knn_predict(x, y, [0.2], k=3) == "b"


def test_even_k_rejected():
    with pytest.raises(ValueError):
        knn_predict(TRAIN_X, TRAIN_Y, [0.0, 0.0], k=2)


def test_k_too_large():
    with pytest.raises(ValueError):
        knn_predict(TRAIN_X, TRAIN_Y, [0.0, 0.0], k=7)