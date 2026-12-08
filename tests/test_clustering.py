import numpy as np

from hardsel.data import ImageDets
from hardsel.scoring import cluster_boxes

from conftest import make_dets, random_image


def test_overlapping_boxes_form_one_cluster():
    a = make_dets([[0, 0, 100, 100]], [0.9], [2])
    b = make_dets([[5, 5, 105, 105]], [0.8], [2])
    c = cluster_boxes([a, b], 0.55)
    assert c.tolist() == [[0, 0]]


def test_disjoint_boxes_separate_clusters():
    a = make_dets([[0, 0, 100, 100]], [0.9], [2])
    b = make_dets([[500, 500, 600, 600]], [0.8], [2])
    c = cluster_boxes([a, b], 0.55)
    assert sorted(map(tuple, c.tolist())) == [(-1, 0), (0, -1)]


def test_same_member_duplicate_absorbed():
    a = make_dets([[0, 0, 100, 100], [2, 2, 102, 102]], [0.9, 0.6], [2, 2])
    c = cluster_boxes([a, ImageDets.empty()], 0.55)
    assert len(c) == 1


def test_at_most_one_box_per_member_and_every_box_used_once(rng):
    for _ in range(50):
        dets = random_image(rng, n_obj=10, n_members=4, jitter=15)
        c = cluster_boxes(dets, 0.55)
        for m, d in enumerate(dets):
            used = c[:, m][c[:, m] >= 0]
            assert len(used) == len(set(used.tolist()))
            assert set(used.tolist()) <= set(range(len(d)))


def test_n2_matches_one_to_one_on_clear_pairs():
    boxes = np.array([[0, 0, 50, 50], [100, 0, 150, 50], [200, 0, 250, 50]], np.float32)
    a = make_dets(boxes, [0.9, 0.8, 0.7], [0, 1, 2])
    b = make_dets(boxes[::-1] + 2, [0.85, 0.75, 0.65], [2, 1, 0])
    c = cluster_boxes([a, b], 0.55)
    pairs = {(int(i), int(j)) for i, j in c}
    assert pairs == {(0, 2), (1, 1), (2, 0)}
