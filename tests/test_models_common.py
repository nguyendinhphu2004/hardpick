import numpy as np

from hardsel.models.common import clip_boxes, select_per_query, subset_coco, unflip_boxes


def test_select_per_query_top1_threshold_and_order():
    probs = np.zeros((4, 10), np.float32)
    probs[0, 3] = 0.9
    probs[1, 1] = 0.02          # below t_low -> dropped
    probs[2, 7] = 0.5
    probs[2, 2] = 0.4           # top-1 is class 7
    probs[3, 0] = 0.6
    boxes = np.arange(16, dtype=np.float32).reshape(4, 4)
    out = select_per_query(boxes, probs, t_low=0.05, top_n=2)
    assert out["scores"].tolist() == [np.float32(0.9), np.float32(0.6)]
    assert out["labels"].tolist() == [3, 0]
    assert out["probs"].shape == (2, 10)
    np.testing.assert_array_equal(out["boxes"][1], boxes[3])


def test_unflip_is_involution_and_keeps_order():
    b = np.array([[10, 5, 110, 50], [1000, 0, 1280, 720]], np.float32)
    f = unflip_boxes(b)
    assert (f[:, 2] > f[:, 0]).all()
    np.testing.assert_allclose(unflip_boxes(f), b)
    np.testing.assert_allclose(f[0], [1170, 5, 1270, 50])


def test_clip_boxes():
    b = clip_boxes(np.array([[-5, -1, 1300, 800]], np.float32))
    np.testing.assert_allclose(b, [[0, 0, 1280, 720]])


def test_subset_coco_keeps_only_matching_annotations():
    coco = {"images": [{"id": 0, "bdd_name": "a"}, {"id": 1, "bdd_name": "b"}],
            "annotations": [{"image_id": 0}, {"image_id": 1}, {"image_id": 1}], "categories": []}
    s = subset_coco(coco, ["b"])
    assert [im["bdd_name"] for im in s["images"]] == ["b"]
    assert len(s["annotations"]) == 2
    assert subset_coco(coco, None) is coco


def test_coco_to_project_probs_mapping():
    import numpy as np
    from hardsel.models.common import (COCO80_FOR_PROJECT, COCO91_FOR_PROJECT, MAPPED_CLASSES,
                                       coco_to_project_probs)

    p = np.zeros((3, 80), np.float32)
    p[0, 0] = 0.9   # person -> pedestrian (0)
    p[1, 7] = 0.8   # truck -> truck (3)
    p[2, 16] = 0.95  # dog -> dropped
    q = coco_to_project_probs(p)
    assert q.shape == (3, 10)
    assert q[0].argmax() == 0 and abs(q[0, 0] - 0.9) < 1e-6
    assert q[1].argmax() == 3 and abs(q[1, 3] - 0.8) < 1e-6
    assert q[2].max() == 0  # unmapped COCO class contributes nothing
    assert q[:, 1].max() == 0  # rider never predicted
    assert MAPPED_CLASSES == (0, 2, 3, 4, 5, 6, 7, 8)
    # torchvision column = category id - 1: stop sign id 13 -> 12, traffic light id 10 -> 9
    assert COCO91_FOR_PROJECT[9] == 12 and COCO91_FOR_PROJECT[8] == 9
    assert COCO80_FOR_PROJECT[9] == 11


def test_coco_to_project_probs_batched():
    import numpy as np
    from hardsel.models.common import coco_to_project_probs

    p = np.random.default_rng(0).random((2, 300, 80)).astype(np.float32)  # (batch, queries, classes)
    q = coco_to_project_probs(p)
    assert q.shape == (2, 300, 10)
    assert np.allclose(q[..., 0], p[..., 0]) and np.allclose(q[..., 9], p[..., 11]) and q[..., 1].max() == 0
