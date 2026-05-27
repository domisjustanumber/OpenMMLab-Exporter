_base_ = 'rtmdet_nano_320-8xb32_coco-person.py'
model = dict(
    test_cfg=dict(
        nms=dict(type='nms', iou_threshold=1.0),
        score_thr=0.0,
        max_per_img=100000))
