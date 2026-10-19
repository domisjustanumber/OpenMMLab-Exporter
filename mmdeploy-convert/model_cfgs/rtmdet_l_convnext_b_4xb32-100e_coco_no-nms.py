_base_ = 'rtmdet_l_convnext_b_4xb32-100e_coco.py'
model = dict(
    test_cfg=dict(
        nms=dict(type='nms', iou_threshold=1.0),
        score_thr=0.0,
        max_per_img=100000))
