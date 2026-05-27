_base_ = 'mmdet::rtmdet/rtmdet_tiny_8xb32-300e_coco.py'
model = dict(
    test_cfg=dict(
        nms=dict(type='nms', iou_threshold=1.0),
        score_thr=0.0,
        max_per_img=100000))
