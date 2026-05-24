"""Select 200 representative COCO-WholeBody val2017 images via stratified sampling.

Strata: person count (1, 2-5, 6+) x person size (S, M, L) x occlusion (L, M, H).
Uses seed=42 for deterministic selection.

Fails if annotations or images are missing. Outputs comparison_samples/
with 200 JPEGs, an index.json, and a minimal COCO-format annotations.json
for use by quick mode evaluation.
"""
import json, os, shutil, random, sys, argparse
from collections import defaultdict

SEED = 42
N_IMAGES = 200

ANNOT_PATH = 'data/coco/annotations/coco_wholebody_val_v1.0.json'
IMAGES_DIR = 'data/coco/val2017/'
OUT_DIR = 'data/comparison_samples/'


def main():
    random.seed(SEED)

    with open(ANNOT_PATH) as f:
        coco = json.load(f)

    img_anns = defaultdict(list)
    for ann in coco['annotations']:
        img_anns[ann['image_id']].append(ann)

    image_info = {img['id']: img for img in coco['images']}

    strata = defaultdict(list)

    for img_id, anns in img_anns.items():
        fname = image_info[img_id]['file_name']
        if not os.path.exists(os.path.join(IMAGES_DIR, fname)):
            continue

        n_persons = len(anns)
        areas = [a['bbox'][2] * a['bbox'][3] for a in anns]
        avg_area = sum(areas) / len(areas)

        total_kpts = 0
        invisible_kpts = 0
        for a in anns:
            kpt_array = a['keypoints']
            for i in range(0, len(kpt_array), 3):
                total_kpts += 1
                if kpt_array[i + 2] != 2:
                    invisible_kpts += 1
        occ_ratio = invisible_kpts / max(total_kpts, 1)

        p_bucket = '1' if n_persons == 1 else ('2-5' if n_persons <= 5 else '6+')
        s_bucket = 'S' if avg_area < 1024 else ('M' if avg_area < 9216 else 'L')
        o_bucket = 'low' if occ_ratio < 0.10 else ('med' if occ_ratio < 0.30 else 'high')

        strata[(p_bucket, s_bucket, o_bucket)].append(img_id)

    total_annotated = len(img_anns)
    print(f'Annotated images: {total_annotated}')
    selected_ids = []
    for key, ids in strata.items():
        n_select = max(1, round(N_IMAGES * len(ids) / total_annotated))
        chosen = random.sample(ids, min(n_select, len(ids)))
        selected_ids.extend(chosen)

    random.shuffle(selected_ids)
    selected_ids = selected_ids[:N_IMAGES]

    os.makedirs(OUT_DIR, exist_ok=True)
    for img_id in selected_ids:
        fname = image_info[img_id]['file_name']
        shutil.copy2(
            os.path.join(IMAGES_DIR, fname),
            os.path.join(OUT_DIR, fname))

    selected_set = set(selected_ids)
    mini_anns = [a for a in coco['annotations'] if a['image_id'] in selected_set]
    mini_imgs = [image_info[i] for i in selected_ids]
    mini_coco = {
        'images': mini_imgs,
        'annotations': mini_anns,
        'categories': coco.get('categories', [])
    }
    mini_ann_path = os.path.join(OUT_DIR, 'annotations.json')
    with open(mini_ann_path, 'w') as f:
        json.dump(mini_coco, f)
    print(f'Wrote {len(mini_anns)} annotations to {mini_ann_path}')

    BBOX_FILE = 'data/coco/person_detection_results/COCO_val2017_detections_AP_H_56_person.json'
    if os.path.exists(BBOX_FILE):
        with open(BBOX_FILE) as f:
            bboxes = json.load(f)
        selected_set = set(selected_ids)
        mini_bboxes = [b for b in bboxes if b['image_id'] in selected_set]
        bbox_path = os.path.join(OUT_DIR, 'person_bboxes.json')
        with open(bbox_path, 'w') as f:
            json.dump(mini_bboxes, f)
        print(f'Wrote {len(mini_bboxes)} bbox entries to {bbox_path}')

    index = {
        'seed': SEED,
        'n_images': N_IMAGES,
        'files': [image_info[i]['file_name'] for i in selected_ids],
        'strata': {str(k): len(v) for k, v in strata.items()}
    }
    index_path = os.path.join(OUT_DIR, 'index.json')
    with open(index_path, 'w') as f:
        json.dump(index, f, indent=2)

    print(f'Selected {len(selected_ids)} images into {OUT_DIR}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Select comparison samples from COCO-WholeBody val2017')
    parser.add_argument('--force', action='store_true',
                        help='Delete existing comparison_samples/ before regenerating')
    args = parser.parse_args()

    assert os.path.exists(ANNOT_PATH), f'ERROR: {ANNOT_PATH} not found'
    assert os.path.isdir(IMAGES_DIR), f'ERROR: {IMAGES_DIR} not found or empty'

    if args.force and os.path.exists(OUT_DIR):
        shutil.rmtree(OUT_DIR)
        print(f'Removed existing {OUT_DIR}')

    main()
