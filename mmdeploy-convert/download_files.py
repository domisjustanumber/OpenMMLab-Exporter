import argparse
import os
import sys
import urllib.request
import zipfile
import shutil
from pathlib import Path

SCRIPT_DIR = Path(__file__).parent.resolve()
PTH_DIR = SCRIPT_DIR / "pth"
COCO_DIR = SCRIPT_DIR / "data" / "coco"
ANNOTATIONS_DIR = COCO_DIR / "annotations"
PERSON_DET_DIR = COCO_DIR / "person_detection_results"
VAL2017_DIR = COCO_DIR / "val2017"

CHECKPOINTS = {
    "rtmdet_tiny_8xb32-300e_coco_20220902_112414-78e30dcc.pth": "https://download.openmmlab.com/mmdetection/v3.0/rtmdet/rtmdet_tiny_8xb32-300e_coco/rtmdet_tiny_8xb32-300e_coco_20220902_112414-78e30dcc.pth",
    "rtmdet_s_8xb32-300e_coco_20220905_161602-387a891e.pth": "https://download.openmmlab.com/mmdetection/v3.0/rtmdet/rtmdet_s_8xb32-300e_coco/rtmdet_s_8xb32-300e_coco_20220905_161602-387a891e.pth",
    "rtmdet_m_8xb32-300e_coco_20220719_112220-229f527c.pth": "https://download.openmmlab.com/mmdetection/v3.0/rtmdet/rtmdet_m_8xb32-300e_coco/rtmdet_m_8xb32-300e_coco_20220719_112220-229f527c.pth",
    "rtmdet_m_8xb32-100e_coco-obj365-person-235e8209.pth": "https://download.openmmlab.com/mmpose/v1/projects/rtmpose/rtmdet_m_8xb32-100e_coco-obj365-person-235e8209.pth",
    "rtmdet_l_8xb32-300e_coco_20220719_112030-5a0be7c4.pth": "https://download.openmmlab.com/mmdetection/v3.0/rtmdet/rtmdet_l_8xb32-300e_coco/rtmdet_l_8xb32-300e_coco_20220719_112030-5a0be7c4.pth",
    "rtmdet_x_8xb32-300e_coco_20220715_230555-cc79b9ae.pth": "https://download.openmmlab.com/mmdetection/v3.0/rtmdet/rtmdet_x_8xb32-300e_coco/rtmdet_x_8xb32-300e_coco_20220715_230555-cc79b9ae.pth",
    "rtmdet_nano_8xb32-100e_coco-obj365-person-05d8511e.pth": "https://download.openmmlab.com/mmpose/v1/projects/rtmpose/rtmdet_nano_8xb32-100e_coco-obj365-person-05d8511e.pth",
    "cspnext-m_8xb256-rsb-a1-600e_in1k-ecb3bbd9.pth": "https://download.openmmlab.com/mmdetection/v3.0/rtmdet/cspnext_rsb_pretrain/cspnext-m_8xb256-rsb-a1-600e_in1k-ecb3bbd9.pth",
    "rtmw-dw-l-m_simcc-cocktail14_270e-256x192-20231122.pth": "https://download.openmmlab.com/mmpose/v1/projects/rtmw/rtmw-dw-l-m_simcc-cocktail14_270e-256x192-20231122.pth",
    "rtmw-dw-x-l_simcc-cocktail14_270e-256x192-20231122.pth": "https://download.openmmlab.com/mmpose/v1/projects/rtmw/rtmw-dw-x-l_simcc-cocktail14_270e-256x192-20231122.pth",
    "rtmw-x_simcc-cocktail14_pt-ucoco_270e-256x192-13a2546d_20231208.pth": "https://download.openmmlab.com/mmpose/v1/projects/rtmw/rtmw-x_simcc-cocktail14_pt-ucoco_270e-256x192-13a2546d_20231208.pth",
    "rtmw-dw-x-l_simcc-cocktail14_270e-384x288-20231122.pth": "https://download.openmmlab.com/mmpose/v1/projects/rtmw/rtmw-dw-x-l_simcc-cocktail14_270e-384x288-20231122.pth",
    "rtmw-x_simcc-cocktail14_pt-ucoco_270e-384x288-f840f204_20231122.pth": "https://download.openmmlab.com/mmpose/v1/projects/rtmw/rtmw-x_simcc-cocktail14_pt-ucoco_270e-384x288-f840f204_20231122.pth",
    "rtmpose-m_simcc-ucoco_dw-ucoco_270e-256x192-c8b76419_20230728.pth": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/rtmpose-m_simcc-ucoco_dw-ucoco_270e-256x192-c8b76419_20230728.pth",
}

REMOVED_CHECKPOINTS = {
    "rtmpose-x_simcc-ucoco_pt-aic-coco_270e-256x192-05f5bcb7_20230822.pth": "https://download.openmmlab.com/mmpose/v1/projects/rtmw/rtmpose-x_simcc-ucoco_pt-aic-coco_270e-256x192-05f5bcb7_20230822.pth",
    "rtmpose-x_simcc-ucoco_pt-aic-coco_270e-384x288-f5b50679_20230822.pth": "https://download.openmmlab.com/mmpose/v1/projects/rtmw/rtmpose-x_simcc-ucoco_pt-aic-coco_270e-384x288-f5b50679_20230822.pth",
}

COCO_FILES = {
    "val2017.zip": ("https://images.cocodataset.org/zips/val2017.zip", True),
    "annotations_trainval2017.zip": ("https://images.cocodataset.org/annotations/annotations_trainval2017.zip", True),
}

REFERENCE_ONNX_INFO = """\
--- Files requiring manual download ---

1. Reference ONNX files (from OpenMMLab deployment platform):
   rtmdet_nano_320 person  → https://platform.openmmlab.com/deploee/onnx-detail?search=rtmdet%20person%20static
   rtmdet_m_640 person     → https://platform.openmmlab.com/deploee/onnx-detail?search=rtmdet%20person%20static
   RTMW-m    256×192       → https://github.com/open-mmlab/mmpose/blob/main/projects/rtmpose/README.md
   RTMW-l    256×192       → (same Cocktail14 README)
   RTMW-l    384×288       → (same Cocktail14 README)
   Place into:  reference_onnx/{rtmdet_nano_320,rtmdet_m_640x640,rtmw-m_256x192,rtmw-l_256x192,rtmw-l_384x288}/

2. Removed checkpoints (rtmpose-x 256 & 384):
   These were hosted at projects/rtmw/ but have been removed from the server.
   Copy from: \\\\server\\share\\pth\\ or existing local installation.
   Place into:  pth/

3. COCO-WholeBody annotation (if GitHub raw fails):
   Download from: https://openxlab.org.cn/datasets/OpenDataLab/COCO-WholeBody
   Or OneDrive:  https://connecthkuhk-my.sharepoint.com/:u:/g/personal/js20_connect_hku_hk/EQuxJ51ZSXVPv6EeGnLT65YBvkaVQLAMRYW6pnk6sobfPA?e=jjV2u4
   Place into:  data/coco/annotations/coco_wholebody_val_v1.0.json

4. Person detection results (COCO_val2017_detections_AP_H_56_person.json):
   Hosted on OneDrive/Google Drive per mmpose docs.
   Place into:  data/coco/person_detection_results/
"""


def report_progress(block_count, block_size, total_size):
    downloaded = block_count * block_size
    if total_size > 0:
        percent = min(100, int(downloaded / total_size * 100))
        bar = "#" * (percent // 2) + "." * (50 - percent // 2)
        sys.stdout.write(f"\r  [{bar}] {percent}%  ({downloaded // 1024**2} MB / {total_size // 1024**2} MB)")
        sys.stdout.flush()


def download_file(url, dest_path, force=False):
    dest_path = Path(dest_path)
    if dest_path.exists() and not force:
        print(f"  SKIP (exists): {dest_path.name}")
        return True
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"  Downloading {dest_path.name} ...")
    try:
        urllib.request.urlretrieve(url, dest_path, reporthook=report_progress)
        print()
        return True
    except Exception as e:
        print(f"  FAILED: {e}")
        return False


def extract_zip(zip_path, extract_to, member=None):
    with zipfile.ZipFile(zip_path, "r") as zf:
        if member:
            zf.extract(member, extract_to)
            print(f"  Extracted {member} to {extract_to}")
        else:
            zf.extractall(extract_to)
            print(f"  Extracted all to {extract_to}")


def download_checkpoints(force=False):
    total = len(CHECKPOINTS) + len(REMOVED_CHECKPOINTS)
    print(f"\n=== Checkpoints ({total} files, {len(CHECKPOINTS)} downloadable + {len(REMOVED_CHECKPOINTS)} removed) ===")
    PTH_DIR.mkdir(parents=True, exist_ok=True)
    ok = 0
    for name, url in CHECKPOINTS.items():
        if download_file(url, PTH_DIR / name, force):
            ok += 1
    print(f"  Done: {ok}/{len(CHECKPOINTS)} downloadable checkpoints downloaded")
    if REMOVED_CHECKPOINTS:
        print(f"\n  WARNING: {len(REMOVED_CHECKPOINTS)} checkpoints have been REMOVED from the server:")
        for name in REMOVED_CHECKPOINTS:
            print(f"    - {name}")
        print("  These must be sourced from local backups or existing installations.")
        print("  Place them manually in:")
        print(f"    {PTH_DIR}/")


def download_coco(force=False):
    print(f"\n=== COCO dataset ===")
    COCO_DIR.mkdir(parents=True, exist_ok=True)
    ANNOTATIONS_DIR.mkdir(parents=True, exist_ok=True)

    val_zip = COCO_DIR / "val2017.zip"
    if download_file(COCO_FILES["val2017.zip"][0], val_zip, force):
        print("  Extracting val2017.zip ...")
        extract_zip(val_zip, COCO_DIR)

    annot_zip = COCO_DIR / "annotations_trainval2017.zip"
    if download_file(COCO_FILES["annotations_trainval2017.zip"][0], annot_zip, force):
        print("  Extracting instances_val2017.json ...")
        extract_zip(annot_zip, COCO_DIR, member="annotations/instances_val2017.json")
        src = COCO_DIR / "annotations" / "instances_val2017.json"
        dst = ANNOTATIONS_DIR / "instances_val2017.json"
        if src.exists() and src != dst:
            shutil.move(str(src), str(dst))

    print("  Downloading COCO-WholeBody annotations (attempting GitHub raw) ...")
    wb_url = "https://github.com/jin-s13/COCO-WholeBody/raw/main/annotations/coco_wholebody_val_v1.0.json"
    wb_dest = ANNOTATIONS_DIR / "coco_wholebody_val_v1.0.json"
    if not download_file(wb_url, wb_dest, force):
        print("  GitHub raw URL failed. Try manually:")
        print("    OneDrive: https://connecthkuhk-my.sharepoint.com/:u:/g/personal/js20_connect_hku_hk/EQuxJ51ZSXVPv6EeGnLT65YBvkaVQLAMRYW6pnk6sobfPA?e=jjV2u4")
        print("    OpenXLab: https://openxlab.org.cn/datasets/OpenDataLab/COCO-WholeBody")

    print("  Cleaning up zip files ...")
    if val_zip.exists():
        val_zip.unlink()
    if annot_zip.exists():
        annot_zip.unlink()
    coco_annot_dir = COCO_DIR / "annotations"
    if coco_annot_dir.exists() and coco_annot_dir != ANNOTATIONS_DIR:
        shutil.rmtree(coco_annot_dir)

    print(f"\n=== Person detection results (2 files) ===")
    PERSON_DET_DIR.mkdir(parents=True, exist_ok=True)
    print("  NOT AVAILABLE for direct download.")
    print("  These files are hosted on OneDrive/Google Drive per mmpose docs.")
    print("  Download manually from the HRNet repo and place in:")
    print(f"    {PERSON_DET_DIR}/")
    print("  Sources:")
    print("    - https://github.com/HRNet/HigherHRNet-Human-Pose-Estimation")
    print("    - https://connecthkuhk-my.sharepoint.com/:u:/g/personal/js20_connect_hku_hk/EQuxJ51ZSXVPv6EeGnLT65YBvkaVQLAMRYW6pnk6sobfPA?e=jjV2u4")

    print("  COCO dataset download complete")


def main():
    parser = argparse.ArgumentParser(description="Download all external files for the RTMDet/RTMW TensorRT conversion project")
    parser.add_argument("--force", action="store_true", help="Re-download even if files exist")
    parser.add_argument("--skip-checkpoints", action="store_true", help="Skip checkpoint downloads")
    parser.add_argument("--skip-coco", action="store_true", help="Skip COCO dataset downloads")
    args = parser.parse_args()

    print("mmlabs-model-converter — File Downloader")
    print("=" * 50)

    if not args.skip_checkpoints:
        download_checkpoints(args.force)
    else:
        print("\n=== Checkpoints: SKIPPED ===")

    if not args.skip_coco:
        download_coco(args.force)
    else:
        print("\n=== COCO dataset: SKIPPED ===")

    print()
    print(REFERENCE_ONNX_INFO)
    print("All automated downloads complete.")


if __name__ == "__main__":
    main()
