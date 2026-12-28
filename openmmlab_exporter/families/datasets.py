"""The licence records of the training datasets, and the ``license`` block of a sidecar (ADR-EJF8 item 8).

The license pages were read on 2026-11-06. The intake of each family gives the source of each record.
"""

MODEL = {"id": "Apache-2.0", "url": "https://github.com/open-mmlab/mmpose/blob/v1.3.2/LICENSE"}
DATASETS = {
    "COCO 2017 (train2017, person annotations)": {
        "url": "https://cocodataset.org/",
        "license": {"id": "CC-BY-4.0 AND LicenseRef-COCO-Images", "url": "https://cocodataset.org/#termsofuse"},
    },
    "Human-Art": {
        "url": "https://idea-research.github.io/HumanArt/",
        "license": {"id": "CC-BY-NC-SA-4.0", "url": "https://docs.google.com/document/d/19j-6GFOCYBDU4CxwRSKgORndse_j5iHGK0RCJ2TvXNQ/edit?usp=sharing"},
    },
    "COCO-WholeBody": {
        "url": "https://github.com/jin-s13/COCO-WholeBody",
        "license": {"id": "CC-BY-NC-4.0 AND LicenseRef-COCO-Images", "url": "https://github.com/jin-s13/COCO-WholeBody#terms-of-use"},
    },
    "AI Challenger (human keypoint)": {
        "url": "https://arxiv.org/abs/1711.06475",
        "license": {"id": "unknown", "unknown_reason": (
            "Checked 2026-11-06: challenger.ai is offline. The archived challenger.ai/terms (2018-08-11) is the "
            "contestant registration agreement (竞赛选手报名协议). Its 第三条 §1 keeps all rights in the provided images and"
            " data for the organiser, unless the separate dataset download agreement says otherwise. §2 asks for "
            "a fee when results depend on the base data. §3 allows use of the base data only for non-commercial "
            "research or teaching. The dataset download agreement (/terms/data) has no Wayback copy. The archived"
            " challenger.ai/dataset/keypoint (2019-06-23) does not hold the agreement text. GitHub "
            "AIChallenger/AI_Challenger_2017 has no license. arXiv 1711.06475 has no license statement and says "
            "the images were collected from Internet search engines. A web search found no copy of the download "
            "agreement.")},
    },
    "CrowdPose": {
        "url": "https://github.com/Jeff-sjtu/CrowdPose",
        "license": {"id": "unknown", "unknown_reason": (
            "Checked 2026-11-06: the GitHub Jeff-sjtu/CrowdPose README has no license section and no terms for "
            "the Google Drive download. The repository has no LICENSE file on master or main. arXiv 1812.00324 "
            "has no license statement. The images come from COCO, MPII and AI Challenger. Secondary sources "
            "disagree and are not used: arXiv 2606.07053 (TrioPose) says \"CC BY 4.0 ... non-commercial\", Roboflow"
            " says CC BY 4.0, hyper.ai says \"Other\".")},
    },
    "MPII Human Pose": {
        "url": "https://www.mpi-inf.mpg.de/departments/computer-vision-and-machine-learning/software-and-datasets/mpii-human-pose-dataset",
        "license": {"id": "BSD-2-Clause AND LicenseRef-MPII-Images", "url": "https://www.mpi-inf.mpg.de/departments/computer-vision-and-machine-learning/software-and-datasets/mpii-human-pose-dataset/download"},
    },
    "sub-JHMDB": {
        "url": "https://is.mpg.de/code/jhmdb-joint-annotated-human-motion-data-base",
        "license": {"id": "unknown", "unknown_reason": (
            "Checked 2026-11-06: the MPI-IS page is.mpg.de/code/jhmdb-joint-annotated-human-motion-data-base "
            "(archived 2026-06-17; the live page is behind a bot wall) gives only 'licence_type: PS:License 1.0'."
            " That label is a department-wide website label with no published text. MPI-IS also puts it on MIT "
            "(HMR), BSD-2-Clause (Monocle) and SMPL-type non-commercial items. jhmdb.is.tue.mpg.de refuses "
            "connections, and its archived pages have no license text. The videos come from HMDB51. The Brown "
            "HMDB page says CC BY 4.0, and the clips come from commercial films and YouTube.")},
    },
    "Halpe-FullBody": {
        "url": "https://github.com/Fang-Haoshu/Halpe-FullBody",
        "license": {"id": "unknown", "unknown_reason": (
            "Checked 2026-11-06: the GitHub Fang-Haoshu/Halpe-FullBody README has no license, only a citation "
            "request. The repository has no LICENSE file on master or main. A web search found no license. The "
            "images are HICO-DET train2015. The HICO-DET site websites.umich.edu/~ywchao/hico/ shows a bot wall. "
            "The archived www-personal.umich.edu/~ywchao/hico/ (HTTP 200, 2016 to 2022-04-05) and the HICO-DET "
            "paper arXiv 1702.05448 have no license text. The Halpe paper arXiv 2211.03375 says the HICO-DET "
            "images carry an unversioned 'Creative Common license' and that the dataset is released through "
            "MVIG-SJTU/AlphaPose. AlphaPose is licensed for non-commercial use, but its LICENSE covers the "
            "software. HAKE (MIT) does not hold the Halpe data.")},
    },
    "PoseTrack18": {
        "url": "https://posetrack.net/",
        "license": {"id": "CC-BY-NC-4.0", "url": "https://creativecommons.org/licenses/by-nc/4.0/"},
    },
    "UBody": {
        "url": "https://osx-ubody.github.io/",
        "license": {"id": "CC-BY-NC-SA-4.0 AND LicenseRef-UBody-Media", "url": "https://docs.google.com/document/d/1R-nn6qguO0YDkPKBleZ8NyrqGrjLXfJ7AQTTsATMYZc/edit?usp=sharing"},
    },
    "WFLW": {
        "url": "https://github.com/wywu/LAB",
        "license": {"id": "unknown", "unknown_reason": (
            "Checked 2026-11-06: the official page wywu.github.io/projects/LAB/WFLW.html returns 404, and its "
            "archived copies (2019-10-21, 2026-09-30) have no license. The GitHub wywu/LAB README has no dataset "
            "license. wywu/LAB LICENSE is the Caffe BSD license of the code. The images come from WIDER FACE, "
            "whose page shuoyang1213.me/WIDERFACE says \"Creative Common License (cc by-nc-nd)\" with no version.")},
    },
    "300W": {
        "url": "https://ibug.doc.ic.ac.uk/resources/300-W/",
        "license": {"id": "LicenseRef-300W-Research-Only", "url": "https://ibug.doc.ic.ac.uk/resources/300-W/"},
    },
    "COFW": {
        "url": "https://data.caltech.edu/records/bc0bf-nc666",
        "license": {"id": "CC-BY-4.0 AND LicenseRef-COFW-LFPW-Images", "url": "https://data.caltech.edu/records/bc0bf-nc666"},
    },
    "LaPa": {
        "url": "https://github.com/JDAI-CV/lapa-dataset",
        "license": {"id": "LicenseRef-LaPa-NonCommercial", "url": "https://github.com/JDAI-CV/lapa-dataset#license"},
    },
    "InterHand2.6M": {
        "url": "https://mks0601.github.io/InterHand2.6M/",
        "license": {"id": "CC-BY-NC-4.0", "url": "https://github.com/facebookresearch/InterHand2.6M/blob/main/LICENSE"},
    },
    "COCO 2017 (person keypoints)": {
        "url": "https://cocodataset.org/",
        "license": {"id": "CC-BY-4.0 AND LicenseRef-COCO-Images", "url": "https://cocodataset.org/#termsofuse"},
    },
    "ImageNet-1k (ILSVRC 2012)": {
        "url": "https://image-net.org/",
        "license": {"id": "LicenseRef-ImageNet-Terms-of-Access", "url": "https://image-net.org/download.php"},
    },
}


def license_block(*names: str, pretraining: tuple = ()) -> dict:
    """The block with one record for each dataset name, in this order. A name of ``pretraining`` has that use."""
    return {"model": MODEL, "training_data": [
        {"name": n, "url": DATASETS[n]["url"], "use": "pretraining" if n in pretraining else "training", "license": DATASETS[n]["license"]}
        for n in names]}
