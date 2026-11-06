"""The ``license`` block of the ``rtmw-wholebody133.yaml`` sidecar.

This module uses ASD-STE100 Simplified Technical English.

The fields follow skellytracker ADR-SE3Y (section ``common.license``, draft) item 2. The values come
from the license research of 2026-11-06 and the rulings of the user on that date
(ADR-EC75). ``README.md`` of this package has the dataset table, under "License and training
data". All five sizes share this block: the five configs have the same 14 datasets, and the union
of the start chains is the same for each size.

- ``model``: the weights carry the license of the repository, ``Apache-2.0`` (mmpose v1.3.2
  ``LICENSE``). OpenMMLab gives no separate license for the weights.
- ``training_data``: the 14 Cocktail14 datasets of the configs (``use: training``), then COCO 2017
  person keypoints and ImageNet-1k of the start checkpoints (``use: pretraining``).
- A distillation teacher counts as a start checkpoint (user ruling Q4). Where the name of a
  checkpoint and its config disagree, the list holds the union of both dataset sets (user ruling
  Q5). Neither rule adds a dataset to this list.
- COCO-WholeBody is ``CC-BY-NC-4.0 AND LicenseRef-COCO-Images`` (user ruling Q2). COFW is
  ``CC-BY-4.0 AND LicenseRef-COFW-LFPW-Images``: its training split holds 845 LFPW faces (user ruling
  Q11).
- Five datasets are ``unknown``: AI Challenger, CrowdPose, sub-JHMDB (user ruling Q6), Halpe-FullBody
  and WFLW. Each reason names each source checked and the date.

No dataset of the list is fully permissive. Thus the training data does not clear the model for
commercial use, although the weights are ``Apache-2.0``.
"""

from __future__ import annotations

import copy
from typing import Any

MMPOSE_LICENSE_URL = "https://github.com/open-mmlab/mmpose/blob/v1.3.2/LICENSE"
COCO_TERMS_URL = "https://cocodataset.org/#termsofuse"

AI_CHALLENGER_REASON = (
    "Checked 2026-11-06: challenger.ai is offline. The archived challenger.ai/terms (2018-08-11) "
    "is the contestant registration agreement (竞赛选手报名协议). Its 第三条 §1 keeps all rights in the "
    "provided images and data for the organiser, unless the separate dataset download agreement "
    "says otherwise. §2 asks for a fee when results depend on the base data. §3 allows use of the "
    "base data only for non-commercial research or teaching. The dataset download agreement "
    "(/terms/data) has no Wayback copy. The archived challenger.ai/dataset/keypoint (2019-06-23) "
    "does not hold the agreement text. GitHub AIChallenger/AI_Challenger_2017 has no license. "
    "arXiv 1711.06475 has no license statement and says the images were collected from Internet "
    "search engines. A web search found no copy of the download agreement."
)

CROWDPOSE_REASON = (
    "Checked 2026-11-06: the GitHub Jeff-sjtu/CrowdPose README has no license section and no "
    "terms for the Google Drive download. The repository has no LICENSE file on master or main. "
    "arXiv 1812.00324 has no license statement. The images come from COCO, MPII and AI "
    "Challenger. Secondary sources disagree and are not used: arXiv 2606.07053 (TrioPose) says "
    '"CC BY 4.0 ... non-commercial", Roboflow says CC BY 4.0, hyper.ai says "Other".'
)

SUB_JHMDB_REASON = (
    "Checked 2026-11-06: the MPI-IS page "
    "is.mpg.de/code/jhmdb-joint-annotated-human-motion-data-base (archived 2026-06-17; the live "
    "page is behind a bot wall) gives only 'licence_type: PS:License 1.0'. That label is a "
    "department-wide website label with no published text. MPI-IS also puts it on MIT (HMR), "
    "BSD-2-Clause (Monocle) and SMPL-type non-commercial items. jhmdb.is.tue.mpg.de refuses "
    "connections, and its archived pages have no license text. The videos come from HMDB51. The "
    "Brown HMDB page says CC BY 4.0, and the clips come from commercial films and YouTube."
)
"""User ruling Q6: ``unknown``. "PS:License 1.0" has no published text."""

HALPE_REASON = (
    "Checked 2026-11-06: the GitHub Fang-Haoshu/Halpe-FullBody README has no license, only a "
    "citation request. The repository has no LICENSE file on master or main. A web search found "
    "no license. The images are HICO-DET train2015. The HICO-DET site "
    "websites.umich.edu/~ywchao/hico/ shows a bot wall. The archived "
    "www-personal.umich.edu/~ywchao/hico/ (HTTP 200, 2016 to 2022-04-05) and the HICO-DET paper "
    "arXiv 1702.05448 have no license text. The Halpe paper arXiv 2211.03375 says the HICO-DET "
    "images carry an unversioned 'Creative Common license' and that the dataset is released "
    "through MVIG-SJTU/AlphaPose. AlphaPose is licensed for non-commercial use, but its LICENSE "
    "covers the software. HAKE (MIT) does not hold the Halpe data."
)

WFLW_REASON = (
    "Checked 2026-11-06: the official page wywu.github.io/projects/LAB/WFLW.html returns 404, and "
    "its archived copies (2019-10-21, 2026-09-30) have no license. The GitHub wywu/LAB README "
    "has no dataset license. wywu/LAB LICENSE is the Caffe BSD license of the code. The images "
    'come from WIDER FACE, whose page shuoyang1213.me/WIDERFACE says "Creative Common License (cc '
    'by-nc-nd)" with no version.'
)


def _dataset(name: str, url: str, use: str, license_id: str, *, license_url: str | None = None,
             unknown_reason: str | None = None) -> dict[str, Any]:
    license_object: dict[str, Any] = {"id": license_id}
    if license_url is not None:
        license_object["url"] = license_url
    if unknown_reason is not None:
        license_object["unknown_reason"] = unknown_reason
    return {"name": name, "url": url, "use": use, "license": license_object}


_MPII_URL = ("https://www.mpi-inf.mpg.de/departments/computer-vision-and-machine-learning/software-and-datasets/"
             "mpii-human-pose-dataset")
_HUMAN_ART_LICENSE_URL = "https://docs.google.com/document/d/19j-6GFOCYBDU4CxwRSKgORndse_j5iHGK0RCJ2TvXNQ/edit?usp=sharing"
_UBODY_LICENSE_URL = "https://docs.google.com/document/d/1R-nn6qguO0YDkPKBleZ8NyrqGrjLXfJ7AQTTsATMYZc/edit?usp=sharing"
_COFW_URL = "https://data.caltech.edu/records/bc0bf-nc666"
_300W_URL = "https://ibug.doc.ic.ac.uk/resources/300-W/"
# jhmdb.is.tue.mpg.de does not answer (SUB_JHMDB_REASON). The MPI-IS page of the dataset is live.
_SUB_JHMDB_URL = "https://is.mpg.de/code/jhmdb-joint-annotated-human-motion-data-base"

LICENSE: dict[str, Any] = {
    "model": {"id": "Apache-2.0", "url": MMPOSE_LICENSE_URL},
    "training_data": [
        # User ruling Q2: the annotations are CC-BY-NC-4.0. The images are the COCO 2017 images.
        _dataset("COCO-WholeBody", "https://github.com/jin-s13/COCO-WholeBody", "training",
                 "CC-BY-NC-4.0 AND LicenseRef-COCO-Images",
                 license_url="https://github.com/jin-s13/COCO-WholeBody#terms-of-use"),
        _dataset("AI Challenger (human keypoint)", "https://arxiv.org/abs/1711.06475", "training", "unknown",
                 unknown_reason=AI_CHALLENGER_REASON),
        _dataset("CrowdPose", "https://github.com/Jeff-sjtu/CrowdPose", "training", "unknown",
                 unknown_reason=CROWDPOSE_REASON),
        _dataset("MPII Human Pose", _MPII_URL, "training", "BSD-2-Clause AND LicenseRef-MPII-Images",
                 license_url=f"{_MPII_URL}/download"),
        _dataset("sub-JHMDB", _SUB_JHMDB_URL, "training", "unknown", unknown_reason=SUB_JHMDB_REASON),
        _dataset("Halpe-FullBody", "https://github.com/Fang-Haoshu/Halpe-FullBody", "training", "unknown",
                 unknown_reason=HALPE_REASON),
        # posetrack.net does not answer on 2026-11-06. The license comes from its About page, archived 2021-01-21.
        _dataset("PoseTrack18", "https://posetrack.net/", "training", "CC-BY-NC-4.0",
                 license_url="https://creativecommons.org/licenses/by-nc/4.0/"),
        _dataset("Human-Art", "https://idea-research.github.io/HumanArt/", "training", "CC-BY-NC-SA-4.0",
                 license_url=_HUMAN_ART_LICENSE_URL),
        _dataset("UBody", "https://osx-ubody.github.io/", "training", "CC-BY-NC-SA-4.0 AND LicenseRef-UBody-Media",
                 license_url=_UBODY_LICENSE_URL),
        _dataset("WFLW", "https://github.com/wywu/LAB", "training", "unknown", unknown_reason=WFLW_REASON),
        _dataset("300W", _300W_URL, "training", "LicenseRef-300W-Research-Only", license_url=_300W_URL),
        # User ruling Q11: the training split holds 845 LFPW faces and 500 COFW faces.
        _dataset("COFW", _COFW_URL, "training", "CC-BY-4.0 AND LicenseRef-COFW-LFPW-Images", license_url=_COFW_URL),
        _dataset("LaPa", "https://github.com/JDAI-CV/lapa-dataset", "training", "LicenseRef-LaPa-NonCommercial",
                 license_url="https://github.com/JDAI-CV/lapa-dataset#license"),
        _dataset("InterHand2.6M", "https://mks0601.github.io/InterHand2.6M/", "training", "CC-BY-NC-4.0",
                 license_url="https://github.com/facebookresearch/InterHand2.6M/blob/main/LICENSE"),
        _dataset("COCO 2017 (person keypoints)", "https://cocodataset.org/", "pretraining",
                 "CC-BY-4.0 AND LicenseRef-COCO-Images", license_url=COCO_TERMS_URL),
        _dataset("ImageNet-1k (ILSVRC 2012)", "https://image-net.org/", "pretraining",
                 "LicenseRef-ImageNet-Terms-of-Access", license_url="https://image-net.org/download.php"),
    ],
}
"""The ``license`` block of the family (skellytracker ADR-SE3Y item 2)."""

UNKNOWN_DATASETS = ("AI Challenger (human keypoint)", "CrowdPose", "sub-JHMDB", "Halpe-FullBody", "WFLW")
"""The datasets with the license id ``unknown``."""


def license_block() -> dict[str, Any]:
    """Return a copy of :data:`LICENSE`. The writer can change the copy without effect on the constant."""
    return copy.deepcopy(LICENSE)


__all__ = [
    "AI_CHALLENGER_REASON",
    "COCO_TERMS_URL",
    "CROWDPOSE_REASON",
    "HALPE_REASON",
    "LICENSE",
    "MMPOSE_LICENSE_URL",
    "SUB_JHMDB_REASON",
    "UNKNOWN_DATASETS",
    "WFLW_REASON",
    "license_block",
]
