"""The sidecar writer, the input B writer and the payload files of the hand-over (ADR-XT22)."""

from pathlib import Path

# The checkouts at the two commits of the pass (ADR-30H0).
CHECKOUTS = Path("../freemocap-project/worktrees/more-models")
# A clone at the pinned commit: the shared checkout above moves during the pass.
SPECS = Path("temp/pins/skellyspecs")
HOST = CHECKOUTS / "skellytracker"
