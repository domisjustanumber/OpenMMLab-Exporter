"""The sidecar writer, the input B writer and the payload files of the hand-over (ADR-6HJD)."""

from pathlib import Path

# The checkouts at the two commits of the pass (ADR-D54Y).
CHECKOUTS = Path("../freemocap-project/worktrees/more-models")
SPECS = CHECKOUTS / "skellyspecs"
HOST = CHECKOUTS / "skellytracker"
