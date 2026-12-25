"""The sidecar writer, the input B writer and the payload files of the hand-over (ADR-9KJ9)."""

from pathlib import Path

# The checkouts at the two commits of the pass (ADR-V01K).
CHECKOUTS = Path("../freemocap-project/worktrees/more-models")
SPECS = CHECKOUTS / "skellyspecs"
HOST = CHECKOUTS / "skellytracker"
