"""Run the standalone end-to-end autonomous-driving experiment."""

import subprocess
import sys
from pathlib import Path


def main() -> None:
    project_root = Path(__file__).resolve().parent
    experiment = (
        project_root
        / "experiments"
        / "end_to_end_autonomous_driving.py"
    )

    subprocess.run(
        [sys.executable, str(experiment)],
        check=True,
    )


if __name__ == "__main__":
    main()
