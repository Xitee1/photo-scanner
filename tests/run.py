"""Run the tests. If only a few fail, they run once more, one after the other."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

MOST = 3  # with more of them, something is really broken


def main() -> int:
    with tempfile.TemporaryDirectory() as folder:
        # pytest itself notes there what has failed.
        command = ["pytest", "-n", "auto", "--maxprocesses", "4", "--durations=0"]
        code = subprocess.run([*command, "-o", f"cache_dir={folder}"]).returncode
        if code != pytest.ExitCode.TESTS_FAILED:
            return code
        failed = list(json.loads(Path(folder, "v/cache/lastfailed").read_text()))
    # If a file could not be read, the tests in the others have not run either.
    if not 1 <= len(failed) <= MOST or not all("::" in name for name in failed):
        return code
    passed, failed_again = [], []
    for name in failed:
        print(f"\nRun again: {name}", flush=True)
        again = subprocess.run(["pytest", "-p", "no:cacheprovider", name]).returncode
        (failed_again if again else passed).append(name)
    print()
    if passed:
        # GitHub shows it at the top of the run.
        names = ", ".join(passed).replace("%", "%25")
        print(f"::warning::Failed at first and passed when run again: {names}")
    if failed_again:
        print(f"Failed at first and failed when run again: {', '.join(failed_again)}")
    return code if failed_again else 0


if __name__ == "__main__":
    sys.exit(main())
