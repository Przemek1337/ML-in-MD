import subprocess

from dermamnist.project_paths import REPO_ROOT


def current_commit() -> str:
    try:
        sha = _git("rev-parse", "--short", "HEAD")
        has_uncommitted_changes = bool(_git("status", "--porcelain", "--untracked-files=no"))
        return sha + ("-dirty" if has_uncommitted_changes else "")
    except (OSError, subprocess.CalledProcessError):
        return ""


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()
