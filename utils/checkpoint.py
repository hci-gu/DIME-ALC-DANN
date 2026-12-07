from pathlib import Path

import torch


def new_checkpoint_path(run_name: str, prefix: str = "") -> Path:
    filename = run_name.replace(" ", "_").replace("/", "_").replace("\\", "_")
    path = Path("weights") / f"{prefix}{filename}.pth"
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Checkpoint already exists at {path}. Use a different run name.")
    return path


def save_checkpoint(checkpoint: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation also protects against another run claiming the path after the check.
    output = path.open("xb")
    try:
        with output:
            torch.save(checkpoint, output)
    except BaseException:
        path.unlink()
        raise
