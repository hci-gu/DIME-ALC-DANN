import pytest
import torch

from utils.checkpoint import new_checkpoint_path, save_checkpoint


def test_checkpoint_collision_preserves_original(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = new_checkpoint_path("same/run")
    competing_path = new_checkpoint_path("same run")
    assert competing_path == path

    save_checkpoint({"epoch": 1}, path)

    with pytest.raises(FileExistsError, match="Use a different run name"):
        new_checkpoint_path("same run")
    with pytest.raises(FileExistsError):
        save_checkpoint({"epoch": 2}, competing_path)
    assert torch.load(path, weights_only=True) == {"epoch": 1}


def test_failed_checkpoint_save_leaves_path_available(tmp_path, monkeypatch):
    path = tmp_path / "checkpoint.pth"

    def fail_save(checkpoint, output):
        output.write(b"partial")
        raise OSError("failed to write checkpoint")

    with monkeypatch.context() as patch:
        patch.setattr(torch, "save", fail_save)
        with pytest.raises(OSError, match="failed to write checkpoint"):
            save_checkpoint({}, path)

    assert not path.exists()
    save_checkpoint({"epoch": 1}, path)
    assert torch.load(path, weights_only=True) == {"epoch": 1}
