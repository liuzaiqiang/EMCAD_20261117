"""Default locations for assets shared across project checkouts."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SHARED_ROOT = PROJECT_ROOT.joinpath("..", "..", "..", "..").resolve()
DEFAULT_DATA_DIR = SHARED_ROOT / "data"


def resolve_busi_dataset_root(data_root):
    """Resolve a prepared BUSI root, including the older nested layout."""
    root = Path(data_root).resolve()
    legacy_root = root / "BUSI"
    if not (root / "manifest.csv").is_file() and (legacy_root / "manifest.csv").is_file():
        return legacy_root.resolve()
    return root
