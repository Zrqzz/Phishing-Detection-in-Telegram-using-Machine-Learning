"""Utility functions and constants for the ML module."""

from __future__ import annotations

from pathlib import Path
from typing import List, Union

# Path constants
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_ROOT / "dataset"
LOG_DIR = PROJECT_ROOT / "logs"
MODEL_FILE = Path(__file__).resolve().parent / "models" / "rf_phishing_model.pkl"
DATASET_FILE = DATASET_DIR / "Phishing dataset.csv"


# Domain lists for filtering
BLACKLIST: List[str] = ["bit.ly", "tinyurl.com", "t.co", "goo.gl"]
WHITELIST: List[str] = ["google.com", "github.com", "wikipedia.org", "nytimes.com"]

# Known URL shortener services (commonly used in phishing)
URL_SHORTENERS: List[str] = [
    "bit.ly",
    "tinyurl.com",
    "goo.gl",
    "t.co",
    "is.gd",
    "cli.gs",
    "ow.ly",
    "yfrog.com",
    "migre.me",
    "ff.im",
    "tiny.cc",
    "url4.eu",
    "tr.im",
    "twit.ac",
    "su.pr",
    "twurl.nl",
    "snipurl.com",
    "short.to",
    "BudURL.com",
    "ping.fm",
    "post.ly",
    "Just.as",
    "bkite.com",
    "snipr.com",
    "fic.kr",
    "loopt.us",
    "doiop.com",
    "twitthis.com",
    "htxt.it",
    "alturl.com",
    "tiny.pl",
]


def resolve_path(*parts: Union[str, Path]) -> Path:
    """
    Resolve a path relative to the project root.

    Args:
        *parts: Path components to join.

    Returns:
        Resolved absolute Path object.
    """
    return Path(PROJECT_ROOT.joinpath(*parts)).resolve()


def get_dataset_path(filename: str) -> Path:
    """
    Return the absolute path to a dataset file.

    Args:
        filename: Name of the dataset file.

    Returns:
        Resolved absolute Path to the dataset file.
    """
    return (DATASET_DIR / filename).resolve()


def ensure_directory(path: Path) -> Path:
    """
    Create a directory if it does not exist and return it.

    Args:
        path: Path to the directory to ensure exists.

    Returns:
        The same Path object (for chaining).
    """
    path.mkdir(parents=True, exist_ok=True)
    return path


__all__ = [
    "PROJECT_ROOT",
    "DATASET_DIR",
    "LOG_DIR",
    "MODEL_FILE",
    "DATASET_FILE",
    "BLACKLIST",
    "WHITELIST",
    "URL_SHORTENERS",
    "resolve_path",
    "get_dataset_path",
    "ensure_directory",
]

