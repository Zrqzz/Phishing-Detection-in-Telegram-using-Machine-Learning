"""Text and URL preprocessing utilities for feature extraction."""

from __future__ import annotations

import re
from urllib.parse import urlparse


def clean_text(text: str) -> str:
    """
    Normalize whitespace and trim text.

    Args:
        text: Input text string to clean.

    Returns:
        Cleaned text with normalized whitespace and trimmed edges.
    """
    return re.sub(r"\s+", " ", text or "").strip()


def normalize_domain(domain: str) -> str:
    """
    Normalize a domain name for consistent comparisons.

    Args:
        domain: Domain name string to normalize.

    Returns:
        Normalized domain in lowercase, with "www." prefix removed if present.
    """
    normalized = (domain or "").lower().strip()
    if normalized.startswith("www."):
        normalized = normalized[4:]
    return normalized


def extract_domain_from_url(url: str) -> str:
    """
    Extract and normalize the domain component from a URL.

    Args:
        url: URL string to extract domain from.

    Returns:
        Normalized domain name, or empty string if URL is invalid.
    """
    if not url:
        return ""
    parsed = urlparse(url)
    candidate = parsed.netloc or parsed.path or url
    return normalize_domain(candidate)


__all__ = ["clean_text", "normalize_domain", "extract_domain_from_url"]

