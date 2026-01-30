"""Feature extraction utilities for URL and text analysis in phishing detection."""

from __future__ import annotations

import re
from typing import Dict, Optional

from .utils import URL_SHORTENERS


# Regex pattern to match URLs, domains, and IP addresses in text
URL_PATTERN = re.compile(
    r"""
    (?:
        (https?:\/\/|www\.)                                  # protocol or www
        [^\s<>"]+                                            # the rest of the URL
    )
    |
    (?:[a-zA-Z0-9-]+\.)+[a-zA-Z]{2,}(?:\/[^\s<>"]*)?         # bare domains with optional paths
    |
    (?:\d{1,3}\.){3}\d{1,3}(?::\d+)?(?:\/[^\s<>"]*)?         # IP addresses with optional port and path
    |
    (?:[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?\.)+[a-zA-Z]{2,}(?:\/[^\s<>"]*)?  # multi-hyphen domains
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Keywords commonly used in phishing messages to create urgency
URGENCY_KEYWORDS = [
    "urgent",
    "immediately",
    "now",
    "hurry",
    "limited time",
    "expires",
    "verify",
    "confirm",
    "account",
    "password",
    "security",
    "suspicious",
    "unauthorized",
    "locked",
    "blocked",
]

# Keywords related to financial transactions often used in phishing
FINANCIAL_KEYWORDS = [
    "bank",
    "payment",
    "money",
    "transfer",
    "credit",
    "debit",
    "card",
    "account",
    "balance",
    "transaction",
    "invoice",
    "refund",
]


def extract_url(text: str) -> Optional[str]:
    """
    Extract the first URL or domain-like pattern from text.

    Args:
        text: Input text string to search for URLs.

    Returns:
        Extracted URL string with protocol prefix, or None if no URL found.
    """
    if not text:
        return None

    match = URL_PATTERN.search(text)
    if not match:
        return None

    url = match.group(0)

    # Normalize URL by adding protocol if missing
    if url.startswith("www."):
        url = f"http://{url}"
    elif not url.lower().startswith(("http://", "https://")):
        url = f"http://{url}"

    # Remove trailing punctuation that might have been captured
    return url.rstrip(").,!?\"'")


def extract_url_features(url: str) -> Dict[str, int]:
    """
    Extract handcrafted features from a URL string.

    Args:
        url: URL string to extract features from.

    Returns:
        Dictionary containing extracted URL features:
        - url_length: Length of the URL
        - dot_count: Number of dots in the URL
        - is_shortener: 1 if URL contains a known URL shortener, 0 otherwise
        - has_ip: 1 if URL contains an IP address, 0 otherwise
        - special_char_count: Count of special characters in the URL
    """
    features: Dict[str, int] = {
        "url_length": 0,
        "dot_count": 0,
        "is_shortener": 0,
        "has_ip": 0,
        "special_char_count": 0,
    }

    if not url:
        return features

    features["url_length"] = len(url)
    features["dot_count"] = url.count(".")

    # Check if URL contains any known URL shortener service
    features["is_shortener"] = (
        1 if any(shortener in url.lower() for shortener in URL_SHORTENERS) else 0
    )

    # Check for IP address pattern (e.g., 192.168.1.1)
    ip_pattern = r"\b(?:\d{1,3}\.){3}\d{1,3}\b"
    features["has_ip"] = 1 if re.search(ip_pattern, url) else 0

    # Count special characters that might indicate suspicious URLs
    special_chars = "!@#$%^&*()_+-=[]{}|;:,.<>?"
    features["special_char_count"] = sum(1 for char in url if char in special_chars)

    return features


def extract_text_features(text: str) -> Dict[str, int]:
    """
    Extract features from the textual part of a Telegram message.

    Args:
        text: Input text string to extract features from.

    Returns:
        Dictionary containing extracted text features:
        - text_length: Length of the text
        - urgency_keywords: Count of urgency-related keywords found
        - financial_keywords: Count of financial-related keywords found
        - has_phone: 1 if phone number pattern found, 0 otherwise
        - has_email: 1 if email pattern found, 0 otherwise
        - excessive_punctuation: 1 if more than 3 exclamation/question marks, 0 otherwise
    """
    if not text:
        text = ""

    features: Dict[str, int] = {}
    features["text_length"] = len(text)

    # Count urgency-related keywords
    features["urgency_keywords"] = sum(
        1 for keyword in URGENCY_KEYWORDS if keyword.lower() in text.lower()
    )

    # Count financial-related keywords
    features["financial_keywords"] = sum(
        1 for keyword in FINANCIAL_KEYWORDS if keyword.lower() in text.lower()
    )

    # Check for phone number pattern (e.g., 123-456-7890 or 123.456.7890)
    phone_pattern = r"\b\d{3}[-.]?\d{3}[-.]?\d{4}\b"
    features["has_phone"] = 1 if re.search(phone_pattern, text) else 0

    # Check for email pattern
    email_pattern = r"[\w\.-]+@[\w\.-]+\.\w+"
    features["has_email"] = 1 if re.search(email_pattern, text) else 0

    # Check for excessive punctuation (common in phishing messages)
    features["excessive_punctuation"] = (
        1 if sum(1 for c in text if c in "!?") > 3 else 0
    )

    return features


__all__ = ["extract_url", "extract_url_features", "extract_text_features"]

