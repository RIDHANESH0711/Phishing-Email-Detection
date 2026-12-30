"""Feature extraction helpers for the phishing email detector."""
import re
import numpy as np

SUSPICIOUS_KEYWORDS = [
    "urgent", "verify", "suspended", "password", "click here", "act now",
    "winner", "prize", "claim", "limited time", "immediately", "credential",
    "cvv", "bank details", "unusual activity", "locked", "final warning",
    "refund", "processing fee", "one-time code", "confirm your identity"
]
URL_RE = re.compile(r"https?://[^\s<>\"']+|www\.[^\s<>\"']+", re.I)
IP_URL_RE = re.compile(r"https?://(?:\d{1,3}\.){3}\d{1,3}", re.I)
SHORTENERS = ("bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd")

def extract_features(text):
    text = str(text or "")
    lower = text.lower()
    letters = [c for c in text if c.isalpha()]
    return {
        "url_count": len(URL_RE.findall(text)),
        "suspicious_keyword_count": sum(1 for word in SUSPICIOUS_KEYWORDS if word in lower),
        "has_ip_url": int(bool(IP_URL_RE.search(text))),
        "has_short_url": int(any(domain in lower for domain in SHORTENERS)),
        "exclamation_count": text.count("!"),
        "uppercase_ratio": (sum(c.isupper() for c in letters) / len(letters)) if letters else 0.0,
        "text_length": len(text),
    }

def add_features(texts):
    import pandas as pd
    return pd.DataFrame([extract_features(t) for t in texts]).fillna(0)
