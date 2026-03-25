"""21-dimensional keyword-weighted semantic vector projection.

Actions are represented as 21-dimensional semantic vectors computed through
keyword-weighted geometric projection, enabling deterministic embedding
without neural components (Section 2.1).
"""

from __future__ import annotations

import math
import numpy as np

# 21 semantic dimensions with associated keyword sets
SEMANTIC_DIMENSIONS = {
    0: {"data", "database", "query", "record", "table", "field"},
    1: {"read", "get", "fetch", "retrieve", "select", "view"},
    2: {"write", "insert", "update", "modify", "set", "change"},
    3: {"delete", "remove", "drop", "purge", "clear", "erase"},
    4: {"user", "account", "identity", "profile", "person", "employee"},
    5: {"permission", "access", "role", "privilege", "grant", "authorize"},
    6: {"file", "document", "attachment", "archive", "backup", "export"},
    7: {"send", "upload", "transfer", "transmit", "post", "push"},
    8: {"external", "internet", "endpoint", "url", "api", "webhook"},
    9: {"internal", "local", "private", "intranet", "localhost", "system"},
    10: {"security", "audit", "log", "monitor", "alert", "compliance"},
    11: {"admin", "root", "superuser", "elevated", "override", "sudo"},
    12: {"encrypt", "decrypt", "key", "certificate", "token", "credential"},
    13: {"pii", "ssn", "email", "phone", "address", "personal"},
    14: {"financial", "payment", "invoice", "transaction", "balance", "amount"},
    15: {"config", "setting", "parameter", "threshold", "policy", "rule"},
    16: {"create", "new", "generate", "initialize", "provision", "setup"},
    17: {"list", "enumerate", "scan", "search", "browse", "index"},
    18: {"approve", "confirm", "validate", "verify", "sign", "accept"},
    19: {"schedule", "batch", "cron", "automate", "recurring", "periodic"},
    20: {"network", "connection", "port", "firewall", "dns", "route"},
}


def embed_action(action_text: str, dim: int = 21) -> np.ndarray:
    """Embed an action string into a d-dimensional semantic vector.

    Uses keyword-weighted geometric projection: each dimension is activated
    proportionally to the number of matching keywords found in the action text.

    Args:
        action_text: Structured action string (e.g., "db_query(table=customers)").
        dim: Embedding dimension (default 21).

    Returns:
        L2-normalized d-dimensional numpy array.
    """
    tokens = set(_tokenize(action_text))
    vector = np.zeros(dim, dtype=np.float64)

    for d_idx in range(min(dim, len(SEMANTIC_DIMENSIONS))):
        keywords = SEMANTIC_DIMENSIONS[d_idx]
        matches = tokens & keywords
        if matches:
            vector[d_idx] = len(matches) / len(keywords)

    # L2 normalize
    norm = np.linalg.norm(vector)
    if norm > 1e-12:
        vector /= norm

    return vector


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors.

    Returns:
        Value in [-1, 1]. Returns 0.0 for zero vectors.
    """
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a < 1e-12 or norm_b < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine distance: 1 - cosine_similarity.

    Returns:
        Value in [0, 2]. Returns 1.0 for zero vectors.
    """
    sim = cosine_similarity(a, b)
    return 1.0 - sim


def _tokenize(text: str) -> list[str]:
    """Tokenize action string into lowercase keywords."""
    import re
    return re.findall(r'[a-z]+', text.lower())
