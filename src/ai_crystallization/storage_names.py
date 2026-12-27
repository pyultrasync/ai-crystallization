"""The one mapping from a route name to the name it is stored under on disk."""

from __future__ import annotations

import hashlib
import string

_PLAIN = frozenset(string.ascii_lowercase + string.digits + "_-.")
_MAX_PLAIN = 200  # leaves room for a file suffix within the usual limit of 255 bytes
_MAX_READABLE = 40


def path_component(route_key: str) -> str:
    """One file or folder name for `route_key`, never shared with another route name.

    A short name of lower-case ASCII letters, digits, "_", "-" and inner dots is its own on-disk
    name. Any other name becomes "<readable part>~<SHA-256 of the name>". A plain name never
    contains "~", and no two results differ only in letter case. The mapping cannot be reversed:
    the route name itself is kept in the stored rows.
    """
    if (
        0 < len(route_key) <= _MAX_PLAIN
        and _PLAIN.issuperset(route_key)
        and route_key[0] != "."
        and route_key[-1] != "."
    ):
        return route_key
    readable = "".join(c if c in _PLAIN else "_" for c in route_key[:_MAX_READABLE].lower())
    digest = hashlib.sha256(route_key.encode("utf-8", "surrogatepass")).hexdigest()
    return f"{readable.strip('.')}~{digest}"
