"""Version information for the Logistics-Flow API."""

from __future__ import annotations

import sys

__version__ = "1.1.0"
__api_version__ = "v1"
__description__ = "Last-mile delivery time prediction with drift monitoring."
__author__ = "Reflective Lantern"
__license__ = "MIT"


def get_version_info() -> dict[str, str]:
    """Return a dict of version metadata for API responses."""
    return {
        "version": __version__,
        "api_version": __api_version__,
        "description": __description__,
        "python_version": sys.version.split()[0],
        "author": __author__,
        "license": __license__,
    }


__all__ = ["get_version_info", "__version__", "__api_version__", "__description__"]
