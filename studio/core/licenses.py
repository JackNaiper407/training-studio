"""License classes and resolution rules (CLAUDE.md §4, "License rules").

- Severity order: green(0) < grey(1) < yellow(2) < red(3).
- A run / trained model gets the worst class of its model and dataset.
- Training is never blocked. Exporting anything above green needs explicit confirmation.
"""

from __future__ import annotations

from typing import Literal, get_args

LicenseClass = Literal["green", "grey", "yellow", "red"]

LICENSE_CLASSES: tuple[str, ...] = get_args(LicenseClass)
SEVERITY: dict[str, int] = {c: i for i, c in enumerate(LICENSE_CLASSES)}

DESCRIPTION: dict[str, str] = {
    "green": "Commercial-safe",
    "grey": "License unknown",
    "yellow": "Copyleft or custom terms",
    "red": "Non-commercial",
}


def worst(*classes: str | None) -> LicenseClass:
    """Most restrictive class of those given. Unknown/missing counts as grey; none given is green."""
    result: str = "green"
    for c in classes:
        c = c if c in SEVERITY else "grey"
        if SEVERITY[c] > SEVERITY[result]:
            result = c
    return result  # type: ignore[return-value]


def needs_export_confirmation(license_class: str) -> bool:
    """Anything that isn't clearly commercial-safe needs an "I understand" before export."""
    return worst(license_class) != "green"
