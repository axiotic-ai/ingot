"""Forge submit wrapper (stub).

SPEC §12 lists ``scripts/forge_launch.py`` as a thin forge submit wrapper. The
sibling ``chronos`` repo doesn't ship one yet (only ``train.py``, ``eval.py``,
``sweep.py``), so there's no canonical pattern to mirror.

This file is a placeholder that fails loudly until the real launcher pattern
lands. When the chronos forge_launch ships, replicate its structure here and
substitute ``chronos`` -> ``ingot`` in module paths.

Usage (intended)::

    uv run python scripts/forge_launch.py configs/byte_b0.yaml
"""

from __future__ import annotations

import sys

# TODO(L4): replace this stub with the real forge submit wrapper once chronos
# defines the canonical pattern. Mirror chronos/scripts/forge_launch.py and
# rewrite import paths chronos.* -> ingot.*.


def main() -> int:
    """Stub entry point. Exits 1 with a pointer to the chronos repo."""
    sys.stderr.write(
        "forge: scripts/forge_launch.py needs the actual forge launcher pattern; "
        "see chronos for reference (no launcher exists there yet either; revisit at L4).\n"
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
