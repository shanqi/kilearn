"""Test helpers, as `kilearn.testing` is kilearn's: kilearn-cloud's own tests use them, and a project's tests may too;
nothing at run time does.

- `isolated_providers`: the providers a target may name (`register_provider`) as they are, back after the block.
"""
from __future__ import annotations

import contextlib

import kilearn_cloud

__all__ = ['isolated_providers']


@contextlib.contextmanager
def isolated_providers():
    """The providers a target may name, and who registered which, as they are now, back in place after the block: a
    provider the block registers lasts for the block, not for the process. In place, so code that reads the tables,
    wherever it lives, reads the same objects throughout (kilearn.testing's `restored`, which kilearn-cloud cannot
    import: it does not depend on kilearn)."""
    tables = (kilearn_cloud._PROVIDERS, kilearn_cloud._REGISTERED_PROVIDERS)
    kept = [dict(table) for table in tables]  # name -> scheme, name -> who: flat tables of strings
    try:
        yield
    finally:
        for table, before in zip(tables, kept):
            table.clear()
            table.update(before)
