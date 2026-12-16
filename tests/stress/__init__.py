"""Opt-in LORRAX stress, performance, and memory-workspace regression suite.

Excluded from everyday ``pytest`` runs via ``norecursedirs`` in ``pyproject.toml``.
Invoke explicitly with ``pytest tests/stress`` (or filter via ``-m stress_cpu`` /
``-m stress_gpu``).
"""
