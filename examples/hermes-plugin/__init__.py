"""Example Hermes plugin entrypoint.

This file intentionally avoids importing hermes internals so the package
stays usable without a Hermes install. Wire `MnemosyneMemory` into your
agent's tool registry.
"""
from __future__ import annotations

from mnemosyne_index.adapter import (
    MEM_ADD_SCHEMA,
    MEM_SEARCH_SCHEMA,
    MnemosyneMemory,
    tool_mem_add,
    tool_mem_search,
)

__all__ = [
    "MnemosyneMemory",
    "MEM_SEARCH_SCHEMA",
    "MEM_ADD_SCHEMA",
    "tool_mem_search",
    "tool_mem_add",
]
