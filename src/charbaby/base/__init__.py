"""Pluggable base mesh adapters for charbaby."""

from charbaby.base.manifest import AdapterRegistry, BaseMeshAdapter, CustomBaseMeshAdapter, DEFAULT_REGISTRY
from charbaby.base.mpfb2_hd_adapter import MPFB2HDAdapter
from charbaby.base.vitruvian_cc0_adapter import VitruvianCC0Adapter

__all__ = [
    "AdapterRegistry",
    "BaseMeshAdapter",
    "CustomBaseMeshAdapter",
    "DEFAULT_REGISTRY",
    "MPFB2HDAdapter",
    "VitruvianCC0Adapter",
]
