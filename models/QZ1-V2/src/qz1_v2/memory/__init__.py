# SPDX-License-Identifier: Apache-2.0
"""Optional bounded and recurrent memory primitives for QZ1 V2."""

from .hopfield import HopfieldCache, HopfieldCacheState
from .dual_clock import DualClockConfig, DualClockRetention
from .ngram_copy import BoundedNgramCopyCache, NgramCacheState
from .sparse_bank import SparseBankDeltaMemory
from .plane_rotation import apply_rank2_plane_rotation, orthonormalize_plane
from .signed_power import signed_power_readout

__all__ = [
    "HopfieldCache",
    "HopfieldCacheState",
    "BoundedNgramCopyCache",
    "NgramCacheState",
    "SparseBankDeltaMemory",
    "DualClockConfig",
    "DualClockRetention",
    "apply_rank2_plane_rotation",
    "orthonormalize_plane",
    "signed_power_readout",
]
