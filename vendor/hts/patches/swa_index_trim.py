# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 High Tech System
"""Small, dependency-free helpers for the SM120 sliding-window index path."""


def configured_swa_index_width(sliding_window: object, enabled: bool) -> int | None:
    """Return the active window width, or None when this path must stay unchanged."""
    if enabled and isinstance(sliding_window, int) and sliding_window > 0:
        return sliding_window
    return None


def trim_swa_indices(indices, width: int | None):
    """Trim a wider index tensor to the active window without changing narrow inputs."""
    if width is None or indices.shape[1] <= width:
        return indices
    return indices[:, :width].contiguous()
