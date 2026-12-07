from __future__ import annotations

import math

import torch


def unit_masks(rows: int, cols: int, height: int, width: int, *, device=None) -> torch.Tensor:
    """Return an exact, non-overlapping M x 1 x H x W pixel partition."""
    masks = torch.zeros(rows * cols, 1, height, width, device=device)
    y_edges = torch.linspace(0, height, rows + 1).round().to(torch.int64)
    x_edges = torch.linspace(0, width, cols + 1).round().to(torch.int64)
    for r in range(rows):
        for c in range(cols):
            masks[r * cols + c, :, y_edges[r] : y_edges[r + 1], x_edges[c] : x_edges[c + 1]] = 1
    if not torch.all(masks.sum(0) == 1):
        raise RuntimeError("unit masks do not form a partition")
    return masks


def coalition_mask(units: torch.Tensor, retained: torch.Tensor) -> torch.Tensor:
    """Combine selected unit masks into one 1 x H x W coalition mask."""
    if retained.numel() == 0:
        return torch.zeros_like(units[0])
    return units.index_select(0, retained).sum(0)


def sample_uniform(count: int, total: int, generator: torch.Generator) -> torch.Tensor:
    return torch.randperm(total, generator=generator)[:count]


def sample_block(count: int, rows: int, cols: int, generator: torch.Generator) -> torch.Tensor:
    """Grow a seed rectangle by adjacent rows/columns, then raster-trim to count."""
    seed_r = int(torch.randint(rows, (), generator=generator))
    seed_c = int(torch.randint(cols, (), generator=generator))
    top = bottom = seed_r
    left = right = seed_c
    while (bottom - top + 1) * (right - left + 1) < count:
        expansions = []
        if top > 0:
            expansions.append("top")
        if bottom + 1 < rows:
            expansions.append("bottom")
        if left > 0:
            expansions.append("left")
        if right + 1 < cols:
            expansions.append("right")
        selected = expansions[int(torch.randint(len(expansions), (), generator=generator))]
        if selected == "top":
            top -= 1
        elif selected == "bottom":
            bottom += 1
        elif selected == "left":
            left -= 1
        else:
            right += 1
    cells = torch.tensor([(r * cols + c) for r in range(top, bottom + 1) for c in range(left, right + 1)])
    return cells[:count]


def _split_axis(length: int, parts: int) -> list[range]:
    edges = torch.linspace(0, length, parts + 1).round().to(torch.int64).tolist()
    return [range(edges[i], edges[i + 1]) for i in range(parts) if edges[i] < edges[i + 1]]


def sample_dispersed(count: int, rows: int, cols: int, generator: torch.Generator) -> torch.Tensor:
    """Stratified spatial sampling with randomized cyclic stratum order."""
    row_parts = max(1, min(rows, round(math.sqrt(count * rows / cols))))
    col_parts = max(1, min(cols, math.ceil(count / row_parts)))
    strata = []
    for ys in _split_axis(rows, row_parts):
        for xs in _split_axis(cols, col_parts):
            strata.append([r * cols + c for r in ys for c in xs])
    order = torch.randperm(len(strata), generator=generator).tolist()
    picked: list[int] = []
    while len(picked) < count:
        progressed = False
        for s in order:
            available = [x for x in strata[s] if x not in picked]
            if available:
                j = int(torch.randint(len(available), (), generator=generator))
                picked.append(available[j])
                progressed = True
                if len(picked) == count:
                    break
        if not progressed:
            raise RuntimeError("not enough unused units")
    return torch.tensor(picked)


def sample_retained(
    mode: str, count: int, rows: int, cols: int, generator: torch.Generator
) -> torch.Tensor:
    total = rows * cols
    if not 1 <= count <= total:
        raise ValueError("retained count must be in [1, M]")
    if mode == "uniform":
        return sample_uniform(count, total, generator)
    if mode == "block":
        return sample_block(count, rows, cols, generator)
    if mode == "dispersed":
        return sample_dispersed(count, rows, cols, generator)
    raise ValueError(f"unknown spatial mode: {mode}")
