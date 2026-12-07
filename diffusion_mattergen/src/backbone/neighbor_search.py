"""Periodic radius candidates in center, neighbor, then integer-image order."""

import math
from functools import lru_cache

import torch


_GRAPH_CHUNK_SIZE = 65_536
_BIN_MIN_ATOMS = 128
_MAX_IMAGE_POINTS = 1_048_576


@lru_cache(maxsize=32)
def _image_template(bounds, device):
    axes = [torch.arange(-m, m + 1, device=device) for m in bounds]
    return torch.cartesian_prod(*axes)


def _in_radius(squared, cutoff_squared):
    return (squared > 0.0001) & (squared <= cutoff_squared)


def _enumerate(cart, offsets, cutoff_squared):
    """Reference search. Flat point IDs encode (neighbor, image)."""
    n, m = len(cart), len(offsets)
    step = max(1, _GRAPH_CHUNK_SIZE // m)
    centers, points, distances = [], [], []
    for start in range(0, n * n, step):
        pairs = torch.arange(start, min(start + step, n * n), device=cart.device)
        center, neighbor = pairs // n, pairs % n
        positions = cart[neighbor, None, :] + offsets
        squared = (cart[center, None, :] - positions).square().sum(dim=-1)
        pair, image = _in_radius(squared, cutoff_squared).nonzero(as_tuple=True)
        centers.append(center[pair])
        points.append(neighbor[pair] * m + image)
        distances.append(squared[pair, image])
    return torch.cat(centers), torch.cat(points), torch.cat(distances)


def _bin_keys(bins, sizes):
    return (bins[..., 0] * sizes[1] + bins[..., 1]) * sizes[2] + bins[..., 2]


def _binned(cart, offsets, cutoff):
    """Query the 27 Cartesian bins around each center. None requests enumeration."""
    precision = torch.finfo(cart.dtype)
    width = cutoff * (1 + 16 * precision.eps)
    cutoff_squared = cutoff * cutoff
    if not math.isfinite(width) or cutoff_squared >= precision.max:
        return None

    center64 = cart.double()
    # Floor absolute coordinates before translating the integer bins. Keep enough
    # FP64 precision to distinguish neighboring bins and room for the query halo.
    center_bins = (center64 / width).floor()
    low, high = torch.aminmax(center_bins, dim=0)
    extrema = torch.stack((low, high)).tolist()
    if any(not math.isfinite(x) or abs(x) >= 2**50 for row in extrema for x in row):
        return None
    sizes = [int(b - a) + 3 for a, b in zip(*extrema)]
    if math.prod(sizes) > torch.iinfo(torch.long).max:
        return None
    origin = low.long() - 1
    center_bins = center_bins.long() - origin

    # Use the same rounded image positions as enumeration. Retain flat IDs
    # across the bounding-box filter so distinct images stay distinguishable.
    positions = (cart[:, None, :] + offsets).reshape(-1, 3)
    lower, upper = torch.aminmax(center64, dim=0)
    inside = ((positions >= (lower - width)) & (positions <= (upper + width))).all(dim=1)
    point_ids = inside.nonzero(as_tuple=True)[0]
    point_bins = (positions[point_ids].double() / width).floor().long() - origin
    # The inclusive bounding box can graze the outer bin in floating point.
    # Only keys reachable by a query should enter the mixed-radix encoding.
    reachable = ((point_bins >= 0) & (point_bins < origin.new_tensor(sizes))).all(dim=1)
    point_ids = point_ids[reachable]
    keys, perm = _bin_keys(point_bins[reachable], sizes).sort()
    point_ids = point_ids[perm]

    stencil = _image_template((1, 1, 1), cart.device)
    query = _bin_keys(center_bins[:, None, :] + stencil, sizes).flatten()
    starts = torch.searchsorted(keys, query)
    ends = torch.searchsorted(keys, query, right=True)
    cumulative = (ends - starts).cumsum(0)
    # Slot i in the concatenated bucket hits maps to sorted point index
    # i + ends[q] - cumulative[q]. Split even when a single bucket is dense.
    base = ends - cumulative
    total = int(cumulative[-1].item())
    pair_keys, distances = [], []
    for start in range(0, total, _GRAPH_CHUNK_SIZE):
        slots = torch.arange(start, min(start + _GRAPH_CHUNK_SIZE, total), device=cart.device)
        q = torch.searchsorted(cumulative, slots, right=True)
        center = q // len(stencil)
        point = point_ids[slots + base[q]]
        squared = (cart[center] - positions[point]).square().sum(dim=-1)
        valid = _in_radius(squared, cutoff_squared)
        pair_keys.append((center * len(positions) + point)[valid])
        distances.append(squared[valid])
    if not pair_keys:
        empty = point_ids[:0]
        return empty, empty, cart.new_empty(0)

    # Restore enumeration order before top-K handles equidistant candidates.
    ordered, perm = torch.cat(pair_keys).sort()
    return ordered // len(positions), ordered % len(positions), torch.cat(distances)[perm]


@torch.no_grad()
def _periodic_candidates(cart, lattice, batch, cutoff, image_cap):
    inverse, info = torch.linalg.inv_ex(lattice.double())
    if info.any() or not torch.isfinite(inverse).all():
        raise ValueError("lattice must be nonsingular")
    limits = (cutoff * torch.linalg.vector_norm(inverse, dim=-2)).ceil().clamp_max(image_cap).long()

    indices, shifts, distances = [], [], []
    for graph_id, bounds in enumerate(limits.tolist()):
        nodes = (batch == graph_id).nonzero(as_tuple=True)[0]
        if not nodes.numel():
            continue
        images = _image_template(tuple(bounds), cart.device)
        offsets = images.to(cart) @ lattice[graph_id]
        local = cart[nodes]
        result = None
        if len(nodes) >= _BIN_MIN_ATOMS and len(nodes) * len(images) <= _MAX_IMAGE_POINTS:
            result = _binned(local, offsets, cutoff)
        if result is None:
            result = _enumerate(local, offsets, cutoff * cutoff)
        center, point, squared = result
        indices.append(torch.stack((nodes[center], nodes[point // len(images)])))
        shifts.append(images[point % len(images)])
        distances.append(squared)

    if not indices:
        return batch.new_empty((2, 0)), batch.new_empty((0, 3)), cart.new_empty(0)
    return torch.cat(indices, dim=1), torch.cat(shifts), torch.cat(distances)
