"""Compare spatial search with exhaustive enumeration before and after top-K."""

import unittest
from unittest.mock import patch

import torch

from src.backbone import neighbor_search
from src.backbone.geometry import build_periodic_graph


class PeriodicSearchTest(unittest.TestCase):
    def compare_graphs(self, frac, lattice, cutoff, *, batch=None, max_neighbor=None):
        frac = frac.requires_grad_()
        lattice = lattice.requires_grad_()
        outputs = []
        for threshold in (10**9, 1):
            with patch.object(neighbor_search, "_BIN_MIN_ATOMS", threshold):
                graph = build_periodic_graph(frac, lattice, cutoff, batch, max_neighbor)
            vectors, lengths = graph[2:4]
            loss = (vectors * vectors.new_tensor([1., 2., 3.])).square().sum() + lengths.sum()
            outputs.append((*graph, *torch.autograd.grad(loss, (frac, lattice))))
        for reference, actual in zip(*outputs):
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)

    def test_mixed_skew_cells_and_wrapped_sites(self):
        generator = torch.Generator().manual_seed(42)
        frac = torch.rand(160, 3, generator=generator, dtype=torch.float64) * 3 - 1
        lattice = torch.tensor([[[9., 0., 0.], [4., 8., 0.], [-3., 1., 7.]],
                                [[5., 1., 0.], [1., 6., 1.], [0., 1., 5.]]], dtype=frac.dtype)
        batch = torch.arange(160) % 5 == 0
        self.compare_graphs(frac, lattice, 4., batch=batch.long(), max_neighbor=12)

    def test_self_images_and_equidistant_neighbors_at_cutoff(self):
        for cap in (None, 3):
            self.compare_graphs(torch.zeros(1, 3), torch.eye(3), 1., max_neighbor=cap)

    def test_empty_graph(self):
        self.compare_graphs(torch.zeros(1, 3), torch.eye(3) * 20, 1.)

    def test_chunk_boundaries(self):
        cart = torch.tensor([[0., 0., 0.], [0.25, 0., 0.], [0., 0.5, 0.]])
        offsets = torch.tensor([[-1., 0., 0.], [0., 0., 0.], [1., 0., 0.]])
        with patch.object(neighbor_search, "_GRAPH_CHUNK_SIZE", 2):
            actual = neighbor_search._binned(cart, offsets, 1.)
            expected = neighbor_search._enumerate(cart, offsets, 1.)
        for a, e in zip(actual, expected):
            torch.testing.assert_close(a, e, rtol=0, atol=0)
