"""The original GemNet-T denoiser with the element input/output swapped for latents.

Changes relative to src.backbone.denoiser.Denoiser (which is not modified):
  * input:  node_embedding(atomic number)  ->  latent_in = Linear(d -> hidden)(z_t)
  * output: output_head (101 element logits) ->  eps_head = Linear(hidden -> d), zero-initialized
Everything else (time embedding, atom_latent_emb, message passing, coordinate and lattice
readouts) is the same module structure, so those weights load from a joint checkpoint.
forward() is copied from Denoiser.forward; only the lines marked LATENT differ.
"""

import torch
from torch import nn

from ..backbone.denoiser import Denoiser
from ..backbone.geometry import reverse_edge_ids
from ..backbone.gnn import MPBlock


class LatentDenoiser(Denoiser):
    def __init__(self, latent_dim=8, hidden_dim=64, num_radial=32, num_layers=3, atom_types=100,
                 num_spherical=7, use_triplets=True):
        super().__init__(hidden_dim=hidden_dim, num_radial=num_radial, num_layers=num_layers,
                         atom_types=atom_types, num_spherical=num_spherical, use_triplets=use_triplets)
        del self.node_embedding  # LATENT
        del self.output_head     # LATENT
        self.latent_dim = latent_dim
        self.atom_types = atom_types
        self.latent_in = nn.Linear(latent_dim, hidden_dim)
        self.eps_head = nn.Linear(hidden_dim, latent_dim)
        nn.init.zeros_(self.eps_head.weight)
        nn.init.zeros_(self.eps_head.bias)

    def forward(self, atom_latent, radial_features, edge_vectors, edge_distance,
                edge_index, t_graph, batch, num_edges, edge_ptr, edge_batch,
                id3_center_b=None, id3_center_c=None, cos_phi=None, *, edge_lattice_cosines):
        atom_features = self.latent_in(atom_latent)  # LATENT
        time_features = self.time_embedding(t_graph, batch).to(dtype=atom_features.dtype)
        node_features = self.atom_latent_emb(torch.cat((atom_features, time_features), dim=-1))
        edge_features = self.edge_embedding(node_features, radial_features, edge_index)
        edge_features = self.angle_edge_emb(
            torch.cat((edge_features, edge_lattice_cosines.to(edge_features)), dim=-1)
        )

        triplet_basis = None
        id_swap = None
        if self.triplet_basis is not None:
            if cos_phi is None:
                raise ValueError("cos_phi is required when use_triplets=True")
            triplet_basis = self.triplet_basis(radial_features, cos_phi)
            id_swap = reverse_edge_ids(num_edges, edge_ptr, edge_batch)

        node_rbf = self.node_radial(radial_features) if self.node_radial is not None else None
        coord_rbf = self.coord_radial(radial_features)
        lattice_rbf = self.lattice_radial(radial_features)
        coord_scores, lattice_scores = self.EdgeReadlayers[0](edge_features, coord_rbf, lattice_rbf)
        for stage_index, block in enumerate(self.MPlayers, start=1):
            node_features, edge_features = block(
                node_features,
                edge_features,
                node_rbf,
                edge_index,
                id3_center_b=id3_center_b,
                id3_center_c=id3_center_c,
                triplet_basis=triplet_basis,
                id_swap=id_swap,
            )
            coord_update, lattice_update = self.EdgeReadlayers[stage_index](
                edge_features, coord_rbf, lattice_rbf,
            )
            coord_scores = coord_scores + coord_update
            lattice_scores = lattice_scores + lattice_update

        unit_vectors, valid_edge_counts = self.unit_vec(
            -edge_vectors, edge_distance, edge_batch, num_graph=t_graph.shape[0],
        )
        coord_cart = MPBlock.agg_messages(
            coord_scores * unit_vectors, edge_index[0], atom_latent.shape[0],  # LATENT (atom count)
        )
        outer_products = unit_vectors[:, :, None] @ unit_vectors[:, None, :]
        lattice_message = lattice_scores.unsqueeze(-1) * outer_products
        lattice_pred = lattice_message.new_zeros((num_edges.shape[0], 3, 3))
        lattice_pred = lattice_pred.index_add(0, edge_batch, lattice_message)
        edge_normalizer = valid_edge_counts.clamp_min(1).to(lattice_message.dtype)
        lattice_pred = lattice_pred / edge_normalizer[:, None, None]

        return {
            "final_node": node_features,
            "final_edge": edge_features,
            "eps": self.eps_head(node_features),  # LATENT
            "coord_cart": coord_cart,
            "lattice_pred": lattice_pred,
        }
