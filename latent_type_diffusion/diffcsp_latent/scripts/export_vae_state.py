"""Export a trained AtomTypeVAE (PyTorch Lightning checkpoint) to a version-independent state file
{'hparams': {...}, 'state_dict': {...}} that both the DiffCSP and the DiffCSP++ latent models load
(FrozenTypeVAE.from_file). This is how weights/type_vae_d8/vae_state.pt was produced.
Usage (diffcsp env, from the DiffCSP repo root): python scripts/export_vae_state.py VAE_CKPT OUT.pt"""
import sys
sys.path.append(".")
import torch
from diffcsp.pl_modules.type_vae import AtomTypeVAE

vae = AtomTypeVAE.load_from_checkpoint(sys.argv[1], map_location="cpu").eval()
hp = {k: vae.hparams[k] for k in ("latent_dim", "hidden_dim", "num_hidden_layers", "beta")}
sd = {k: v for k, v in vae.state_dict().items() if k.startswith(("encoder.", "decoder."))}
torch.save({"hparams": hp, "state_dict": sd}, sys.argv[2])
print("saved", sys.argv[2], hp, len(sd), "tensors")
