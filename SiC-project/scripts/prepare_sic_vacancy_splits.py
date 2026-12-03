#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Prepare a first SiC single-vacancy benchmark from the SiC-TGAP extxyz file.

Install:
    pip install ase numpy pandas

Run:
    python SiC-project/scripts/prepare_sic_vacancy_splits.py

Outputs:
    sic_diffcsp_splits/
      train.extxyz
      val.extxyz
      ood_test_215.extxyz
      train.csv
      val.csv
      ood_test_215.csv
      split_summary.csv

Protocol:
  - Train/validation: 63-atom single-vacancy structures.
  - OOD test: all 215-atom single-vacancy structures.
  - Train/validation are stratified by defect species and sub_config.
  - Divacancy/trivacancy and 64-atom distorted bulk are excluded for now.
  - Energies are read from ASE calculator results first, then atoms.info.
"""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from ase.io import iread, write


SEED = 20261113
ROOT = Path(__file__).resolve().parents[1]


def safe_energy(atoms):
    """Read energy from SinglePointCalculator when present."""
    try:
        value = atoms.get_potential_energy()
        if np.isfinite(value):
            return float(value)
    except Exception:
        pass

    for key in ("energy", "free_energy"):
        value = atoms.info.get(key)
        if value is not None:
            try:
                value = float(value)
                if np.isfinite(value):
                    return value
            except (TypeError, ValueError):
                pass
    return np.nan


def safe_forces(atoms):
    try:
        forces = np.asarray(atoms.get_forces(), dtype=float)
        if forces.shape == (len(atoms), 3) and np.isfinite(forces).all():
            norms = np.linalg.norm(forces, axis=1)
            return float(norms.max()), float(np.sqrt(np.mean(norms**2)))
    except Exception:
        pass
    return np.nan, np.nan


def identify_species(atoms):
    counts = Counter(atoms.get_chemical_symbols())
    n_si, n_c = counts.get("Si", 0), counts.get("C", 0)
    if len(atoms) == 63:
        if (n_si, n_c) == (31, 32):
            return "Si_vacancy"
        if (n_si, n_c) == (32, 31):
            return "C_vacancy"
    elif len(atoms) == 215:
        if (n_si, n_c) == (107, 108):
            return "Si_vacancy"
        if (n_si, n_c) == (108, 107):
            return "C_vacancy"
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=ROOT / "raw" / "dataset-SiC-TGAP.xyz")
    parser.add_argument("--outdir", default=ROOT / "benchmarks" / "legacy" / "sic_diffcsp_splits")
    args = parser.parse_args()

    source = Path(args.input)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    train_items, val_items, ood_items = [], [], []
    skipped = defaultdict(int)
    all_selected = []

    # Read the complete source trajectory once.
    for frame_id, atoms in enumerate(iread(str(source), index=":")):
        config_type = str(atoms.info.get("config_type", "unknown"))
        if config_type != "vacancy":
            skipped[config_type] += 1
            continue

        species = identify_species(atoms)
        if species is None:
            skipped["vacancy_unrecognized_composition_or_size"] += 1
            continue

        sub_config = str(atoms.info.get("sub_config", "unknown"))
        energy = safe_energy(atoms)
        max_force, rms_force = safe_forces(atoms)

        row = {
            "frame_id": frame_id,
            "config_type": config_type,
            "sub_config": sub_config,
            "defect_species": species,
            "n_atoms": len(atoms),
            "n_Si": Counter(atoms.get_chemical_symbols()).get("Si", 0),
            "n_C": Counter(atoms.get_chemical_symbols()).get("C", 0),
            "formula": atoms.get_chemical_formula(),
            "energy_eV": energy,
            "max_force_eV_A": max_force,
            "rms_force_eV_A": rms_force,
        }
        all_selected.append((row, atoms.copy()))

    # Group 63-atom structures by defect species and sub_config.
    groups = defaultdict(list)
    for row, atoms in all_selected:
        if row["n_atoms"] == 63:
            groups[(row["defect_species"], row["sub_config"])].append((row, atoms))
        elif row["n_atoms"] == 215:
            ood_items.append((row, atoms))

    rng = np.random.default_rng(SEED)

    # Within each species there are expected to be four 21-frame sub_config groups.
    # Allocate 17 train / 4 validation for three groups, 16 / 5 for one group
    # per species, giving exactly 67 train / 17 validation per species.
    for species in ("Si_vacancy", "C_vacancy"):
        species_keys = sorted(k for k in groups if k[0] == species)
        if not species_keys:
            continue

        # Deterministically rotate which sub_config gets 16 training examples.
        holdback_key = species_keys[-1]
        for key in species_keys:
            items = groups[key]
            indices = np.arange(len(items))
            rng.shuffle(indices)

            n_train = len(items) - (5 if key == holdback_key else 4)
            train_idx = indices[:n_train]
            val_idx = indices[n_train:]

            train_items.extend(items[i] for i in train_idx)
            val_items.extend(items[i] for i in val_idx)

    def export_split(name, items):
        atoms_list = [atoms for row, atoms in items]
        rows = [row for row, atoms in items]
        if atoms_list:
            write(str(outdir / f"{name}.extxyz"), atoms_list, format="extxyz")
        pd.DataFrame(rows).to_csv(outdir / f"{name}.csv", index=False)

    export_split("train", train_items)
    export_split("val", val_items)
    export_split("ood_test_215", ood_items)

    summary = []
    for split_name, items in (
        ("train", train_items),
        ("val", val_items),
        ("ood_test_215", ood_items),
    ):
        df = pd.DataFrame([row for row, atoms in items])
        if len(df):
            for (species, n_atoms), part in df.groupby(["defect_species", "n_atoms"]):
                summary.append({
                    "split": split_name,
                    "defect_species": species,
                    "n_atoms": int(n_atoms),
                    "count": len(part),
                    "sub_configs": ";".join(sorted(part["sub_config"].unique())),
                    "energy_available": int(part["energy_eV"].notna().sum()),
                    "median_max_force_eV_A": float(part["max_force_eV_A"].median()),
                })

    pd.DataFrame(summary).to_csv(outdir / "split_summary.csv", index=False)

    print("\n=== Split summary ===")
    print(pd.DataFrame(summary).to_string(index=False))
    print("\nCounts:")
    print(f"Train: {len(train_items)}")
    print(f"Validation: {len(val_items)}")
    print(f"215-atom OOD test: {len(ood_items)}")
    print("\nEnergy values found:")
    for name, items in (("train", train_items), ("val", val_items), ("ood", ood_items)):
        vals = [row["energy_eV"] for row, _ in items if np.isfinite(row["energy_eV"])]
        print(f"{name}: {len(vals)}/{len(items)}")

    print("\nExcluded config_type counts:")
    for key, value in sorted(skipped.items()):
        print(f"{key}: {value}")

    print(f"\nFiles saved to: {outdir.resolve()}")
    print("Note: This is a structural OOD split, not yet a validated thermodynamic benchmark.")


if __name__ == "__main__":
    main()
