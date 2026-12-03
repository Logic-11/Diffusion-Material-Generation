#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Analyze and extract SiC-TGAP extxyz dataset.

Usage:
    pip install ase pandas numpy
    python SiC-project/scripts/analyze_sic_dataset.py --export-cif

Outputs:
    sic_analysis/
      summary_by_type.csv
      selected_structures.csv
      selected.extxyz
      structures/<category>/<frame_id>.cif
"""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from ase.io import iread, write


SELECT_TYPES = {"vacancy", "divacancy", "trivacancy"}
ROOT = Path(__file__).resolve().parents[1]

def get_max_force(atoms):
    try:
        forces = atoms.get_forces()
    except Exception:
        return float("nan")
    if forces is None or len(forces) == 0:
        return float("nan")
    norms = np.linalg.norm(forces, axis=1)
    return float(np.max(norms))

def get_rms_force(atoms):
    try:
        forces = atoms.get_forces()
    except Exception:
        return float("nan")
    if forces is None or len(forces) == 0:
        return float("nan")
    norms = np.linalg.norm(forces, axis=1)
    return float(np.sqrt(np.mean(norms ** 2)))

def classify_vacancy(atoms, config_type, sub_config):
    counts = Counter(atoms.get_chemical_symbols())
    n_si, n_c = counts.get("Si", 0), counts.get("C", 0)

    if config_type == "vacancy":
        if n_si == 31 and n_c == 32:
            return "Si_single_vacancy"
        if n_si == 32 and n_c == 31:
            return "C_single_vacancy"
        if n_si == 107 and n_c == 108:
            return "Si_single_vacancy_3x3x3"
        if n_si == 108 and n_c == 107:
            return "C_single_vacancy_3x3x3"
        return "vacancy_other"

    if config_type == "divacancy":
        if n_si == 107 and n_c == 107:
            return "Si_C_divacancy"
        return "divacancy_other"

    if config_type == "trivacancy":
        # Historical directory names. Use missing_Si and missing_C in the
        # benchmark index for actual vacancies relative to a 108Si + 108C host.
        if n_si == 107 and n_c == 106:
            return "Si2_C1_trivacancy"
        if n_si == 106 and n_c == 107:
            return "Si1_C2_trivacancy"
        return "trivacancy_other"

    return config_type

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=ROOT / "raw" / "dataset-SiC-TGAP.xyz")
    parser.add_argument("--outdir", default=ROOT / "reference" / "sic_analysis")
    parser.add_argument(
        "--export-cif",
        action="store_true",
        help="Also export each selected structure as an individual CIF."
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    type_stats = defaultdict(list)
    selected_rows = []
    selected_atoms = []
    total = 0

    for frame_id, atoms in enumerate(iread(str(input_path), index=":")):
        total += 1
        info = atoms.info

        config_type = str(info.get("config_type", "unknown"))
        sub_config = str(info.get("sub_config", ""))
        n_atoms = len(atoms)
        counts = Counter(atoms.get_chemical_symbols())

        max_force = get_max_force(atoms)
        rms_force = get_rms_force(atoms)
        energy = info.get("energy", np.nan)

        type_stats[config_type].append({
            "n_atoms": n_atoms,
            "max_force": max_force,
            "rms_force": rms_force,
            "energy": energy,
        })

        # Keep vacancy families. For bulk, only keep 64-atom structures
        # as a diagnostic reference group; they are NOT assumed relaxed.
        keep = (
            config_type in SELECT_TYPES
            or (config_type == "3C_bulk" and n_atoms == 64)
        )
        if not keep:
            continue

        category = classify_vacancy(atoms, config_type, sub_config)
        row = {
            "frame_id": frame_id,
            "config_type": config_type,
            "sub_config": sub_config,
            "category": category,
            "n_atoms": n_atoms,
            "n_Si": counts.get("Si", 0),
            "n_C": counts.get("C", 0),
            "formula": atoms.get_chemical_formula(),
            "energy_eV": energy,
            "max_force_eV_A": max_force,
            "rms_force_eV_A": rms_force,
            "cell_a_A": atoms.cell.lengths()[0],
            "cell_b_A": atoms.cell.lengths()[1],
            "cell_c_A": atoms.cell.lengths()[2],
        }
        selected_rows.append(row)
        selected_atoms.append((frame_id, category, atoms.copy()))

    # Full dataset summary
    summary_rows = []
    for config_type, records in sorted(type_stats.items()):
        n_atoms_counter = Counter(x["n_atoms"] for x in records)
        maxf = np.array([x["max_force"] for x in records], dtype=float)
        maxf = maxf[np.isfinite(maxf)]
        summary_rows.append({
            "config_type": config_type,
            "count": len(records),
            "atom_count_distribution": "; ".join(
                f"{k}:{v}" for k, v in sorted(n_atoms_counter.items())
            ),
            "median_max_force_eV_A": (
                float(np.median(maxf)) if len(maxf) else np.nan
            ),
            "min_max_force_eV_A": (
                float(np.min(maxf)) if len(maxf) else np.nan
            ),
            "max_max_force_eV_A": (
                float(np.max(maxf)) if len(maxf) else np.nan
            ),
        })

    pd.DataFrame(summary_rows).to_csv(
        outdir / "summary_by_type.csv", index=False
    )
    selected_df = pd.DataFrame(selected_rows)
    selected_df.to_csv(outdir / "selected_structures.csv", index=False)

    # Export selected structures into one extxyz, preserving ASE metadata
    if selected_atoms:
        write(
            str(outdir / "selected.extxyz"),
            [item[2] for item in selected_atoms],
            format="extxyz"
        )

    # Optional individual CIF export
    if args.export_cif:
        for frame_id, category, atoms in selected_atoms:
            folder = outdir / "structures" / category
            folder.mkdir(parents=True, exist_ok=True)
            cif_path = folder / f"frame_{frame_id:04d}.cif"
            write(str(cif_path), atoms, format="cif")

    print(f"Total frames read: {total}")
    print(f"Selected structures: {len(selected_rows)}")
    print("\nSelected categories:")
    if len(selected_df):
        print(selected_df.groupby(
            ["category", "n_atoms"]
        ).size().to_string())

    print("\nImportant:")
    print("- No force-based filtering was applied.")
    print("- High-force structures are retained but flagged in the CSV.")
    print("- 64-atom 3C_bulk structures are diagnostic references,")
    print("  not assumed to be relaxed pristine crystals.")
    print(f"\nOutputs saved in: {outdir.resolve()}")

if __name__ == "__main__":
    main()
