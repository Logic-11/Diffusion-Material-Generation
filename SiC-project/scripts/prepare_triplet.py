"""Export model CSVs and a challenge index from the existing TGAP frame inventory."""
import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "reference" / "sic_analysis"
LEGACY = ROOT / "benchmarks" / "legacy" / "sic_diffcsp_splits"
HOLDOUT = {"sSi_rat0.09", "sC_rat0.09"}


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def prepare(output):
    references = read_rows(REFERENCE / "selected_structures.csv")
    splits = {name: [] for name in ("train", "val", "test")}
    # Legacy split tables carry ASE calculator energies absent from the old inventory.
    labeled = {}
    for name in ("train", "val", "ood_test_215"):
        for row in read_rows(LEGACY / f"{name}.csv"):
            key = row["frame_id"]
            if key in labeled:
                raise ValueError(f"Repeated legacy frame {key}")
            labeled[key] = row

    index = []
    for row in references:
        frame = row["frame_id"]
        n, si, c = (int(row[k]) for k in ("n_atoms", "n_Si", "n_C"))
        parent = 32 if n <= 64 else 108  # sites per sublattice in the parent cell
        cif = REFERENCE / "structures" / row["category"] / f"frame_{int(frame):04d}.cif"
        if not cif.is_file() or n != si + c:
            raise ValueError(f"Invalid inventory entry for frame {frame}")
        task = {"3C_bulk": "bulk_reference", "divacancy": "double_vacancy",
                "trivacancy": "triple_vacancy", "vacancy": "single_vacancy"}[row["config_type"]]
        split = "reference" if task == "bulk_reference" else "challenge"
        energy = row["energy_eV"]
        if task == "single_vacancy":
            label = labeled.pop(frame)
            if any(row[k] != label[k] for k in ("sub_config", "n_atoms", "n_Si", "n_C")):
                raise ValueError(f"Mismatched source metadata for frame {frame}")
            split = "test" if n == 215 else "val" if row["sub_config"] in HOLDOUT else "train"
            energy = label["energy_eV"]
        record = dict(material_id=f"tgap-{frame}", frame_id=frame, task=task, split=split,
                      sub_config=row["sub_config"], n_atoms=n, n_Si=si, n_C=c,
                      missing_Si=parent-si, missing_C=parent-c, energy_eV=energy,
                      max_force_eV_A=row["max_force_eV_A"], cif_path=cif.relative_to(ROOT).as_posix())
        index.append(record)
        if task == "single_vacancy":
            splits[split].append({**record, "cif": cif.read_text(encoding="utf-8")})

    if labeled or len({r["material_id"] for r in index}) != len(index):
        raise ValueError("Frame IDs do not match the expected source inventory")
    if [len(rows) for rows in splits.values()] != [126, 42, 126]:
        raise ValueError("Unexpected vacancy protocol counts")
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "benchmark"
        (stage / "model_csv").mkdir(parents=True)
        write_rows(stage / "frames.csv", index)
        for split, rows in splits.items():
            write_rows(stage / "model_csv" / f"{split}.csv", rows)
        (stage / "n215.json").write_text(json.dumps({"n_dist": {"215": 1.0}}) + "\n",
                                         encoding="utf-8")
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "benchmarks" / "vacancy_size")
    prepare(parser.parse_args().output)
