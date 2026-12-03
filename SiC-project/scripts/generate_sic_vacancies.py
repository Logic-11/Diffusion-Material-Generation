
from pathlib import Path
import random
import json

import numpy as np
import pandas as pd
from pymatgen.core import Lattice, Structure


# ============================================================
# 1. 基本参数
# ============================================================

A = 4.36                   # 3C-SiC 初始晶格常数，单位 Angstrom
SUPERCELL = [2, 2, 2]      # 2x2x2 超胞
N_CONFIGS = 10             # 每种缺陷生成的构型数量
SEED = 42

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "synthetic" / "data"
random.seed(SEED)
np.random.seed(SEED)


# ============================================================
# 2. 构造 3C-SiC 常规晶胞
# ============================================================

def build_sic_supercell():
    """
    构造 zinc-blende 结构的 3C-SiC。

    常规晶胞：
        Si: FCC positions
        C : Si positions + (1/4, 1/4, 1/4)

    常规晶胞含 4 Si + 4 C。
    """

    fcc_positions = [
        [0.0, 0.0, 0.0],
        [0.0, 0.5, 0.5],
        [0.5, 0.0, 0.5],
        [0.5, 0.5, 0.0],
    ]

    carbon_positions = [
        (np.array(pos) + np.array([0.25, 0.25, 0.25])).tolist()
        for pos in fcc_positions
    ]

    lattice = Lattice.cubic(A)

    species = ["Si"] * 4 + ["C"] * 4
    coords = fcc_positions + carbon_positions

    structure = Structure(
        lattice=lattice,
        species=species,
        coords=coords,
        coords_are_cartesian=False,
    )

    structure.make_supercell(SUPERCELL)

    return structure


# ============================================================
# 3. 获取 Si 和 C 的原子索引
# ============================================================

def get_element_indices(structure, element):
    return [
        i for i, site in enumerate(structure)
        if site.specie.symbol == element
    ]


# ============================================================
# 4. 保存结构和缺陷信息
# ============================================================

records = []


def save_structure(structure, defect_type, config_id, removed_sites):
    """
    保存 CIF，并记录缺陷信息。
    removed_sites 中包含删除前的原子索引。
    """

    folder = OUTPUT_DIR / defect_type
    folder.mkdir(parents=True, exist_ok=True)

    filename = f"{config_id}.cif"
    filepath = folder / filename

    # CIF 文件只保存实际存在的原子，不添加虚拟空位原子
    structure.to(filename=str(filepath), fmt="cif")

    removed_info = []

    for item in removed_sites:
        removed_info.append({
            "element": item["element"],
            "original_index": int(item["index"]),
            "frac_coords": [
                float(x) for x in item["frac_coords"]
            ],
        })

    records.append({
        "config_id": config_id,
        "defect_type": defect_type,
        "formula": structure.composition.reduced_formula,
        "num_atoms": len(structure),
        "num_Si": len(get_element_indices(structure, "Si")),
        "num_C": len(get_element_indices(structure, "C")),
        "cif_path": filepath.relative_to(OUTPUT_DIR.parent).as_posix(),
        "removed_sites": json.dumps(removed_info),
        "vacancy_distance_A": (
            float(removed_sites[0]["distance"])
            if len(removed_sites) == 2 else np.nan
        ),
    })


# ============================================================
# 5. 删除指定原子，生成缺陷结构
# ============================================================

def make_vacancy_structure(
    perfect,
    removed_indices,
    defect_type,
    config_id,
):
    """
    从完美晶体中删除指定原子。
    """

    structure = perfect.copy()
    removed_sites = []

    # 先记录删除原子的原始信息
    for idx in removed_indices:
        site = perfect[idx]

        removed_sites.append({
            "index": idx,
            "element": site.specie.symbol,
            "frac_coords": site.frac_coords.tolist(),
        })

    # 如果是双空位，记录两个空位之间的周期性距离
    if len(removed_indices) == 2:
        i, j = removed_indices
        distance = perfect.get_distance(i, j)

        for item in removed_sites:
            item["distance"] = distance

    # 从大索引开始删除，避免索引变化
    for idx in sorted(removed_indices, reverse=True):
        structure.remove_sites([idx])

    save_structure(
        structure,
        defect_type,
        config_id,
        removed_sites,
    )


# ============================================================
# 6. 生成随机缺陷构型
# ============================================================

def sample_single_vacancies(perfect, element, n_configs):
    indices = get_element_indices(perfect, element)

    for k in range(n_configs):
        idx = random.choice(indices)

        make_vacancy_structure(
            perfect,
            [idx],
            f"single_vacancy/{element}",
            f"{element}_vac_{k:03d}",
        )


def sample_double_vacancies(
    perfect,
    element1,
    element2,
    n_configs,
):
    indices1 = get_element_indices(perfect, element1)
    indices2 = get_element_indices(perfect, element2)

    for k in range(n_configs):
        i = random.choice(indices1)
        j = random.choice(indices2)

        # 同种元素不能删除同一个原子两次
        if element1 == element2:
            while j == i:
                j = random.choice(indices2)

        make_vacancy_structure(
            perfect,
            [i, j],
            f"double_vacancy/{element1}_{element2}",
            f"{element1}_{element2}_vac_{k:03d}",
        )


# ============================================================
# 7. 主程序
# ============================================================

def main():

    print("构造 3C-SiC 2x2x2 超胞...")

    perfect = build_sic_supercell()

    print("完美结构原子数:", len(perfect))
    print("组成:", perfect.composition)
    print("晶格参数:", perfect.lattice.abc)

    assert len(perfect) == 64
    assert len(get_element_indices(perfect, "Si")) == 32
    assert len(get_element_indices(perfect, "C")) == 32

    # 保存完美晶体
    save_structure(
        perfect,
        "perfect",
        "SiC_perfect",
        [],
    )

    # 单 Si 空位
    sample_single_vacancies(
        perfect, "Si", N_CONFIGS
    )

    # 单 C 空位
    sample_single_vacancies(
        perfect, "C", N_CONFIGS
    )

    # 双 Si 空位
    sample_double_vacancies(
        perfect, "Si", "Si", N_CONFIGS
    )

    # 双 C 空位
    sample_double_vacancies(
        perfect, "C", "C", N_CONFIGS
    )

    # Si-C 混合双空位
    sample_double_vacancies(
        perfect, "Si", "C", N_CONFIGS
    )

    # 保存元数据
    df = pd.DataFrame(records)
    df.to_csv(
        OUTPUT_DIR / "metadata.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\n数据集生成完成！")
    print(df.groupby("defect_type").size())
    print("\n元数据保存位置:", OUTPUT_DIR / "metadata.csv")


if __name__ == "__main__":
    main()
