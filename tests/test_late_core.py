import csv
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import late_core as late


def build(cell_atoms, repeat, cell=None):
    """Supercell from [(symbol, fractional position)] and a 3x3 cell matrix."""
    cell = np.eye(3) * 4.0 if cell is None else np.array(cell, dtype=float)
    symbols, coords = [], []
    for shift in product(*(range(n) for n in repeat)):
        for symbol, frac in cell_atoms:
            symbols.append(symbol)
            coords.append((np.array(frac) + shift) @ cell)
    return late.Structure(np.array(symbols), np.array(coords))


PEROVSKITE = [("Ba", (0, 0, 0)), ("Ti", (.5, .5, .5)),
              ("O", (.5, .5, 0)), ("O", (.5, 0, .5)), ("O", (0, .5, .5))]


@pytest.fixture(scope="module")
def sample():
    return late.read_xyz(ROOT / "test.xyz")


def write(tmp_path, text):
    path = tmp_path / "in.xyz"
    path.write_text(text, encoding="utf-8")
    return path


# ---- sites ----

@pytest.mark.parametrize("radius", [3.0, 3.5, 5.0, 8.0])
def test_sample_has_two_ba_sites(sample, radius):
    # Ba3(PO4)2 has two crystallographic Ba sites, in a 1:2 ratio
    assert len(late.find_sites(sample, "Ba", radius).sites) == 2


@pytest.mark.parametrize("element, expected", [("P", 1), ("O", 2)])
def test_sample_other_sites(sample, element, expected):
    assert len(late.find_sites(sample, element, 3.5).sites) == expected


@pytest.mark.parametrize("radius", [2.0, 2.83, 4.0, 5.0])
def test_surface_atoms_are_not_reported_as_sites(radius):
    result = late.find_sites(build(PEROVSKITE, (6, 6, 6)), "Ti", radius)
    assert len(result.sites) == 1
    assert result.status == late.COMPLETE


def test_coordination_at_exact_cutoff():
    result = late.find_sites(build(PEROVSKITE, (6, 6, 6)), "Ti", 2.0)
    assert result.sites[0].coordination == 6


def test_noise_around_cutoff_does_not_split_sites():
    s = build(PEROVSKITE, (7, 7, 7))
    s.coords += np.random.default_rng(0).uniform(-1e-3, 1e-3, s.coords.shape)
    assert len(late.find_sites(s, "Ti", 2.0).sites) == 1


def test_cubic_and_hexagonal_stacking_are_distinguished():
    # ABAC stacking: both sites have 12 neighbours at distance 1, only angles differ
    cell = [[1, 0, 0], [.5, 3 ** .5 / 2, 0], [0, 0, 4 * (2 / 3) ** .5]]
    cell = np.array(cell) * 3
    atoms = [("Au", (0, 0, 0)), ("Au", (1 / 3, 1 / 3, .25)),
             ("Au", (0, 0, .5)), ("Au", (2 / 3, 2 / 3, .75))]
    result = late.find_sites(build(atoms, (8, 8, 4), cell), "Au", 3.1)
    assert [s.coordination for s in result.sites] == [12, 12]


def test_too_large_radius_is_flagged(sample):
    result = late.find_sites(sample, "Ba", 30.0)
    assert result.status == late.TRUNCATED
    assert len(result.sites) == 1
    assert 8 < result.max_radius < 30


def test_flat_and_tiny_structures_do_not_crash():
    flat = build([("C", (0, 0, 0))], (4, 4, 1))
    assert late.find_sites(flat, "C", 4.0).status == late.TRUNCATED
    single = late.Structure(np.array(["C"]), np.zeros((1, 3)))
    assert late.find_sites(single, "C", 4.0).sites[0].coordination == 0


def test_missing_element(sample):
    with pytest.raises(ValueError, match="no W atoms"):
        late.find_sites(sample, "W", 3.0)


# ---- extraction and output ----

def test_environment_is_centred_and_preserves_geometry(sample):
    site = late.find_sites(sample, "Ba", 5.0).sites[0]
    before = sample.coords.copy()
    env = late.extract_environment(sample, site.index, 5.0)
    assert env.symbols[0] == "Ba" and not env.coords[0].any()
    assert len(env) == site.coordination + 1
    assert np.all(np.diff(env.distances) >= -1e-4)
    for symbol, xyz in zip(env.symbols, env.coords + env.origin):
        j = np.argmin(np.linalg.norm(sample.coords - xyz, axis=1))
        assert np.allclose(sample.coords[j], xyz) and sample.symbols[j] == symbol
    assert np.array_equal(before, sample.coords)


def test_shells():
    s = build(PEROVSKITE, (6, 6, 6))
    env = late.extract_environment(s, late.find_sites(s, "Ti", 4.0).sites[0].index, 4.0)
    found = [(x.symbol, len(x.members), round(x.mean, 3)) for x in late.shells(env)]
    assert found == [("O", 6, 2.0), ("Ba", 8, 3.464), ("Ti", 6, 4.0)]


def test_save_and_reload(sample, tmp_path):
    env = late.extract_environment(sample, late.find_sites(sample, "Ba", 3.0).sites[0].index, 3.0)
    late.save_xyz(env, tmp_path / "o.xyz", "two\nlines")
    again = late.read_xyz(tmp_path / "o.xyz")
    assert again.comment == "two lines" and not again.warnings
    assert np.allclose(again.coords, env.coords, atol=1e-6)
    late.save_neighbour_table(env, tmp_path / "o.csv")
    with open(tmp_path / "o.csv", newline="") as f:
        assert len(list(csv.reader(f))) == len(env)


# ---- reading ----

def test_reads_sample(sample):
    assert len(sample) == 1816 and not sample.warnings
    assert sample.composition == {"O": 1272, "P": 222, "Ba": 322}


def test_reads_only_first_frame_and_skips_unknown(tmp_path):
    s = late.read_xyz(write(tmp_path, "3\nc\nBa1 0 0 0\nO2- 1 0 0\nXx 2 0 0\n1\nc\nW 0 0 0\n"))
    assert s.symbols.tolist() == ["Ba", "O"]
    assert len(s.warnings) == 2


@pytest.mark.parametrize("text", ["", "hello\n", "0\n\n", "1\nc\nBa 0 0\n", "1\nc\nBa 0 0 x\n", "1\nc\nBa 0 0 nan\n"])
def test_bad_files(tmp_path, text):
    with pytest.raises(ValueError):
        late.read_xyz(write(tmp_path, text))


@pytest.mark.parametrize("text, expected", [
    ("ba", "Ba"), (" BA ", "Ba"), ("Ba12", "Ba"), ("O2-", "O"), ("Xx", None), ("", None), ("Bar", None)])
def test_normalize_element(text, expected):
    assert late.normalize_element(text) == expected


def test_parse_radius():
    assert late.parse_radius(" 3,5 ") == 3.5
    for bad in ("", "abc", "0", "-1", "nan", "inf"):
        with pytest.raises(ValueError):
            late.parse_radius(bad)
