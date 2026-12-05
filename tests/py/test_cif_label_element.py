"""CIF site element from the leading symbol of _atom_site_label (no type symbol).

Known differences from ASE (deliberate; see test_known_difference_*):

- "Carbon1" (no type symbol): fastatoms raises, because the letters after "C"
  form a word, and ASE reads it as calcium ("Ca").
- "SI1" (no type symbol): fastatoms reads the symbol "SI" as silicon, ASE reads
  the first letter and gives sulfur.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import fastatoms

# Antigorite-style labels: three leading letters ("SiT", "MgM") are a symbol
# followed by a site name, not a word. No _atom_site_type_symbol column.
LABEL_CIF = """\
data_antigorite_labels
_cell_length_a 5.3
_cell_length_b 9.2
_cell_length_c 7.3
_cell_angle_alpha 90
_cell_angle_beta 100.5
_cell_angle_gamma 90
loop_
_atom_site_label
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
SiT1 0.1 0.25 0.2
MgM1 0.5 0.5 0.5
O1 0.3 0.25 0.6
OH1 0.7 0.75 0.1
H1 0.2 0.3 0.4
"""

EXPECTED_SYMBOLS = ["Si", "Mg", "O", "O", "H"]
EXPECTED_LABELS = ["SiT1", "MgM1", "O1", "OH1", "H1"]


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "labels.cif"
    path.write_text(text, encoding="utf-8")
    return path


def test_label_prefix_gives_element_and_keeps_label(tmp_path: Path) -> None:
    atoms = fastatoms.read(_write(tmp_path, LABEL_CIF), format="cif")
    assert list(atoms.symbols) == EXPECTED_SYMBOLS
    assert list(atoms.labels) == EXPECTED_LABELS


def test_label_without_element_prefix_raises(tmp_path: Path) -> None:
    text = LABEL_CIF.replace("H1 0.2 0.3 0.4", "1X 0.2 0.3 0.4")
    with pytest.raises(fastatoms.FormatError, match="cannot determine the element"):
        fastatoms.read(_write(tmp_path, text), format="cif")


def test_label_prefix_matches_ase(tmp_path: Path) -> None:
    ase_io = pytest.importorskip("ase.io")
    path = _write(tmp_path, LABEL_CIF)
    ours = fastatoms.read(path, format="cif")
    theirs = ase_io.read(path, format="cif")
    assert list(ours.symbols) == theirs.get_chemical_symbols()
    np.testing.assert_allclose(np.asarray(ours.positions), theirs.get_positions(), atol=1e-6)
    np.testing.assert_allclose(np.asarray(ours.cell), np.asarray(theirs.cell), atol=1e-6)


def _single_site_cif(label: str) -> str:
    return LABEL_CIF.split("loop_", 1)[0] + (
        f"loop_\n_atom_site_label\n_atom_site_fract_x\n_atom_site_fract_y\n_atom_site_fract_z\n{label} 0.1 0.2 0.3\n"
    )


def test_label_word_sodium_raises(tmp_path: Path) -> None:
    """The label "Sodium1" (no type symbol) is a word, not an element: it raises.

    The symbol "So" is not an element, and "S" is followed by a lowercase
    letter, so no prefix counts. ASE also raises (KeyError 'So').
    """
    ase_io = pytest.importorskip("ase.io")
    path = _write(tmp_path, _single_site_cif("Sodium1"))
    with pytest.raises(fastatoms.FormatError, match="cannot determine the element"):
        fastatoms.read(path, format="cif")
    with pytest.raises(KeyError):
        ase_io.read(path, format="cif")


def test_known_difference_word_label_carbon_raises(tmp_path: Path) -> None:
    """Known difference (deliberate): the label "Carbon1" (no type symbol) raises.

    Shrunk input: one site, label "Carbon1", no _atom_site_type_symbol column.
    The "C" of "Carbon" is followed by a lowercase letter, so it is not read as
    a symbol. A word-like label raises instead of silently becoming a wrong
    element. ASE reads the same label as calcium ("Ca").
    """
    ase_io = pytest.importorskip("ase.io")
    path = _write(tmp_path, _single_site_cif("Carbon1"))
    with pytest.raises(fastatoms.FormatError, match="cannot determine the element"):
        fastatoms.read(path, format="cif")
    assert ase_io.read(path, format="cif").get_chemical_symbols() == ["Ca"]


def test_known_difference_upper_case_symbol_label(tmp_path: Path) -> None:
    """Known difference from ASE: the label "SI1" with no type symbol.

    fastatoms reads the label through its symbol table, which ignores case, so
    "SI" is Si. ASE reads the first letter and gives S. This comes from the
    label-as-type-symbol path that predates the prefix rule, not from it.
    """
    ase_io = pytest.importorskip("ase.io")
    path = _write(tmp_path, _single_site_cif("SI1"))
    assert list(fastatoms.read(path, format="cif").symbols) == ["Si"]
    assert ase_io.read(path, format="cif").get_chemical_symbols() == ["S"]
