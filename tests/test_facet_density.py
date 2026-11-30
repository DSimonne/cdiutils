"""Tests of FacetDensityAnalyser on synthetic faceted crystals."""

import numpy as np
import pytest

from cdiutils.facetanalysis import FacetDensityAnalyser


def truncated_octahedron(size=60, cube=17, octa=24, rotation=None):
    """Support bounded by {100} (cube) and {111} (octahedron) planes.

    Args:
        size (int): array size.
        cube (float): half width of the {100} facets (voxels).
        octa (float): |x| + |y| + |z| limit of the {111} facets.
        rotation (np.ndarray): crystal-to-lab rotation (default identity).

    Returns:
        np.ndarray: boolean support.
    """
    rotation = np.eye(3) if rotation is None else rotation
    grid = np.indices((size, size, size)).reshape(3, -1).T - size / 2
    crystal = grid @ rotation  # lab -> crystal (rotation is orthogonal)
    inside = (np.abs(crystal).max(1) <= cube) & (
        np.abs(crystal).sum(1) <= octa
    )
    return inside.reshape(size, size, size)


@pytest.fixture(scope="module")
def tilted():
    """Truncated octahedron with [111] along the vertical (axis 1)."""
    top = np.ones(3) / np.sqrt(3)
    rotation = FacetDensityAnalyser._align(top, [0, 1, 0])
    return truncated_octahedron(rotation=rotation), rotation


def test_cubic_families():
    families = FacetDensityAnalyser.cubic_families(1)
    assert set(families) == {"{100}", "{110}", "{111}"}
    assert len(families["{111}"]) == 8
    assert len(FacetDensityAnalyser.cubic_families(3)["{321}"]) == 48


def test_symmetry_of_111_top():
    ops = FacetDensityAnalyser.symmetry_operations((1, 1, 1))
    assert len(ops) == 6  # C3v
    label = FacetDensityAnalyser.orbit_label((1, 1, -1))
    assert label == "(-111)(1-11)(11-1)"


def test_chance_levels_increase_with_index():
    low = FacetDensityAnalyser.chance_level(1, 4.0, n_grid=5000)
    high = FacetDensityAnalyser.chance_level(3, 4.0, n_grid=5000)
    assert low < 0.06 < high


def test_no_gap_in_a_single_part(tilted):
    support, _ = tilted
    assert not FacetDensityAnalyser.planar_gap(support).any()


def test_finds_and_indexes_the_facets(tilted):
    support, _ = tilted
    analyser = FacetDensityAnalyser(support, top=(1, 1, 1), min_count=20)
    reference = analyser.analyse()
    families = {
        f["family"] for f in reference["facets"] if f["kind"] == "facet"
    }
    assert {"{100}", "{111}"} <= families
    assert reference["orientation_cost_deg"] < 4


def test_gap_faces_are_internal(tilted):
    support, rotation = tilted
    cut = support.copy()
    normal = rotation @ np.array([1, 1, -1]) / np.sqrt(3)
    distance = (np.indices(cut.shape).reshape(3, -1).T - 30) @ normal
    cut[np.abs(distance.reshape(cut.shape)) < 1.2] = False
    analyser = FacetDensityAnalyser(cut, top=(1, 1, 1), min_count=20)
    analyser.analyse()
    _, boundary = analyser.statistics({"one": np.ones(cut.shape)})
    assert set(boundary.side) == {"+n side", "-n side"}
    # with one reflection the in-plane axes are only defined up to the
    # symmetry around the top: any member of the {111} side orbit is right
    plane = tuple(
        int(v) for v in boundary.plane.iloc[0].strip("()").split(",")
    )
    label = FacetDensityAnalyser.orbit_label(plane)
    side_orbits = (
        FacetDensityAnalyser.orbit_label((1, 1, -1)),
        FacetDensityAnalyser.orbit_label((-1, -1, 1)),
    )
    assert label in side_orbits


def test_stereographic_projection():
    # the vertical (CXI y) projects to the centre, a horizontal vector to
    # the rim (90 deg)
    x, y = FacetDensityAnalyser.stereographic(np.array([[0, 1, 0], [1, 0, 0]]))
    np.testing.assert_allclose([x[0], y[0]], [0, 0], atol=1e-9)
    assert np.isclose(np.hypot(x[1], y[1]), 90)


@pytest.fixture(scope="module")
def tilted_reference(tilted):
    """Reference analysis of the sharp tilted crystal."""
    support, _ = tilted
    analyser = FacetDensityAnalyser(support, top=(1, 1, 1), min_count=20)
    return analyser.analyse()


def test_junctions_edges_and_corners(tilted, tilted_reference):
    support, _ = tilted
    analyser = FacetDensityAnalyser.from_reference(support, tilted_reference)
    junctions = analyser.junctions({"one": np.ones(support.shape)})
    assert {"edge", "corner"} <= set(junctions.kind)
    edges = junctions[junctions.kind == "edge"]
    # cubic dihedral angles: {100}/{111} 54.7 deg, {111}/{111} 70.5 deg,
    # {100}/{100} 90 deg (between facet normals)
    expected = np.array([54.74, 70.53, 90.0, 109.47])
    misfit = np.abs(edges.dihedral_deg.values[:, None] - expected).min(1)
    assert np.median(misfit) < 5
    assert np.allclose(edges.one_surface, 1)


def test_rounded_edges_are_detected(tilted, tilted_reference):
    support, _ = tilted
    from scipy import ndimage

    rounded = ndimage.gaussian_filter(support.astype(float), 3) > 0.5
    sharp = FacetDensityAnalyser.from_reference(
        support, tilted_reference
    ).junctions()
    soft = FacetDensityAnalyser.from_reference(
        rounded, tilted_reference
    ).junctions()
    edges_sharp = sharp[sharp.kind == "edge"]
    edges_soft = soft[soft.kind == "edge"]
    assert edges_soft.rounding_deg.median() > edges_sharp.rounding_deg.median()
    assert (
        edges_soft.unassigned_share.median()
        > edges_sharp.unassigned_share.median()
    )


def test_amplitude_normals_match_support_normals(tilted):
    support, _ = tilted
    from scipy import ndimage

    amplitude = ndimage.gaussian_filter(support.astype(float), 1.0)
    _, from_support = FacetDensityAnalyser.surface_normals(support)
    _, from_amplitude = FacetDensityAnalyser.surface_normals(
        support, amplitude=amplitude
    )
    angles = np.degrees(
        np.arccos(np.clip((from_support * from_amplitude).sum(1), -1, 1))
    )
    assert np.median(angles) < 5


def test_stability_over_an_iso_band(tilted, tilted_reference):
    support, _ = tilted
    from scipy import ndimage

    smooth = ndimage.gaussian_filter(support.astype(float), 1.0)
    supports = {f"iso{level}": smooth > level for level in (0.4, 0.5, 0.6)}
    facets, junctions, facet_summary, junction_summary = (
        FacetDensityAnalyser.stability(supports, tilted_reference)
    )
    assert set(facets.support) == set(supports)
    big = facet_summary[facet_summary.voxels > 60]
    assert (big.found_share == 1).all()
    assert not junction_summary.empty
