import numpy as np
import pytest
import xarray as xr
from matplotlib import pyplot as plt

from movement.plots import plot_polar_histogram
from movement.utils.vector import cart2pol

plt.switch_backend("Agg")


@pytest.fixture
def cartesian_vectors():
    """Return a DataArray of 2D Cartesian vectors at known angles."""
    angles = np.array([0.0, 0.0, np.pi / 2, -np.pi / 2])
    data = np.stack([np.cos(angles), np.sin(angles)], axis=-1)
    return xr.DataArray(
        data,
        dims=["time", "space"],
        coords={"time": np.arange(len(angles)), "space": ["x", "y"]},
    )


def test_plot_polar_histogram_cartesian_vectors(cartesian_vectors):
    """Test plotting a polar histogram from 2D Cartesian vectors."""
    fig, ax = plot_polar_histogram(cartesian_vectors, bin_width_deg=90)
    assert ax.name == "polar"
    assert ax.figure is fig
    assert ax.get_theta_direction() == -1
    assert ax.get_theta_offset() == 0
    assert len(ax.patches) == 4
    heights = np.array([p.get_height() for p in ax.patches])
    expected_density = np.array([0.0, 0.25, 0.5, 0.25]) / (np.pi / 2)
    np.testing.assert_allclose(heights, expected_density)
    tick_labels = [t.get_text() for t in ax.get_xticklabels()]
    assert tick_labels == [
        "0\N{DEGREE SIGN}",
        "45\N{DEGREE SIGN}",
        "90\N{DEGREE SIGN}",
        "135\N{DEGREE SIGN}",
        "180\N{DEGREE SIGN}",
        "-135\N{DEGREE SIGN}",
        "-90\N{DEGREE SIGN}",
        "-45\N{DEGREE SIGN}",
    ]
    plt.close(fig)


def test_plot_polar_histogram_polar_vectors(cartesian_vectors):
    """Test plotting a polar histogram from polar-coordinate vectors."""
    polar_vectors = cart2pol(cartesian_vectors)
    fig, ax = plot_polar_histogram(polar_vectors, bin_width_deg=90)
    assert ax.name == "polar"
    assert len(ax.patches) == 4
    plt.close(fig)


def test_plot_polar_histogram_angles_directly(cartesian_vectors):
    """Test plotting a polar histogram from a DataArray of angles."""
    angles = cart2pol(cartesian_vectors).sel(space_pol="phi", drop=True)
    fig, ax = plot_polar_histogram(angles, bin_width_deg=30)
    assert ax.name == "polar"
    assert len(ax.patches) == 12
    plt.close(fig)


def test_plot_polar_histogram_with_nans(cartesian_vectors):
    """Test that NaN values are ignored when plotting the histogram."""
    vectors_with_nans = cartesian_vectors.copy(deep=True)
    vectors_with_nans.loc[0, :] = np.nan
    fig, ax = plot_polar_histogram(
        vectors_with_nans, bin_width_deg=90, density=False
    )
    heights = np.array([p.get_height() for p in ax.patches])
    np.testing.assert_allclose(heights.sum(), 3.0)
    plt.close(fig)


def test_plot_polar_histogram_existing_ax_and_kwargs(cartesian_vectors):
    """Test passing an existing polar axes and custom hist kwargs."""
    fig, ax = plt.subplots(subplot_kw={"projection": "polar"})
    ret_fig, ret_ax = plot_polar_histogram(
        cartesian_vectors,
        ax=ax,
        bins=8,
        density=False,
        color="tab:orange",
    )
    assert ret_fig is fig
    assert ret_ax is ax
    assert len(ax.patches) == 8
    heights = np.array([p.get_height() for p in ax.patches])
    np.testing.assert_allclose(heights.sum(), 4.0)
    plt.close(fig)


def test_plot_polar_histogram_invalid_space_coords():
    """Test raising ValueError when 3D space coordinates are passed."""
    da_3d = xr.DataArray(
        np.zeros((5, 3)),
        dims=["time", "space"],
        coords={"time": np.arange(5), "space": ["x", "y", "z"]},
    )
    with pytest.raises(ValueError, match="space"):
        plot_polar_histogram(da_3d)


@pytest.mark.parametrize("bad_width", [0, -15])
def test_plot_polar_histogram_invalid_bin_width(cartesian_vectors, bad_width):
    """Test raising ValueError when bin_width_deg is not positive."""
    with pytest.raises(ValueError, match="bin_width_deg must be positive"):
        plot_polar_histogram(cartesian_vectors, bin_width_deg=bad_width)


def test_plot_polar_histogram_non_polar_ax(cartesian_vectors):
    """Test raising ValueError when a non-polar Axes is provided."""
    fig, ax = plt.subplots()
    with pytest.raises(ValueError, match="PolarAxes"):
        plot_polar_histogram(cartesian_vectors, ax=ax)
    plt.close(fig)
