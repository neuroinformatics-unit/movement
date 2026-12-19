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


@pytest.mark.parametrize(
    "input_kind",
    [
        "cartesian",
        "polar",
        "angles",
        "angles_0_to_2pi",
        "angles_unwrapped",
    ],
)
def test_plot_polar_histogram_input_variants(cartesian_vectors, input_kind):
    """Test plotting from vectors and angles across different angle ranges."""
    angles = cart2pol(cartesian_vectors).sel(space_pol="phi", drop=True)
    if input_kind == "cartesian":
        da = cartesian_vectors
    elif input_kind == "polar":
        da = cart2pol(cartesian_vectors)
    elif input_kind == "angles":
        da = angles
    elif input_kind == "angles_0_to_2pi":
        da = angles % (2 * np.pi)
    else:
        da = angles + 4 * np.pi

    fig, ax, hist_info = plot_polar_histogram(da, bin_width_deg=90)
    assert ax.name == "polar"
    assert ax.figure is fig
    assert ax.get_theta_direction() == -1
    assert ax.get_theta_offset() == 0
    expected_bins = np.linspace(-np.pi, np.pi, 5)
    expected_density = np.array([0.0, 0.25, 0.5, 0.25]) / (np.pi / 2)
    np.testing.assert_allclose(hist_info["bins"], expected_bins)
    np.testing.assert_allclose(hist_info["n"], expected_density)
    plt.close(fig)


def test_plot_polar_histogram_pools_individuals(two_individuals):
    """Test that multiple individuals are pooled into a single histogram."""
    snout_positions = two_individuals.sel(keypoint="snout")
    fig, _, hist_info = plot_polar_histogram(
        snout_positions, bin_width_deg=90, density=False
    )
    # id_0 snout is in upper half-plane (phi in (0, pi/2]),
    # id_1 snout is in lower half-plane (phi in [-pi/2, 0))
    np.testing.assert_allclose(hist_info["n"].sum(), 8.0)
    plt.close(fig)


def test_plot_polar_histogram_with_nans(cartesian_vectors):
    """Test that NaN values are ignored when plotting the histogram."""
    vectors_with_nans = cartesian_vectors.copy(deep=True)
    vectors_with_nans.loc[0, :] = np.nan
    fig, _, hist_info = plot_polar_histogram(
        vectors_with_nans, bin_width_deg=90, density=False
    )
    np.testing.assert_allclose(hist_info["n"].sum(), 3.0)
    plt.close(fig)


def test_plot_polar_histogram_integer_bins_and_existing_ax(cartesian_vectors):
    """Test integer bins span [-pi, pi] on an existing polar axes."""
    fig, ax = plt.subplots(subplot_kw={"projection": "polar"})
    ret_fig, ret_ax, hist_info = plot_polar_histogram(
        cartesian_vectors,
        ax=ax,
        bins=8,
        density=False,
        color="tab:orange",
    )
    assert ret_fig is fig
    assert ret_ax is ax
    np.testing.assert_allclose(
        hist_info["bins"], np.linspace(-np.pi, np.pi, 9)
    )
    np.testing.assert_allclose(hist_info["n"].sum(), 4.0)
    plt.close(fig)


def test_plot_polar_histogram_theta_options_and_formatter(cartesian_vectors):
    """Test theta orientation options and dynamic degree tick formatting."""
    fig, ax, _ = plot_polar_histogram(
        cartesian_vectors,
        theta_zero_location="N",
        theta_direction="counterclockwise",
    )
    assert ax.get_theta_direction() == 1
    assert np.isclose(ax.get_theta_offset(), np.pi / 2)
    # Changing ticks dynamically updates labels via FuncFormatter
    ax.set_xticks(np.deg2rad([0, 90, 180, 270]))
    fig.canvas.draw()
    labels = [t.get_text() for t in ax.get_xticklabels()]
    assert labels == [
        "0\N{DEGREE SIGN}",
        "90\N{DEGREE SIGN}",
        "180\N{DEGREE SIGN}",
        "-90\N{DEGREE SIGN}",
    ]
    plt.close(fig)


def test_plot_polar_histogram_invalid_type():
    """Test raising TypeError when input is not an xarray.DataArray."""
    with pytest.raises(TypeError, match="Expected an xarray.DataArray"):
        plot_polar_histogram(np.zeros((5, 2)))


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
