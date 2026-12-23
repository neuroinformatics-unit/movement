"""Dataclasses containing layer styles for napari."""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from napari.layers import Shapes
from napari.utils.color import ColorValue
from napari.utils.colormaps import ensure_colormap

DEFAULT_COLORMAP = "turbo"
EDITED_POINT_SYMBOL = "ring"


@dataclass
class LayerStyle:
    """Base class for napari layer styles."""

    name: str
    visible: bool = True
    blending: str = "translucent"

    def as_kwargs(self) -> dict:
        """Return the style properties as a dictionary of kwargs."""
        return self.__dict__


@dataclass
class PointsStyle(LayerStyle):
    """Style properties for a napari Points layer."""

    symbol: str = "disc"
    size: int = 10
    border_width: int = 0
    face_color: str | None = None
    face_color_cycle: list[tuple] | None = None
    face_colormap: str = DEFAULT_COLORMAP
    text: dict = field(
        default_factory=lambda: {
            "visible": False,
            "anchor": "lower_left",
            # it actually displays the text in the lower
            # _right_ corner of the marker
            "translation": 5,  # pixels
        }
    )

    def set_color_by(
        self,
        feature: str,
        features_df: pd.DataFrame,
        cmap: str | None = None,
    ) -> None:
        """Color markers and text by a column in the features DataFrame.

        Parameters
        ----------
        feature
            The column name in the features DataFrame to color by.
        features_df
            The features DataFrame containing the data to color by.
            It should contain the column specified in `feature`.
        cmap
            The name of the colormap to use, otherwise use the face_colormap.

        """
        # Set points and text to be colored by selected feature
        self.face_color = feature
        if "color" in self.text:
            self.text["color"].update({"feature": feature})
        else:
            self.text["color"] = {"feature": feature}

        # Get color cycle
        if cmap is None:
            cmap = self.face_colormap
        n_colors = len(features_df[feature].unique())
        color_cycle = _sample_colormap(n_colors, cmap)

        # Set color cycle for points and text
        self.face_color_cycle = color_cycle
        self.text["color"].update({"colormap": color_cycle})

    def set_text_by(self, feature: str) -> None:
        """Set the feature to display as text on the points layer.

        Parameters
        ----------
        feature
            The column name in the features DataFrame to use for text.

        """
        self.text["string"] = feature


@dataclass
class TracksStyle(LayerStyle):
    """Style properties for a napari Tracks layer."""

    blending: str = "opaque"
    colormap: str = DEFAULT_COLORMAP
    color_by: str | None = "track_id"
    head_length: int = 0  # frames
    tail_length: int = 30  # frames
    tail_width: int = 2

    def set_color_by(self, feature: str, cmap: str | None = None) -> None:
        """Color tracks by a column in the features DataFrame.

        Parameters
        ----------
        feature
            The column name in the features DataFrame to color by.

        cmap
            The name of the colormap to use. If not specified,
            DEFAULT_COLORMAP is used.

        """
        self.color_by = feature

        # Overwrite colormap if specified
        if cmap is not None:
            self.colormap = cmap


@dataclass
class BoxesStyle(LayerStyle):
    """Style properties for a napari Shapes layer containing bounding boxes."""

    edge_width: int = 3
    opacity: float = 1.0
    shape_type: str = "rectangle"
    face_color: str = "#FFFFFF00"  # transparent face
    edge_colormap: str = DEFAULT_COLORMAP
    text: dict = field(
        default_factory=lambda: {
            "visible": True,  # default visible text for bboxes
            "anchor": "lower_left",
            "translation": 5,  # pixels
        }
    )

    def set_color_by(
        self,
        feature: str,
        features_df: pd.DataFrame,
        cmap: str | None = None,
    ) -> None:
        """Color boxes and text by chosen column in the features DataFrame.

        Parameters
        ----------
        feature
            The column name in the features DataFrame to color shape edges
            and associated text by.
        features_df
            The features DataFrame containing the data for generating the
            colormap.
        cmap
            The name of the colormap to use, otherwise use the edge_colormap.

        Notes
        -----
        The input feature is expected to be a column in the features
        dataframe and it is used to define the color of the text. A factorized
        version of the feature ("<feature>_factorized") is used to define the
        edges color, and is also expected to be present in the features
        dataframe.

        """
        # Compute color cycle based on feature
        if cmap is None:
            cmap = self.edge_colormap
        n_colors = len(features_df[feature].unique())
        color_cycle = _sample_colormap(n_colors, cmap)

        # Set color for edges and text
        self.edge_color = feature + "_factorized"
        self.edge_color_cycle = color_cycle
        self.text["color"] = {"feature": feature}
        self.text["color"].update({"colormap": color_cycle})

    def set_text_by(self, feature: str) -> None:
        """Set the feature to display as text on the boxes layer.

        Parameters
        ----------
        feature
            The column name in the features DataFrame to use for text.

        """
        self.text["string"] = feature


@dataclass
class RegionsStyle(LayerStyle):
    """Style properties for a napari Shapes layer containing regions.

    The same ``color`` is applied to faces, edges, and text.
    The face color alpha is hardcoded to 0.25, while edges and text are
    fully opaque. Overall layer opacity is set to 1.0.
    """

    name: str = "Regions"
    color: str | tuple = "red"
    edge_width: float = 5.0
    opacity: float = 1.0
    text: dict = field(
        default_factory=lambda: {
            "visible": False,
            "anchor": "center",
        }
    )

    @property
    def face_color(self) -> ColorValue:
        """Return the face color with transparency applied."""
        color = ColorValue(self.color)
        color[-1] = 0.25  # this is hardcoded for now
        return color

    @property
    def edge_and_text_color(self) -> ColorValue:
        """Return the opaque color for edges and text."""
        color = ColorValue(self.color)
        color[-1] = 1.0
        return color

    def set_style_for_new_shapes(self, layer: Shapes) -> None:
        """Set the style that napari will apply to newly drawn shapes.

        napari uses current_* properties to style shapes as they are drawn.
        """
        layer.current_face_color = self.face_color
        layer.current_edge_color = self.edge_and_text_color
        layer.current_edge_width = self.edge_width

    def set_color_all_shapes(self, layer: Shapes) -> None:
        """Set colors on all existing shapes in a napari Shapes layer."""
        # Configure text appearance
        text_dict = layer.text.model_dump()
        text_dict.update(self.text)
        layer.text = text_dict
        layer.text.color = self.edge_and_text_color

        # Set layer opacity and per-shape face/edge colors
        layer.opacity = self.opacity
        n_shapes = len(layer.data)
        if n_shapes > 0:
            layer.face_color = [self.face_color] * n_shapes
            layer.edge_color = [self.edge_and_text_color] * n_shapes
            layer.edge_width = [self.edge_width] * n_shapes
            layer.text.string = "{name}"
            layer.text.refresh(layer.features)

        self.set_style_for_new_shapes(layer)


def _sample_colormap(n: int, cmap_name: str) -> list[tuple]:
    """Sample n equally-spaced colors from a napari colormap.

    This includes the endpoints of the colormap.
    """
    cmap = ensure_colormap(cmap_name)
    samples = np.linspace(0, len(cmap.colors) - 1, n).astype(int)
    return [tuple(cmap.colors[i]) for i in samples]


def color_feature(features: pd.DataFrame) -> str:
    """Return the feature to color points, tracks and boxes by.

    If poses of a single individual, color by keypoint, otherwise
    color by individual (bboxes, or poses of multiple individuals).
    """
    if "keypoint" in features and features["individual"].nunique() == 1:
        return "keypoint"
    return "individual"


def text_feature(features: pd.DataFrame) -> str:
    """Return the feature to display as text on points and boxes.

    If bboxes or poses with single keypoint, label with individual name,
    otherwise label with keypoint names (poses with multiple keypoints).
    """
    if "keypoint" in features and features["keypoint"].nunique() > 1:
        return "keypoint"
    return "individual"
