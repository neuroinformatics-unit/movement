(target-gui)=
# Graphical User Interface

The `movement` graphical user interface (GUI), powered by our custom plugin for
[napari](napari:), makes it easy to view and explore `movement`
motion tracks. Currently, you can use it to
visualise 2D [movement datasets](target-poses-and-bboxes-dataset)
as points, tracks, and rectangular bounding boxes (if defined) overlaid on
video frames, to manually [correct tracking errors](target-edit-tracked-data),
and to define regions of interest (RoIs).

The `napari` plugin is shipped with the `movement` package starting from
version `0.1.0`.  To use it, you need to
[install the package](target-installation) with a method that
includes the `napari` dependency.


## Launch the GUI

To launch the `movement` GUI, type the following command in your terminal:

```sh
movement launch
```

This is equivalent to running `napari -w movement` and will open the `napari`
window with the `movement` widget docked on the
right-hand side, as in the [screenshot](target-widget-screenshot) below.

In `napari`, data is typically loaded into [layers](napari:guides/layers.html),
which can be reordered and toggled for visibility in the layers list panel.
For example, keypoint data can be added as a
[points layer](napari:howtos/layers/points.html) or a [tracks layer](napari:howtos/layers/tracks.html),
while image stacks (including videos) can be added as
[image layers](napari:howtos/layers/image.html).
Below, we'll explain how to do this.

## Load a background layer

Though this is not strictly necessary, it is usually informative to
view the keypoints overlaid on a background that provides
some spatial context. You can either [load the video](target-load-video)
corresponding to the dataset, or [load a single image](target-load-frame) (e.g., a still frame derived from that video).
You can do this by dragging and dropping the corresponding video or image file onto the
`napari` window or by using the `File > Open File(s)` menu option.


(target-load-video)=
### Load a video

Upon loading a video file into `napari`, you will be prompted
via a pop-up dialog to select the reader.
Choose the `video` reader—corresponding to the
[`napari-video`](https://github.com/janclemenslab/napari-video)
plugin—and click `OK`. You can optionally select to remember this reader
for all files with the same extension.


![napari video reader](../_static/napari_video_reader.png)


`napari-video` will load the video as an image stack with a slider
at the bottom that you can use to navigate through frames.
You may also use the left and right arrow keys to navigate
frame-by-frame.


![napari video slider](../_static/napari_video_slider.png)

Clicking on the play button will start the video playback at a default
rate of 10 frames per second. You can adjust the playback speed by right-clicking on the
play button, or by opening the `napari > Preferences` menu
(`File > Preferences` on Windows) and changing
the `Playback frames per second` setting.

(target-video-playback-limitations)=
:::{admonition} Video playback limitations
:class: warning

- The video playback may freeze or stutter if you jump
  to a specific frame while the video is playing. We recommended pausing the playback first.
- `napari-video` may struggle to play videos at a high frame rate, depending
  on your hardware, the video resolution and codec. If you experience
  performance issues, such as the video freezing or skipping frames,
  try reducing the playback speed or fall back to
  using a [single image](target-load-frame) as a background.
:::


(target-load-frame)=
### Load an image

This usually means using a still frame extracted from the video, but in theory
you could use any image that's in the same coordinate system as the
tracking data. For example, you could use a schematic diagram of the arena,
as long as it has the same width and height as the video and is
properly aligned with the tracking data.

::: {dropdown} Extracting a still frame from a video
:color: info
:icon: info

You can use the command line tool [`ffmpeg`](https://www.ffmpeg.org/)
to extract a still frame from a video.

To extract the first frame of a video:

```sh
ffmpeg -i video.mp4 -frames:v 1 first-frame.png
```

To extract a frame at a specific time stamp (e.g. at 2 seconds):

```sh
ffmpeg -i video.mp4 -ss 00:00:02 -frames:v 1 frame-2sec.png
```
:::

Dragging and dropping the image file onto the `napari` window
(or opening it via the `File` menu) will load the image
as a single 2D frame without a slider.

(target-load-tracked-data)=
## Load tracked data

Now you are ready to load some motion tracks over your chosen background layer.

On the right-hand side of the window you should see
an expanded `Load tracked data` menu. You can load data from
one of the [supported third-party formats](target-supported-formats)
or from a [netCDF file](target-netcdf) saved with `movement`
(expand the dropdown below for the precise requirements).

::: {dropdown} netCDF files compatible with the GUI
:color: info
:icon: info

(target-gui-compatible-netcdf)=

Only netCDF files that store a valid, 2D, single-view
[movement dataset](target-poses-and-bboxes-dataset) can be opened in the GUI.
Practically, this means:

- The dataset's `ds_type` attribute must be set to `poses` or `bboxes`.
- The data variables, dimensions, and coordinates must satisfy the
  [dataset structure requirements](target-dataset-structure) for that `ds_type`.
  For example, a `poses` dataset must provide both `position` and `confidence`.
- The data must be 2D, i.e. the `space` coordinates must be `x` and `y`.
- The required data variables (`position`, `confidence`, and `shape`
  for `bboxes`) must only have the dimensions `time`, `space`, `individual`,
  and `keypoint` for `poses`.


Below is a small example showing how to save a GUI-compatible
netCDF file with `movement`:

```python
from movement.io import load_dataset, save_dataset
from movement.filtering import rolling_filter

ds_orig = load_dataset(
    "path/to/my_data.h5", source_software="DeepLabCut", fps=30
)

# Create a copy to avoid modifying the original dataset
ds_new = ds_orig.copy()

# Apply some processing to the position data variable.
# e.g. a rolling median filter
ds_new["position"] = rolling_filter(
    ds_orig["position"], window=5, statistic="median"
)

# Save the processed dataset to a netCDF file
save_dataset(ds_new, "my_data_processed.nc")
```

Because `ds_new` is copied from the original dataset, it retains all required
attributes and structure. Note that the data variable remains named `position`
after processing, as expected.

:::

To load tracked data in `napari`:

1. From the `source software` dropdown menu select the name of the tracking software you used to generate the data (e.g. "DeepLabCut"), or choose "movement" if you are loading a `movement` netCDF file.
2. Set the `fps` (frames per second) of the video the data refers to. This only changes the time units shown when you hover over a keypoint. An unknown `fps` can be set to `1`, which makes the displayed time equal to the frame index.
The `fps` option is disabled when loading a `movement` netCDF file, because the `fps` is read from the file's attributes and shown in the box once the file is loaded.
3. Specify the file containing the tracked data. You can paste the path to the file directly in the text box, or click `Browse` to use the file browser.
4. Click `Load`.


The data will be loaded into the viewer as a
[points layer](napari:howtos/layers/points.html) and as a [tracks layer](napari:howtos/layers/tracks.html).
If the input file is a bounding boxes dataset, an additional napari [shapes layer](napari:howtos/layers/shapes.html) is loaded.
By default, the data is added at the top of the layer list and the points layer is selected.

For a poses dataset, you will see a view similar to this:

(target-widget-screenshot)=

![napari with poses dataset loaded](../_static/napari_poses_layers.png)

And for a bounding boxes dataset, you will see a view more like the one below:

![napari with bboxes dataset loaded](../_static/napari_bboxes_layers.png)


Note the additional bounding boxes layer that is loaded for bounding boxes datasets. For both poses and bounding boxes datasets, you can toggle the visibility of any of these layers by clicking on the eye icon.

(target-points-layer)=
### The points layer
The points layer shows the data for the current frame.

The keypoints are represented as points, colour-coded by
keypoint for single-individual datasets, or by individual for
multi-individual datasets. In datasets with one keypoint per individual, or no keypoint dimension,
the points are always colour-coded by individual.

With the [points layer](napari:howtos/layers/points.html) selected,
if we enable the `display_text` option in the
layer controls panel, the keypoint name will be displayed on the lower right corner of each point. If the
dataset has no keypoint dimension, the individual name is shown instead.

Hovering with your mouse over a point
(with the points layer selected) will
bring up a tooltip containing the properties of that point: the individual and keypoint it represents,
the confidence score provided by the source software,
and the time in seconds (calculated based on the frame number and
the `fps` value).

:::{note}
For datasets with individual-wise confidence, all keypoints of an individual share the same score in the tooltip for each frame.
:::

![napari points tooltip](../_static/napari_points_tooltip.png)



Using the frame slider at the bottom of the window, you can move through
the frames of the dataset, and the points and video (if loaded) will update
in sync.

:::{admonition} Changing markers size, colour and shape
:class: tip

You can change the size, the colour and the shape of any selected markers using the
[points layer](napari:howtos/layers/points.html) controls panel.

You can use the following keyboard shortcuts to toggle the markers selection:
- To select all the markers in the current frame, press `A`.
- To select all the markers in all the loaded frames, press `Shift + A`.
- To unselect the currently selected markers, press the relevant keyboard shortcut again.

You can find all the [keyboard shortcuts](napari:guides/preferences.html#shortcuts) in the top menu of the
`napari` window, under `Preferences > Shortcuts`.

:::

(target-tracks-layer)=
### The tracks layer

The tracks layer allows us to visualise data before and after the current frame.
Remember that the current frame is determined by the position of the frame slider.

The trajectory made up of all positions of a keypoint on all frames before the current frame is called _tail_.
Similarly, its trajectory on all frames after the current frame is called _head_.

Both tail and head tracks are represented as lines connecting a single keypoint across frames. The colour of the tracks follows
the colour of the markers, and the length of the tracks can be adjusted in the
[tracks layer](napari:howtos/layers/tracks.html) controls panel, with the `tail length` and `head length` sliders.

When the `tail length` slider is at its maximum position, the tail track show the trajectory of the
keypoints from the start of the video until the current frame. When the `head length` slider is at its maximum position,
the head track shows the trajectory of the keypoints from the current frame until the end of the video.

For example, in the screenshot below, we can see from the tracks layer control panel that the
selected layer shows the trajectories of the keypoints from the current frame until the
end of the video.


![napari tracks sliders](../_static/napari_tracks_sliders.png)


You can also use the [tracks layer](napari:howtos/layers/tracks.html) controls panel to
change the colormap of a selected tracks layer.


:::{admonition} Some caveats regarding the  [tracks layer](napari:howtos/layers/tracks.html)
:class: warning

- Currently there is no support in `napari` for fine control
over the length of the tail and head tracks. However, we are
working on a workaround, stay tuned!

- Also note that currently the `show ID` checkbox in the [tracks layer](napari:howtos/layers/tracks.html) controls panel refers to
an internal napari track ID, rather than the individual or the keypoint ID. This is a known issue and we are working on a fix or workaround.
:::

### The boxes layer

The boxes layer is loaded for bounding boxes datasets only. It shows the bounding boxes for the current frame, as rectangles color-coded by individual.

The name of the individual is shown in the lower left of the bounding box by default. This can be toggled by selecting the [shapes layer](napari:howtos/layers/shapes.html) in the layer list and clicking the `display text` checkbox in the layer controls panel.

As with tracks and points, you can use the frame slider at the bottom of the viewer to move through the frames of the dataset. This will update the bounding boxes and the rest of the loaded data in sync.

:::{admonition} Changing bounding box size, colour and shape
:class: tip

You can change edge and face colour as well as the positions of a bounding box's corner vertices using the
[shapes layer](napari:howtos/layers/shapes.html) controls panel.

You can use the following keyboard shortcuts to toggle the bounding boxes selection:
- To select all the bounding boxes in the current frame, enable the select shapes tool (`5` or `S`) and press `A`.
- To deselect, click off of the bounding boxes.
- Individual vertices can be selected instead of the entire rectangle using the select vertex tool: `4` or `D`.

You can find all the [keyboard shortcuts](napari:guides/preferences.html#shortcuts) in the top menu of the
`napari` window, under `Preferences > Shortcuts`.

:::

(target-edit-tracked-data)=
## Edit tracked data

Pose estimation models occasionally produce errors such as mis-localised
keypoints and false-positive detections in the background, which automated
post-processing (e.g. {ref}`filtering or interpolation <sphx_glr_examples_filter_and_interpolate.py>`)
cannot fully resolve.
The `movement` GUI lets you correct these prediction errors by interactively
[editing the keypoints](target-edit-types) on the
[points layer](target-points-layer) created when you
[load the tracked dataset](target-load-tracked-data).

Editing involves the following parts of the GUI:

- The viewer, where you select and edit keypoints on the points layer.
- The [select](target-select-keypoints) and
  [remove](target-remove-keypoints) buttons in the layer controls panel,
  which let you pick keypoints and delete them.
  Adding new keypoints is not yet supported.
- The `Edit tracked data` menu on the right-hand side of the window,
  which holds the [editing options](target-edit-types) and the buttons to
  [reset edits](target-reset-edits). Expanding or collapsing it shows or
  hides the edit timeline.
- The [edit timeline](target-edit-timeline) at the bottom of the
  window, which provides a visual summary of all edited frames and lets
  you navigate to them.
- The `Save tracked data` menu, which lets you
  [save your changes](target-save-edits) to a file.

![napari GUI elements involved in editing tracked data](../_static/napari_edit_overview.png)

:::{warning}
Editing is currently supported for poses datasets only.
While the keypoints in bounding boxes datasets are editable, saving any
changes is not yet supported and will result in an error.
:::

(target-select-keypoints)=
### Select keypoints

To start editing:

1. Select the points layer in the layer list.
2. Use the frame slider to go to the frame you want to correct.
3. In the layer controls panel, activate the *Select points* tool
   (the arrowhead icon, or press `S` or `3`).

With the *Select points* tool active, you can select keypoints directly in the
viewer using one of the following methods:

- Click a keypoint to select it.
- Hold `Shift` while clicking to select multiple keypoints.
- Drag a selection box to select a group of keypoints.

<video autoplay loop muted playsinline width="100%" aria-label="Selecting keypoints by clicking, Shift-clicking, and dragging a selection box">
  <source src="../_static/napari_select_keypoints.mp4" type="video/mp4">
</video>

:::{note}
Editing is disabled whenever the frame slider is controlling a non-time
dimension, e.g. after changing the order of the viewer axes or switching to 3D
view. Return to the 2D view with time as the leading axis to re-enable editing.
:::

(target-edit-types)=
### Edit types

When you edit a keypoint, the `Edit tracked data` menu expands and the
[edit timeline](target-edit-timeline) appears at the bottom of the window.
The timeline shows a solid line for the frame you edited, and a dashed
line for the current frame. The [tracks layer](target-tracks-layer)
updates automatically to stay in sync with the points layer, so trajectories
always reflect the current keypoint positions.

#### Move keypoints

To move the selected keypoint(s), drag them to the correct position.
Moved keypoints are shown as rings. Their confidence is set to `NaN`, since the model's score no longer applies.

Once a keypoint is moved, a boolean `edited` property is added to all points in the layer: it is `True` for moved keypoints and `False` for all others. Hover over a point to check: a moved keypoint's tooltip shows `edited: True`.

<video autoplay loop muted playsinline width="100%" aria-label="Dragging a keypoint to a new position, after which it is shown as a ring">
  <source src="../_static/napari_move_keypoints.mp4" type="video/mp4">
</video>

(target-remove-keypoints)=
#### Remove keypoints

To remove the selected keypoint(s), click the ✕ icon in the layer controls
panel, or press `Delete`, `Backspace`, or `1`.
Removed keypoints disappear from the viewer, and their confidence scores are
set to `NaN`.

<video autoplay loop muted playsinline width="100%" aria-label="Removing selected keypoints, which then disappear from the viewer">
  <source src="../_static/napari_remove_keypoints.mp4" type="video/mp4">
</video>

(target-edit-timeline)=
### Edit timeline

The edit timeline spans all frames of the dataset in the currently selected
`movement` points layer, and shows a solid vertical line for every frame
containing at least one edited keypoint.
A dashed line marks the current frame displayed in the viewer and
moves with the frame slider as you navigate through the frames.

You can interact with the timeline as follows:

| Action | Effect |
|---|---|
| Click a solid line | Go to the corresponding edited frame |
| Scroll up / down | Zoom in / out, centred on the cursor (e.g. to tell apart the lines of adjacent frames) |
| Click and drag | Pan along the timeline (when zoomed in) |
| Double-click | Reset the view to show all frames |

<video autoplay loop muted playsinline width="100%" aria-label="Clicking a solid line, zooming, panning, and resetting the edit timeline">
  <source src="../_static/napari_edit_timeline.mp4" type="video/mp4">
</video>

For datasets with multiple individuals, tick the `Display individuals`
checkbox in the `Edit tracked data` menu to split the timeline into one
row per individual. Each row's lines match the colour of that individual's
points, showing which individuals were corrected in which frames.
The checkbox is disabled for single-individual datasets.

<video autoplay loop muted playsinline width="100%" aria-label="Ticking Display individuals to split the edit timeline into one row per individual">
  <source src="../_static/napari_edit_timeline_individuals.mp4" type="video/mp4">
</video>

(target-reset-edits)=
### Reset edits

If you want to discard your corrections, the `Edit tracked data` menu
provides two buttons:

- `Reset current frame` reverts all edits made to keypoints in the
  frame currently shown in the viewer. Edits in other frames are kept.
- `Reset all frames` restores all edited keypoints in the loaded dataset.
  You will be asked to confirm before the edits are discarded.

Both buttons restore the dataset to the state it was in when you
[loaded it](target-load-tracked-data) into the viewer. This means
that if you [resumed an editing session](target-save-edits) from a
saved file, the edits already saved in that file are kept, and their
keypoints are still marked as edited.
Resetting does not change the file on disk, unless you
[save](target-save-edits) them.


(target-save-edits)=
### Save edits

To save your edits to a file:

1. Select the `movement` points layer that contains the edits in the layer list.
2. Expand the `Save tracked data` menu and click `Save`
   (enabled only when a `movement` points layer is selected).
3. In the dialog that opens, choose a location and enter a file name.
   The data is currently saved in `movement`'s native
   [netCDF](target-netcdf) format.

The saved file contains a valid
[movement poses dataset](target-poses-and-bboxes-dataset) with:

- the corrected `position` values; removed keypoints are stored as `NaN`;
- the `confidence` values, preserving their original dimensions:
  - point-wise `(time, keypoint, individual)`: confidence is set to `NaN` for
    edited keypoints in the edited frame, while all others retain their
    original values;
  - individual-wise `(time, individual)`: confidence is set to `NaN` for
    individuals with any edited keypoint in the edited frame, while all others retain
    their original values;
- a boolean `edited` data variable, with dimensions
  `(time, keypoint, individual)`, storing `True` for every edited keypoint and `False` for all others.

The `edited` variable is included only if at least one keypoint was edited.
Keypoints or individuals that end up with no data in any frame
(e.g. because all their points were removed) are dropped from the saved
dataset. Frames are never dropped: a frame whose points were all removed
is kept, with `NaN` values.

To resume editing later, [load](target-load-tracked-data) the saved
`.nc` file in the GUI: all previous edits are restored, so you can pick
up exactly where you left off.

:::{warning}
Only the data variables listed above are saved. Any other data variables in
the loaded file (e.g. derived quantities such as speed) are not carried over.
To avoid losing them, save to a new file rather than overwriting the original.
:::

:::{tip}
Because the edits are saved in the `edited` variable, you can use them in
your analysis, for example to report how many keypoints were corrected by
hand, or to compare results with and without the corrected frames.
See [](target-netcdf) for how to load the file in Python.
:::

(target-define-rois)=
## Define regions of interest

The `Define regions of interest` menu allows you to draw shapes on the
viewer and use them as `movement` {mod}`RoIs<movement.roi>` for analysis.

Each shape you draw represents a static region
that remains fixed across all frames.

:::{admonition} Terminology
:class: note

**Shape**
: Any geometric object you draw on the `napari` canvas
  (e.g. a polygon or a line). Shapes are grouped together in
  `napari` [shapes layers](napari:howtos/layers/shapes.html).

**Region**
: A named `napari` shape that `movement` recognises as a
: A named `napari` shape that `movement` recognises as an
  {mod}`RoI<movement.roi>` for analysis.

**Region layer**
: A `napari` [shapes layers](napari:howtos/layers/shapes.html) managed
  by `movement`, whose shapes are treated as **regions**.

:::


### Create a region layer

To define a region for your data, start by creating a region layer,
which will serve as a container. To do this:

1. Ensure a [background layer](target-load-video) is loaded so that you
   can see where you are drawing.
2. Expand the `Define regions of interest` menu on the right-hand side
   of the `napari` window.
3. Click the `Add new layer` button.

This will create a new region layer in the layer list and select it.
The layer also appears in the dropdown next to the `Add new layer` button.
The layer's default name is `regions`, but you can change it by double-clicking
on it in the layer list (this is the case for any `napari` layer).

![napari new region layer](../_static/napari_new_region_layer.png)

### Draw and edit regions

With the region layer selected, you can use the native `napari` shape tools
in the layer controls panel to draw shapes on the canvas.
Convenient keyboard shortcuts are available to select the shape drawing tools,
for example:

- `R`: rectangle tool
- `E`: ellipse tool
- `P`: polygon tool
- `L`: line tool

Tools are also provided for selecting, moving, transforming,
and deleting shapes, as well as for editing their vertices.
Hover over any tool button to see a tooltip describing what it does.
You can also copy-paste shapes within a layer.
See the [napari shapes layer guide](napari:howtos/layers/shapes.html) for
details on the drawing tools and how to use them.

Each shape you draw is automatically added to the widget's table of regions
on the right-hand side and auto-assigned a unique name
(e.g. `region`, `region_1`, `region_2`, etc.).

![napari drawing regions](../_static/napari_drawing_regions.png)

You can interact with the table in the following ways:

- **Select**: clicking a row in the table selects the corresponding shape
  on the canvas, and vice versa. This makes it easy to identify which
  shape corresponds to which table entry.
- **Rename**: double-click the name cell of a region to edit its name.
  Press `Enter` to confirm the change or `Escape` to cancel.
- **Delete**: select a shape on the canvas and press `Delete` (or
  `Backspace`) to remove it. The corresponding row will be removed from
  the table.

:::{admonition} Changing shape appearance
:class: tip

You can change the edge colour, face colour, edge width, and opacity of
shapes by selecting a shape (or multiple shapes)
and using the `napari` layer controls panel.
Once a shape's appearance has been adjusted, all subsequent shapes drawn in
the same layer will inherit those properties by default.

To display region names on the canvas, tick the `display text` checkbox
in the layer controls panel. The text colour follows the shape's edge
colour.
:::

### Save and load regions

You can save a region layer to a [GeoJSON](https://geojson.org/) file
and load it back later—or share it with collaborators. This also lets you
import drawn regions into your Python code using the
{func}`~movement.roi.load_rois` function.

To save a region layer:

1. Select a non-empty region layer you want to save,
   via the dropdown or the layer list.
2. Click `Save layer` and choose a destination file ending in a
   `.geojson` (or `.json`) extension.
   All regions in the layer are written to the chosen file.

To load a region layer:

1. Click `Load layer` and select a GeoJSON file previously saved with
   the `movement` GUI (or any file produced by {func}`~movement.roi.save_rois`).
2. A new region layer is created and automatically selected in the dropdown,
   with its regions shown in the table.

When regions are saved and reloaded, the underlying geometry is preserved
but the exact `napari` shape type may change (e.g. a `rectangle` reloads
as a `polygon`). Expand the dropdown below for details.

::: {dropdown} Using saved regions in Python
:color: info
:icon: info

Once you have saved a region layer to a GeoJSON file, you can load it
in Python with {func}`~movement.roi.load_rois`:

```python
from movement.roi import load_rois

rois = load_rois("path/to/regions.geojson")
```

This returns a list of {class}`~movement.roi.LineOfInterest` and/or
{class}`~movement.roi.PolygonOfInterest` objects, depending on the
shapes that were saved. The mapping between `napari` shape types and
`movement` RoI classes is as follows:

| drawn napari shape | movement RoI | reloaded napari shape |
|---|---|---|
| `line` | {class}`~movement.roi.LineOfInterest` | `path` |
| `path` | {class}`~movement.roi.LineOfInterest` | `path` |
| `polygon` | {class}`~movement.roi.PolygonOfInterest` | `polygon` |
| `rectangle` | {class}`~movement.roi.PolygonOfInterest` | `polygon` |
| `ellipse` | {class}`~movement.roi.PolygonOfInterest`\* | `polygon` |

\*Ellipses have no native GeoJSON representation and are approximated
as polygons. The approximation is accurate enough for most practical
purposes, but we encourage you to inspect the reloaded shape to ensure
it meets your needs. For more details on the shape-RoI conversion process,
refer to the {mod}`movement.napari.convert_roi` module documentation.

You can use the loaded RoI objects for analysis, for example:

- Pass a list of polygon regions to
  {func}`~movement.roi.compute_region_occupancy`.
- Call methods such as
  {meth}`~movement.roi.BaseRegionOfInterest.contains_point` or
  {meth}`~movement.roi.BaseRegionOfInterest.compute_distance_to`
  on individual RoIs.

See the {mod}`movement.roi` API reference for the full list of
available methods, and
{ref}`this example in our gallery <sphx_glr_examples_boundary_angles.py>`
for a complete walkthrough that loads GUI-drawn regions and uses them
for analysis.
:::

### Working with multiple region layers

You can use region layers to group related regions together.
For example, you might use one layer for "nesting zones" and another for
"foraging zones".

To add another region layer, click the `Add new layer` button again.
You can switch between region layers using the layers dropdown, or by
selecting the layer directly in the `napari` layer list—both are kept in sync.
The regions table updates to show only the shapes
belonging to the selected layer.

(target-export-video)=
## Export a video

You can export the current viewer view as an MP4 video.
This is useful for presentations and demos of annotated tracks, keypoints,
and regions of interest.

1. Stage the visualisation in `napari` using the layers and widgets you want
   to include, such as a background video or image, tracked data, and regions
   of interest.
2. Expand the `Export video` menu in the right-hand sidebar.
3. Set the `Start frame` and `Stop frame` to select the part of the recording
   to export, and adjust the `FPS` of the exported video if needed.
   When a `movement` dataset is selected, its `fps` is used by default.
4. Click `Export video` and choose a destination ending in `.mp4`.

The video is rendered frame by frame from the viewer canvas, so it includes
everything visible in the viewer at each selected frame.

