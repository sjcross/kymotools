import math

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Slider, SpanSelector

from kymotools.kymo import Track


class KymoSelector:
    def __init__(
        self,
        image: np.ndarray,
        px_min: float = 0,
        px_max: float = 255,
        channel: int | None = None,
    ):
        self._channel: int | None = channel
        self._abs_range_min: int = 0
        self._abs_range_max: int = (
            image.shape[1] - 1
        )  # Maximum number of frames minus 1
        self._range_min: int = self._abs_range_min
        self._range_max: int = self._abs_range_max
        self._px_min: float = px_min
        self._px_max: float = px_max
        self._min_slider: float | None = (
            None  # Sliders have to be retained to keep them active
        )
        self._max_slider: float | None = None
        self._plot = None

        self._create_plot(image)

    def _create_plot(self, image: np.ndarray) -> None:
        def on_span_select(range_min: float, range_max: float):
            self._range_min = max(self._abs_range_min, math.floor(range_min))
            self._range_max = min(self._abs_range_max, math.ceil(range_max))

        def update_min_intensity(val: float):
            self._px_min = val
            self._update_plot()

        def update_max_intensity(val: float):
            self._px_max = val
            self._update_plot()

        fig, ax1 = plt.subplots(1, figsize=(8, 5))
        fig.subplots_adjust(left=0.25, bottom=0.35)

        self._plot = ax1.imshow(  # pyright: ignore[reportUnknownMemberType]
            image,
            aspect=3,
            cmap="viridis",
            norm=mpl.colors.Normalize(vmin=self._px_min, vmax=self._px_max, clip=False),  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType, reportUnknownArgumentType]
        )
        ax1.set_xlabel("Frame", fontsize=12)  # pyright: ignore[reportUnknownMemberType]
        ax1.set_ylabel("Distance ($\u03bcm)", fontsize=12)  # pyright: ignore[reportUnknownMemberType]

        self._span_selector_trace = SpanSelector(
            ax1,
            on_span_select,
            "horizontal",
            useblit=True,
            props={"alpha": 0.5, "facecolor": "tab:blue"},
            interactive=True,
            drag_from_anywhere=True,
        )

        ax_min_int = fig.add_axes((0.25, 0.2, 0.65, 0.03))  # pyright: ignore[reportUnknownMemberType]
        self._min_slider = Slider(  # pyright: ignore[reportAttributeAccessIssue]
            ax=ax_min_int,
            label="Min intensity",
            valmin=0,
            valmax=255,  # Should be bit depth of image?
            valinit=self._px_min,
            valstep=1,
        )
        self._min_slider.on_changed(update_min_intensity)  # pyright: ignore[reportUnknownMemberType, reportAttributeAccessIssue, reportOptionalMemberAccess]

        ax_max_int = fig.add_axes((0.25, 0.1, 0.65, 0.03))  # pyright: ignore[reportUnknownMemberType]
        self._max_slider = Slider(  # pyright: ignore[reportAttributeAccessIssue]
            ax=ax_max_int,
            label="Max intensity",
            valmin=0,
            valmax=255,  # Should be bit depth of image?
            valinit=self._px_max,
            valstep=1,
        )
        self._max_slider.on_changed(update_max_intensity)  # pyright: ignore[reportUnknownMemberType, reportAttributeAccessIssue, reportOptionalMemberAccess]

    def _update_plot(self) -> None:
        self._plot.set_norm(  # pyright: ignore[reportOptionalMemberAccess]
            mpl.colors.Normalize(vmin=self._px_min, vmax=self._px_max, clip=False)  # pyright: ignore[reportAttributeAccessIssue, reportUnknownArgumentType, reportUnknownMemberType]
        )

    def get_display_range(self) -> tuple[float, float]:
        return (self._px_min, self._px_max)

    def get_frame_range(self) -> tuple[int, int]:
        return (self._range_min, self._range_max)


def remove_tracks_by_id(tracks: dict[int, Track]) -> None:
    ids_to_remove: list[str] = input(
        "Enter track IDs to remove (comma-separated list): "
    ).split(",")

    for id_to_remove in ids_to_remove:
        tracks.pop(int(id_to_remove))


def retain_tracks_by_id(tracks: dict[int, Track]) -> None:
    ids_to_retain: list[str] = input(
        "Enter track IDs to retain (comma-separated list): "
    ).split(",")

    ids_to_remove: list[int] = list(tracks)

    for id_to_retain in ids_to_retain:
        if len(id_to_retain) == 0:
            continue

        if int(id_to_retain) in ids_to_remove:
            ids_to_remove.remove(int(id_to_retain))

    for id_to_remove in ids_to_remove:
        tracks.pop(id_to_remove)
