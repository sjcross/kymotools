from __future__ import annotations

import csv
import math
import os
import random
import re
from enum import Enum
from importlib.resources import files

import imageio.v3 as io
import matplotlib.pyplot as plt
import numpy as np
import tifffile
from matplotlib.colors import hsv_to_rgb
from matplotlib.figure import Figure
from PIL import Image, ImageDraw, ImageFont

from kymotools.detect import gauss_1D, get_raw_profile
from kymotools.kymo import Peak, Track


def read_image(
    path: str, channel: int = 0, x_range: tuple[int, int] | None = None
) -> np.ndarray:
    image: np.ndarray = io.imread(path)  # pyright: ignore[reportUnknownMemberType]
    if len(image.shape) == 3:
        if image.shape[2] == 3:
            image = image[:, :, channel]
        elif image.shape[1] == 3:
            image = image[:, channel, :]
        else:
            image = image[channel, :, :]

    if x_range is not None:
        image = image[:, x_range[0] : x_range[1]]

    return image


def read_image_calibration(
    path: str,
) -> tuple[float | None, str | None, float | None, str | None] | None:
    spatial_scale: float | None = None
    spatial_units: str | None = None
    time_scale: float | None = None
    time_units: str | None = None

    # Checking for Lumicks metadata format
    info: str | None = io.immeta(path).get("Info")  # pyright: ignore[reportAssignmentType, reportUnknownMemberType]

    if info is not None and "Comment = {" in info:
        spatial_pattern = re.compile(r"Pixel size \((.+)\)\":.+([0-9]+\.[0-9]+)[^\r]")
        spatial_match = spatial_pattern.search(info)
        if spatial_match is not None:
            spatial_units = spatial_match[1]
            spatial_scale = float(spatial_match[2])

        time_pattern = re.compile(r"Line time \((.+)\)\":.+([0-9]+\.[0-9]+)[^\r]")
        time_match = time_pattern.search(info)
        time_scale = None
        if time_match is not None:
            time_units = time_match[1]
            time_scale = float(time_match[2])

    else:
        # Using plain tif calibration
        with tifffile.TiffFile(path) as tif:
            page = tif.pages[0]

            if isinstance(page, tifffile.TiffPage):
                tags = page.tags
            else:
                return None

            x_resolution = tags.get("XResolution")
            if x_resolution is not None:
                (time_cal, time_range) = x_resolution.value
                time_scale = time_range / time_cal
            else:
                time_scale = 1

            y_resolution = tags.get("YResolution")
            if y_resolution is not None:
                (spatial_cal, spatial_range) = y_resolution.value
                spatial_scale = spatial_range / spatial_cal
            else:
                spatial_scale = 1

            ij_meta = tif.imagej_metadata
            if ij_meta is not None:
                time_units = ij_meta.get("unit")
                spatial_units = ij_meta.get("yunit")
                if spatial_units == "\\u00B5m":
                    spatial_units = "μm"

    return (spatial_scale, spatial_units, time_scale, time_units)


def read_track_data(
    filepath: str,
    extra_peak_columns: dict[str | Enum, int] | None = None,
    extra_track_columns: dict[str | Enum, int] | None = None,
) -> Track | None:
    if not os.path.exists(filepath):
        return None

    with open(filepath) as file:
        id_pattern = re.compile(r".+_ID([0-9]+)")
        id_match = id_pattern.search(filepath)
        ID: int = -1 if id_match is None else int(id_match[1])

        track = Track(ID)
        for line in csv.reader(file):
            # Skipping header
            try:
                int(line[0])
            except (IndexError, TypeError, ValueError):
                continue

            if len(line) == 0:
                continue

            peak = Peak(
                int(line[0]),
                int(line[1]),
                float(line[2]),
                float(line[3]),
                float(line[4]),
            )

            if extra_peak_columns is not None:
                for meas, idx in extra_peak_columns.items():
                    peak.measures[meas] = float(line[idx])

            if extra_track_columns is not None:
                for meas, idx in extra_track_columns.items():
                    track.measures[meas] = float(line[idx])

            track.add_peak(peak)

        return track


def write_peak_data(
    peaks: dict[int, Peak], filepath: str, extra_columns: list[str | Enum] | None = None
) -> None:
    with open(filepath, "w", newline="") as file:
        writer = csv.writer(file)

        # Adding header row
        row = ["PeakID", "Timepoint", "Amplitude", "Position (px)", "Sigma (px)"]
        if extra_columns is not None:
            for column in extra_columns:
                if isinstance(column, Enum):
                    row.append(column.value)
                else:
                    row.append(column)
        writer.writerow(row)

        for peak in peaks.values():
            row: list[str] = []
            row.append(str(peak.ID))
            row.append(str(peak.t))
            row.append(str(peak.a))
            row.append(str(peak.b))
            row.append(str(peak.c))

            if extra_columns is not None:
                for column in extra_columns:
                    row.append(str(peak.measures[column]))

            writer.writerow(row)

        writer.writerow("")


def write_track_data(
    tracks: dict[int, Track],
    root_filepath: str,
    extra_columns: list[str | Enum] | None = None,
) -> None:
    for track in tracks.values():
        write_peak_data(
            track.peaks, root_filepath + "_ID" + str(track.ID) + ".csv", extra_columns
        )


def write_intensity_traces(tracks: dict[int, Track], filepath: str) -> None:
    for track in tracks.values():
        with open(filepath + "_ID" + str(track.ID) + ".csv", "w", newline="") as file:
            writer = csv.writer(file)

            # Adding header row
            writer.writerow(["Timepoint", "Intensity", "Step"])

            for timepoint in track.intensity:
                row: list[str] = []
                row.append(str(timepoint))
                row.append(str(track.intensity.get(timepoint)))
                writer.writerow(row)


def create_track_overlay(
    tracks: dict[int, Track], image: np.ndarray, show_labels: bool = True
) -> Image.Image:
    # Making 3 channels
    image = np.copy(image)
    image *= 255.0 / image.max()
    image = np.expand_dims(image, axis=2)
    image_in = image
    image = np.append(image, image_in, axis=2)
    image = np.append(image, image_in, axis=2)

    for track in tracks.values():
        # Setting colour to this track with some transparency
        random.seed(track.ID)
        colour = hsv_to_rgb([random.random(), 1, 1])

        # Drawing detected line
        for peak in track.peaks.values():
            image[math.floor(peak.b), math.floor(peak.t), 0] = colour[0] * 255
            image[math.floor(peak.b), math.floor(peak.t), 1] = colour[1] * 255
            image[math.floor(peak.b), math.floor(peak.t), 2] = colour[2] * 255

    img = Image.fromarray(image.astype(np.uint8))

    if show_labels:
        I1 = ImageDraw.Draw(img)
        font_resource = files("kymotools").joinpath(
            "resources/fonts/Roboto-Regular.ttf"
        )
        myFont = ImageFont.truetype(str(font_resource), 16)

        for track in tracks.values():
            random.seed(track.ID)
            colour = hsv_to_rgb([random.random(), 1, 1])

            # Adding a label to the centre of each line
            cent = list(track.peaks.values())[math.floor(len(track.peaks) / 2)]
            I1.text(
                (cent.t, cent.b - 8),
                str(track.ID),
                font=myFont,
                fill=(
                    (colour[0] * 255).astype(np.uint8),
                    (colour[1] * 255).astype(np.uint8),
                    (colour[2] * 255).astype(np.uint8),
                ),
            )

    return img


def save_overlay(
    tracks: dict[int, Track], image: np.ndarray, filepath: str, show_labels: bool = True
) -> None:
    img = create_track_overlay(tracks, image, show_labels=show_labels)

    img.save(filepath + "_IDs.png")


def save_plots(tracks: dict[int, Track], filepath: str) -> None:
    for track in tracks.values():
        plt.figure(figsize=(8, 6))  # pyright: ignore[reportUnknownMemberType]
        plt.plot(list(track.intensity), list(track.intensity.values()))  # pyright: ignore[reportUnknownMemberType]
        plt.xlabel("Timepoint")  # pyright: ignore[reportUnknownMemberType]
        plt.ylabel("Intensity")  # pyright: ignore[reportUnknownMemberType]

        plt.savefig(filepath + "_ID" + str(track.ID) + ".png")  # pyright: ignore[reportUnknownMemberType]


def plot_gauss_for_frame(
    peaks: dict[int, Peak],
    frame: int,
    image: np.ndarray | None = None,
    half_t_w: int = 3,
    vals: np.ndarray | None = None,
    xg: np.ndarray | None = None,
    raw_style: str | None = None,
) -> Figure | None:
    fig = plt.figure(figsize=(14, 8))  # pyright: ignore[reportUnknownMemberType]

    # If image was specified, overwrite vals
    if image is not None:
        vals = get_raw_profile(image, frame, half_t_w)

    if vals is None:
        print("Please provide either an image or vals for plotting Gaussians")
        return None

    x = np.arange(len(vals))

    match raw_style:
        case None | "line":
            plt.plot(x, vals, color="black", linewidth=4)  # pyright: ignore[reportUnknownMemberType]
        case "bar":
            plt.bar(x, vals, color="grey")  # pyright: ignore[reportUnknownMemberType]
        case _:
            plt.plot(x, vals, color="black", linewidth=4)  # pyright: ignore[reportUnknownMemberType]

    for peak in peaks.values():
        if peak.t == frame:
            if xg is None:
                g0 = gauss_1D(x, peak.a, peak.b, peak.c)
                plt.plot(x, g0)  # pyright: ignore[reportUnknownMemberType]
            else:
                g0 = gauss_1D(xg, peak.a, peak.b, peak.c)
                plt.plot(xg, g0)  # pyright: ignore[reportUnknownMemberType]

    plt.xlabel("Position (px)")  # pyright: ignore[reportUnknownMemberType]
    plt.ylabel("Intensity")  # pyright: ignore[reportUnknownMemberType]
    plt.show()  # pyright: ignore[reportUnknownMemberType]

    return fig
