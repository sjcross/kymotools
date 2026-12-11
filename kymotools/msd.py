import csv
from collections import OrderedDict
from enum import Enum

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from scipy.optimize import curve_fit

from kymotools.kymo import Track


class MSDPeakMeasures(Enum):
    INST_D_COEFF = "Instantaneous diffusion coefficient"
    INST_MSD = "Instantaneous MSD"


class MSDTrackMeasures(Enum):
    MSD = "MSD"


class MSD:
    def __init__(
        self,
        track: Track,
        spatial_scale: float = 1,
        spatial_units: str = "pixels",
        time_scale: float = 1,
        time_units: str = "frames",
    ):
        # Track for which this is to be calculated
        self.track = track

        # Calibration
        self.spatial_scale = spatial_scale
        self.spatial_units = spatial_units
        self.time_scale = time_scale
        self.time_units = time_units

        # Measurements
        self.msd: dict[int, list[float]] | None = None
        self.d_coeff: float | None = None
        self.d_coeff_intercept: float | None = None
        self.d_coeff_range = None
        self.perr = None

        # Calcualte MSD
        self.measure_msd()

    def measure_msd(self) -> dict[int, list[float]]:
        # Each peak represents a timepoint, so iterating over each peak pair,
        # adding their value to the time difference.  For this, storing a count
        # per time difference is necessary.
        msd: dict[int, list[float]] = {}

        for peak_1 in self.track.peaks.values():
            for peak_2 in self.track.peaks.values():
                dt_f: int = peak_2.t - peak_1.t
                t_1 = peak_1.t * self.time_scale
                t_2 = peak_2.t * self.time_scale
                x_1 = peak_1.b * self.spatial_scale
                x_2 = peak_2.b * self.spatial_scale

                dt = t_2 - t_1

                if dt_f <= 0:
                    continue

                if dt_f not in msd:
                    msd[dt_f] = [dt, 0, 0]

                msd[dt_f][1] = msd[dt_f][1] + (x_2 - x_1) * (x_2 - x_1)
                msd[dt_f][2] = msd[dt_f][2] + 1

        # Calculating the average
        for dt_f, value in msd.items():
            msd[dt_f][1] = value[1] / value[2]

        self.msd = OrderedDict(
            sorted(msd.items())
        )  # MSD stored as a dict with frame intervals as keys

        return self.msd

    def measure_diffusion_coefficient(
        self, max_dt: float = 50, nonzero_intercept: bool = True
    ) -> tuple[float | None, float | None, np.ndarray] | None:
        if self.msd is None:
            return

        # Fitting straight line to first n points of MSD curve
        x: list[float] = []
        y: list[float] = []

        for [dt, val, _] in self.msd.values():
            if dt > max_dt:
                break

            x.append(dt)
            y.append(val)

        if len(y) <= 2:
            return None

        def f(x: np.ndarray, A: float, B: float):
            if nonzero_intercept:
                return A * x + B
            else:
                return A * x

        (popt, pcov) = curve_fit(f, x, y)
        perr = np.sqrt(np.diag(pcov))

        self.d_coeff = popt[0] / 2
        if nonzero_intercept:
            self.d_coeff_intercept = popt[1]
        else:
            self.d_coeff_intercept = 0
        self.d_coeff_range = max_dt
        self.perr = perr

        return (self.d_coeff, self.d_coeff_intercept, self.perr)

    def plot(
        self, show: bool = True, show_fit_if_available: bool = True
    ) -> Figure | None:
        if (
            self.msd is None
            or self.d_coeff_range is None
            or self.d_coeff_intercept is None
        ):
            return None

        fig = plt.figure()  # pyright: ignore[reportUnknownMemberType]

        x: list[float] = []  # Main x values
        y: list[float] = []  # Main y values
        xx: list[float] = []  # Diffusion coefficient fit x values
        yy: list[float] = []  # Diffusion coefficient fit y values

        for [dt, val, _] in self.msd.values():
            x.append(dt)
            y.append(val)

            if (
                show_fit_if_available
                and self.d_coeff is not None
                and dt <= self.d_coeff_range
            ):
                xx.append(dt)
                yy.append(dt * self.d_coeff * 2 + self.d_coeff_intercept)

        plt.plot(x, y)  # pyright: ignore[reportUnknownMemberType]

        if show_fit_if_available and self.d_coeff is not None:
            plt.plot(xx, yy)  # pyright: ignore[reportUnknownMemberType]

        ax = plt.gca()
        ax.set_xlabel("Time interval (" + self.time_units + ")")  # pyright: ignore[reportUnknownMemberType]
        ax.set_ylabel("MSD (" + self.spatial_units + "²)")  # pyright: ignore[reportUnknownMemberType]

        if show:
            plt.show()  # pyright: ignore[reportUnknownMemberType]

        return fig

    def write_to_csv(self, filepath: str) -> None:
        if (
            self.msd is None
            or self.d_coeff_range is None
            or self.d_coeff_intercept is None
        ):
            return

        with open(filepath + ".csv", "w", newline="") as file:
            writer = csv.writer(file)

            # Adding header row
            row = [
                "dt (frames)",
                "dt (" + self.time_units + ")",
                "MSD (" + self.spatial_units + "²)",
                "Count",
            ]

            if self.d_coeff is not None:
                row.append("Fit (" + self.spatial_units + "²)")

            writer.writerow(row)

            i = 0
            for dt_f, msd in self.msd.items():
                row: list[str] = []
                row.append(str(dt_f))
                row.append(str(msd[0]))
                row.append(str(msd[1]))
                row.append(str(msd[2]))

                if self.d_coeff is not None and msd[0] <= self.d_coeff_range:
                    row.append(str(msd[0] * self.d_coeff + self.d_coeff_intercept))

                writer.writerow(row)
                i = i + 1


def calculate_msd(
    track: Track,
    spatial_scale: float = 1,
    spatial_units: str = "pixels",
    time_scale: float = 1,
    time_units: str = "frames",
    calculate_D: bool = True,
    max_dt: int = 50,
    nonzero_intercept: bool = True,
) -> MSD:
    curr_msd = MSD(
        track,
        spatial_scale=spatial_scale,
        spatial_units=spatial_units,
        time_scale=time_scale,
        time_units=time_units,
    )

    if calculate_D:
        curr_msd.measure_diffusion_coefficient(
            max_dt=max_dt, nonzero_intercept=nonzero_intercept
        )

    track.measures[MSDTrackMeasures.MSD] = curr_msd

    return curr_msd


def calculate_instantaneous_msd(
    track: Track,
    half_w: int = 5,
    spatial_scale: float = 1,
    spatial_units: str = "pixels",
    time_scale: float = 1,
    time_units: str = "frames",
    calculate_D: bool = True,
    max_dt: float = 50,
    nonzero_intercept: bool = True,
) -> None:
    for peak in track.peaks.values():
        # Get subtrack
        subtrack = track.extract_subtrack(peak.t - half_w, peak.t + half_w)

        # Measure MSD
        curr_msd = MSD(
            subtrack,
            spatial_scale=spatial_scale,
            spatial_units=spatial_units,
            time_scale=time_scale,
            time_units=time_units,
        )

        if calculate_D:
            inst_D = curr_msd.measure_diffusion_coefficient(
                max_dt=max_dt, nonzero_intercept=nonzero_intercept
            )

            if inst_D is None:
                peak.measures[MSDPeakMeasures.INST_D_COEFF] = None
            else:
                peak.measures[MSDPeakMeasures.INST_D_COEFF] = inst_D[0]

        peak.measures[MSDPeakMeasures.INST_MSD] = curr_msd
