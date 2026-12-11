from __future__ import annotations

import math
from enum import Enum

import numpy as np


class PeakMeasures(Enum):
    ERROR_A = "Error on a (amplitude)"
    ERROR_B = "Error on b (position)"
    ERROR_C = "Error on c (sigma)"
    NN_DIST = "Nearest neighbour distance"
    NN_ID = "Nearest neighbour ID"


class Peak:
    def __init__(self, ID: int, t: int, a: float, b: float, c: float):
        self.ID: int = ID  # ID number
        self.t: int = t  # Timepoint
        self.a: float = a  # Amplitude
        self.b: float = b  # X-position
        self.c: float = c  # Sigma
        self.track: Track | None = None  # Assigned track
        self.measures: dict[str | Enum, object | None] = {}

    def add_fit_errors(self, perr: np.ndarray) -> None:
        self.measures[PeakMeasures.ERROR_A] = perr[0]
        self.measures[PeakMeasures.ERROR_B] = perr[1]
        self.measures[PeakMeasures.ERROR_C] = perr[2]

    def calculate_nearest_neighbour(
        self, peaks: dict[int, Peak], exclude_natching_ID: bool = False
    ) -> tuple[float, int]:
        x_1 = self.b

        nn_dist = np.inf
        nn_id = 0

        for peak in peaks.values():
            # If comparing to same set of peaks from which this peak came, ignore if ID matches
            if exclude_natching_ID and peak.ID == self.ID:
                continue

            x_2 = peak.b

            dist = math.sqrt((x_2 - x_1) * (x_2 - x_1))

            if dist < nn_dist:
                nn_dist = dist
                nn_id = peak.ID

        self.measures[PeakMeasures.NN_DIST] = nn_dist
        self.measures[PeakMeasures.NN_ID] = nn_id

        return (nn_dist, nn_id)


class Track:
    def __init__(self, ID: int):
        self.ID: int = ID
        self.peaks: dict[int, Peak] = {}
        self.intensity: dict[int, float] = {}
        self.filtered: dict[int, float] = {}
        self.measures: dict[str | Enum, object | None] = {}

    def add_peak(self, peak: Peak) -> None:
        self.peaks[peak.t] = peak
        peak.track = self

    def measure_intensity(
        self, image: np.ndarray, half_x_w: int = 0, end_pad: int = 100
    ) -> None:
        x: int | None = None

        for t in self.peaks:
            peak = self.peaks.get(t)
            if peak is None:
                continue

            x = round(peak.b)
            self.intensity[t] = peak.a

        if x is None:
            return

        # Adding measurement points to the end
        t_start = max(max(self.peaks) + 1, 0)
        t_end = min(max(self.peaks) + end_pad, image.shape[1])
        for t in range(t_start, t_end):
            self.intensity[t] = image[x - half_x_w : x + half_x_w, t].mean()

    def apply_temporal_filter(self, half_t_w: int = 1) -> None:
        filtered = {}
        for t in self.intensity:
            diff = abs(np.array(list(self.intensity)) - t)
            filtered[t] = np.median(
                np.array(list(self.intensity.values()))[np.where(diff <= half_t_w)]
            )

        self.intensity = filtered

    def get_timepoints(self) -> list[int]:
        return [peak.t for peak in self.peaks.values()]

    def get_amplitudes(self) -> list[float]:
        return [peak.a for peak in self.peaks.values()]

    def get_positions(self) -> list[float]:
        return [peak.b for peak in self.peaks.values()]

    def get_sigmas(self) -> list[float]:
        return [peak.c for peak in self.peaks.values()]

    def get_instantaneous_measure(self, measure: str | Enum) -> list[object]:
        return [peak.measures[measure] for peak in self.peaks.values()]

    def calculate_stationary_probability(
        self, kymo_size: list[int], link_dist: float = 3
    ) -> np.ndarray:
        counts = np.zeros(kymo_size)

        for curr_timepoint, curr_peak in sorted(self.peaks.items(), reverse=True):
            curr_position = curr_peak.b

            # Comparing to all other peaks in this track
            for prev_timepoint, prev_peak in sorted(self.peaks.items(), reverse=True):
                prev_position = prev_peak.b

                # Only process peaks from earlir timepoints
                if prev_timepoint >= curr_timepoint:
                    continue

                timepoint_separation = curr_timepoint - prev_timepoint
                position_separation = abs(curr_position - prev_position)

                if position_separation < link_dist:
                    pos_to_use = min(kymo_size[0] - 1, max(0, round(curr_position)))
                    counts[pos_to_use, timepoint_separation] = (
                        counts[pos_to_use, timepoint_separation] + 1
                    )
                else:
                    # Once the peak has moved out of the linking range, stop recording history
                    break

        for f in range(kymo_size[1]):
            for x in range(kymo_size[0]):
                if counts[x, f] > 0:
                    counts[x, f] = counts[x, f] / (
                        max(self.peaks) - min(self.peaks) - f - 1
                    )
                    # counts[x,f] = counts[x,f] / (image.shape[1]-f-1)

        return counts

    def extract_subtrack(self, start_t: int, end_t: int) -> Track:
        subtrack: Track = Track(self.ID)

        for peak in self.peaks.values():
            if peak.t >= start_t and peak.t <= end_t:
                subtrack.add_peak(peak)

        return subtrack

    def get_peak_before_timepoint(self, t: int) -> Peak | None:
        prev_peak = None
        prev_peak_t = -1
        for peak in self.peaks.values():
            if peak.t < t and peak.t > prev_peak_t:
                prev_peak = peak
                prev_peak_t = peak.t

        return prev_peak

    def get_peak_at_timepoint(self, t: int) -> Peak | None:
        for peak in self.peaks.values():
            if peak.t == t:
                return peak
