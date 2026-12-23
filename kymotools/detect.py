import math
import sys
from typing import cast

import numpy as np
from scipy.optimize import curve_fit, linear_sum_assignment
from tqdm import tqdm

from kymotools.kymo import Peak, PeakMeasures, Track

NO_LINK = 100000000


class Detector:
    def __init__(
        self,
        half_t_w: int = 2,
        peak_det_thresh: float = 3.5,
        max_dist: float = 6,
        max_frame_gap: int = 10,
        frame_gap_weight: float = 1,
        min_track_length: int = 50,
        min_track_density: float = 0,
        track_heritage_weight: float = 100,
        n_max: int = 8,
        a_lb: float = 0,
        a_ub: float = 10000,
        c_lb: float = 1.2,
        c_ub: float = 3,
        c_def: float = 2,
        max_c_error: float | None = None,
        starting_window: int | None = None,
    ):
        self._half_t_w: int = half_t_w
        self._peak_det_thresh: float = peak_det_thresh
        self._max_dist: float = max_dist
        self._max_frame_gap: int = max_frame_gap
        self._frame_gap_weight: float = frame_gap_weight
        self._min_track_length: int = min_track_length
        self._min_track_density: float = min_track_density
        self._track_heritage_weight: float = track_heritage_weight
        self._n_max: int = n_max
        self._a_lb: float = a_lb
        self._a_ub: float = a_ub
        self._c_lb: float = c_lb
        self._c_ub: float = c_ub
        self._c_def: float = c_def
        self._max_c_error: float | None = max_c_error
        self._starting_window: int | None = starting_window

    def detect(self, image: np.ndarray) -> dict[int, Track]:
        peaks: dict[int, Peak] = {}
        tracks: dict[int, Track] = {}

        frame: int
        for frame in tqdm(range(image.shape[1]), file=sys.stdout):
            vals: np.ndarray = get_raw_profile(image, frame, self._half_t_w)
            frame_peaks, _ = self.fit_peaks(vals, frame)

            # Determining the maximum peak ID and adding 1
            max_peak_id: int = 0
            if len(peaks) != 0:
                max_peak_id = max(peaks)
            peak_id: int = max_peak_id + 1

            # Adding new peaks into main collection of peaks
            for frame_peak in frame_peaks.values():
                frame_peak.ID = peak_id
                peaks[peak_id] = frame_peak
                peak_id = peak_id + 1

            # Filtering peaks by c
            if self._max_c_error is not None:
                ids_to_remove: list[int] = []

                for peak in peaks.values():
                    if (
                        float(cast(float, peak.measures[PeakMeasures.ERROR_C]))
                        > self._max_c_error
                    ):
                        ids_to_remove.append(peak.ID)

                for id_to_remove in ids_to_remove:
                    peaks.pop(id_to_remove)

            # Tracking
            (costs, peak_ids, track_ids) = _calculate_cost_matrix(
                peaks,
                tracks,
                frame,
                self._max_dist,
                self._max_frame_gap,
                self._frame_gap_weight,
                self._track_heritage_weight,
            )

            peak_idx: np.ndarray
            track_idx: np.ndarray
            peak_idx, track_idx = linear_sum_assignment(costs)
            _apply_tracks(
                peaks, tracks, costs, peak_ids, track_ids, peak_idx, track_idx
            )
            _assign_unlinked_tracks(peaks, tracks)

        _track_length_filter(tracks, peaks, self._min_track_length)
        _track_density_filter(tracks, peaks, self._min_track_density)

        if self._starting_window is not None:
            _ignore_missing_at_start(tracks, peaks, self._starting_window)

        return tracks

    def fit_peaks(
        self, vals: np.ndarray, frame: int = 0
    ) -> tuple[dict[int, Peak], float]:
        frame_peaks: dict[int, Peak] = {}

        x: np.ndarray = np.arange(len(vals))

        popts: list[np.ndarray] = []
        scores: list[float] = []
        pcovs: list[np.ndarray] = []
        for n_peaks in range(self._n_max):
            # Creating initial parameters for fitting
            fits = self._initialise_guesses(x, vals, n_peaks)

            if fits is None:
                break

            (p0, p_lb, p_ub) = fits

            # Ensuring initial guesses are within bounds
            p0 = np.maximum(p0, p_lb)
            p0 = np.minimum(p0, p_ub)

            try:
                popt, pcov = curve_fit(multi_gauss_1D, x, vals, p0, bounds=(p_lb, p_ub))
                g = multi_gauss_1D(x, *popt)
                popts.append(popt)
                scores.append(sum(abs(vals - g)))
                pcovs.append(pcov)

            except:
                continue

        if len(scores) == 0:
            return frame_peaks, -1

        idx = scores.index(min(scores))
        popt = popts[idx]
        pcov = pcovs[idx]

        for i in range(0, len(popt), 3):
            max_peak_id = 0
            if len(frame_peaks) != 0:
                max_peak_id = max(frame_peaks)
            peak_id = max_peak_id + 1

            peak = Peak(peak_id, frame, popt[i], popt[i + 1], popt[i + 2])
            perr = np.sqrt(np.diag(pcov))
            peak.add_fit_errors(perr[i : i + 3])
            frame_peaks[peak_id] = peak

        fit_vals = multi_gauss_1D(x, *popt)
        rmse = np.sqrt(np.mean((vals - fit_vals) ** 2))

        return frame_peaks, rmse

    def get_parameters(self) -> dict[str, object]:
        params: dict[str, object] = {}
        params["half_t_w"] = self._half_t_w
        params["peak_det_thresh"] = self._peak_det_thresh
        params["max_dist"] = self._max_dist
        params["max_frame_gap"] = self._max_frame_gap
        params["min_track_length"] = self._min_track_length
        params["min_track_density"] = self._min_track_density
        params["track_heritage_weight"] = self._track_heritage_weight
        params["n_max"] = self._n_max
        params["a_lb"] = self._a_lb
        params["a_ub"] = self._a_ub
        params["c_lb"] = self._c_lb
        params["c_ub"] = self._c_ub
        params["c_def"] = self._c_def
        params["starting_window"] = self._starting_window

        return params

    def _initialise_guesses(
        self, x: np.ndarray, vals: np.ndarray, n_peaks: int
    ) -> tuple[list[float], list[float], list[float]] | None:
        p0: list[float] = []
        p_lb: list[float] = []
        p_ub: list[float] = []
        vals_temp: np.ndarray = vals

        for _ in range(n_peaks + 1):
            if np.max(vals_temp) < self._peak_det_thresh:
                return None

            b: np.intp = vals_temp.argmax()
            b_est: float
            try:
                b_est = (
                    (b - 1) * vals_temp[b - 1]
                    + b * vals_temp[b]
                    + (b + 1) * vals_temp[b + 1]
                ) / (vals_temp[b - 1] + vals_temp[b] + vals_temp[b + 1])
            except:
                b_est = float(b)

            max_val = np.max(vals_temp)
            g = gauss_1D(x, np.max(vals_temp), b_est, self._c_def)
            vals_temp = vals_temp - g

            p0.append(max_val)
            p0.append(b_est)
            p0.append(self._c_def)

            p_lb.append(self._a_lb)
            p_lb.append(0)
            p_lb.append(self._c_lb)

            p_ub.append(self._a_ub)
            p_ub.append(len(x))
            p_ub.append(self._c_ub)

        return (p0, p_lb, p_ub)


def get_raw_profile(image: np.ndarray, frame: int, half_t_w: int) -> np.ndarray:
    if half_t_w < 1:
        vals: np.ndarray = image[:, frame]
    else:
        widevals: np.ndarray = image[
            :, max(0, frame - half_t_w) : min(frame + half_t_w, image.shape[1] - 1)
        ]
        vals = np.median(widevals, 1)

    return vals


# Gaussian functions
def gauss_1D(x: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    return a * np.exp(-((x - b) * (x - b)) / (2 * c * c))


def multi_gauss_1D(x: np.ndarray, *p: float) -> np.ndarray:
    g = np.zeros(len(x))
    for i in range(0, len(p), 3):
        g = g + gauss_1D(x, p[i], p[i + 1], p[i + 2])

    # Checking the peaks aren't too close together
    for i in range(0, len(p), 3):
        for j in range(0, len(p), 3):
            if i == j:
                continue

            if abs(p[i + 1] - p[j + 1]) < 2:
                g = g + np.inf

    return g


def _assign_unlinked_tracks(peaks: dict[int, Peak], tracks: dict[int, Track]) -> None:
    for peak in peaks.values():
        if peak.track is None:
            max_track_id = 0
            if len(tracks) != 0:
                max_track_id = max(tracks)

            track = Track(max_track_id + 1)
            track.add_peak(peak)
            tracks[max_track_id + 1] = track


def _calculate_cost_matrix(
    peaks: dict[int, Peak],
    tracks: dict[int, Track],
    frame: int,
    max_dist: float,
    max_frame_gap: int,
    frame_gap_weight: float,
    track_heritage_weight: float,
) -> tuple[np.ndarray, list[int], list[int]]:
    peak_ids: list[int] = []
    track_ids: list[int] = []

    # Counting the number of unassigned peaks and tracks within the linking window
    n_peaks: int = 0
    peak_id: int
    peak: Peak
    for peak_id, peak in peaks.items():
        if peak.track is None:
            peak_ids.append(peak_id)
            n_peaks = n_peaks + 1

    n_tracks = 0
    track_id: int
    track: Track
    for track_id, track in tracks.items():
        if max(track.peaks) >= frame - max_frame_gap:
            track_ids.append(track_id)
            n_tracks = n_tracks + 1

    # Initialising cost matrix with same size as n_peaks and n_tracks
    costs: np.ndarray = np.zeros((n_peaks, n_tracks))

    # Iterating back over peaks and tracks, calculating costs
    n_peaks = 0
    for peak in peaks.values():
        n_tracks = 0

        if peak.track is not None:
            continue

        for track in tracks.values():
            if max(track.peaks) < frame - max_frame_gap:
                continue

            # Getting most recent peak in track and calculating cost
            prev_peak = track.peaks[max(track.peaks)]

            dist = abs(prev_peak.b - peak.b)

            heritage = track_heritage_weight * (
                math.exp((frame - len(track.peaks)) / frame) - 1
            )

            frame_gap = (frame - prev_peak.t) * frame_gap_weight

            # heritage = 100*max(0,max_frame_gap-len(track.peaks))/min(frame,max_frame_gap)
            height_diff = abs(prev_peak.a - peak.a)
            height_diff = 0
            if dist <= max_dist:
                costs[n_peaks, n_tracks] = (
                    dist * dist + heritage + frame_gap + height_diff
                )
            else:
                costs[n_peaks, n_tracks] = (
                    NO_LINK  # Bug in linear_sum_assignment means np.inf doesn't work
                )

            n_tracks = n_tracks + 1

        n_peaks = n_peaks + 1

    return (costs, peak_ids, track_ids)


def _apply_tracks(
    peaks: dict[int, Peak],
    tracks: dict[int, Track],
    costs: np.ndarray,
    peak_ids: list[int],
    track_ids: list[int],
    peak_idx: np.ndarray,
    track_idx: np.ndarray,
) -> None:

    for i in range(len(peak_idx)):
        peak_id: int = peak_ids[int(peak_idx[i])]
        peak = peaks[peak_id]

        track_id = track_ids[int(track_idx[i])]
        track = tracks[track_id]

        if costs[peak_idx[i], track_idx[i]] != NO_LINK:
            track.add_peak(peak)


def _track_length_filter(
    tracks: dict[int, Track], peaks: dict[int, Peak], min_length: int
) -> None:
    to_remove_ids = [
        id for id, track in tracks.items() if len(track.peaks) < min_length
    ]
    for to_remove_id in to_remove_ids:
        track = tracks[to_remove_id]
        # Removing peaks assigned to this track
        for peak in track.peaks.values():
            del peaks[peak.ID]

        # Removing this track
        del tracks[to_remove_id]


def _track_density_filter(
    tracks: dict[int, Track], peaks: dict[int, Peak], min_density: float
) -> None:
    to_remove_ids = [
        id
        for id, track in tracks.items()
        if (len(track.peaks) / (max(track.peaks) - min(track.peaks) + 1)) < min_density
    ]
    for to_remove_id in to_remove_ids:
        track = tracks[to_remove_id]
        # Removing peaks assigned to this track
        for peak in track.peaks.values():
            del peaks[peak.ID]

        # Removing this track
        del tracks[to_remove_id]


def _ignore_missing_at_start(
    tracks: dict[int, Track], peaks: dict[int, Peak], starting_window: int
) -> None:
    to_remove_ids: list[int] = []
    for track in tracks.values():
        min_t = 100000000

        for peak in track.peaks.values():
            min_t = min(peak.t, min_t)

        if min_t > starting_window:
            to_remove_ids.append(track.ID)

    for to_remove_id in to_remove_ids:
        track = tracks[to_remove_id]
        # Removing peaks assigned to this track
        for peak in track.peaks.values():
            del peaks[peak.ID]

        # Removing this track
        del tracks[to_remove_id]
