"""Pick P/S arrivals at every downloaded station and write three NLLOC_OBS events.

The automatic pickers are constrained only by origin time, station geometry, and
a deliberately simple local velocity gate.  Catalog picks are read separately
and are never used to select STA/LTA or kurtosis candidates.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from obspy import Stream, Trace, UTCDateTime, read, read_events, read_inventory
from obspy.geodetics import gps2dist_azimuth
from obspy.signal.trigger import classic_sta_lta, trigger_onset
from scipy.signal import find_peaks


PROJECT_ROOT = Path(__file__).resolve().parents[1]
WAVEFORM_PATH = PROJECT_ROOT / "data/raw/ridgecrest_primary_event_raw.mseed"
EVENT_PATH = PROJECT_ROOT / "data/raw/ridgecrest_primary_event.xml"
INVENTORY_PATH = PROJECT_ROOT / "data/raw/ridgecrest_station_inventory.xml"
OUTPUT_PATH = PROJECT_ROOT / "results/day2/nonlinloc/obs/ridgecrest_all_station_picker_comparison.obs"

# These broad, geometry-derived gates make the automatic selection reproducible
# without looking up catalog arrivals.  They are teaching parameters, not a
# replacement for station-specific travel-time predictions or manual review.
P_VELOCITY_KM_S = 6.0
S_VELOCITY_KM_S = 3.5
P_GATE_BEFORE_S = 3.0
P_GATE_AFTER_S = 4.0
S_GATE_BEFORE_S = 4.0
S_GATE_AFTER_S = 5.0
AUTOMATIC_UNCERTAINTY_S = 0.75


def prepare(trace: Trace) -> Trace:
    """Return a consistently filtered copy of a downloaded waveform trace."""
    prepared = trace.copy()
    prepared.detrend("linear")
    prepared.taper(max_percentage=0.05, type="hann")
    prepared.filter("bandpass", freqmin=1.0, freqmax=20.0, corners=4, zerophase=True)
    return prepared


def horizontal_resultant(north: Trace, east: Trace) -> Trace:
    """Combine aligned N/E traces without selecting a preferred orientation."""
    if north.stats.sampling_rate != east.stats.sampling_rate or north.stats.starttime != east.stats.starttime:
        raise ValueError(f"Horizontal traces are not aligned at {north.id} / {east.id}.")
    result = north.copy()
    result.data = np.hypot(north.data.astype(float), east.data.astype(float))
    result.stats.channel = f"{north.stats.channel[:-1]}H"
    return result


def rolling_excess_kurtosis(data: np.ndarray, window_samples: int) -> np.ndarray:
    """Calculate centred rolling excess kurtosis without a pandas dependency."""
    values = np.asarray(data, dtype=float)
    kernel = np.ones(window_samples) / window_samples
    mean = np.convolve(values, kernel, mode="same")
    second_moment = np.convolve(values**2, kernel, mode="same")
    fourth_moment = np.convolve(values**4, kernel, mode="same")
    variance = np.maximum(second_moment - mean**2, np.finfo(float).eps)
    return fourth_moment / variance**2 - 3.0


def phase_window(origin_time: UTCDateTime, predicted_seconds: float, phase: str) -> tuple[UTCDateTime, UTCDateTime]:
    """Construct broad P/S gates from a simple hypocentral-distance estimate."""
    if phase == "P":
        return origin_time + max(1.0, predicted_seconds - P_GATE_BEFORE_S), origin_time + predicted_seconds + P_GATE_AFTER_S
    if phase == "S":
        return origin_time + max(2.0, predicted_seconds - S_GATE_BEFORE_S), origin_time + predicted_seconds + S_GATE_AFTER_S
    raise ValueError(f"Unsupported phase {phase!r}.")


def stalta_pick(trace: Trace, start: UTCDateTime, end: UTCDateTime) -> UTCDateTime:
    """Select the strongest STA/LTA trigger whose onset falls in a phase window."""
    sample_rate = trace.stats.sampling_rate
    characteristic = classic_sta_lta(trace.data.astype(float), int(0.5 * sample_rate), int(5.0 * sample_rate))
    candidates: list[tuple[float, int]] = []
    for onset, offset in trigger_onset(characteristic, 3.0, 1.0):
        onset_time = trace.stats.starttime + onset / sample_rate
        if start <= onset_time <= end:
            candidates.append((float(np.max(characteristic[onset : offset + 1])), onset))
    if candidates:
        _, onset = max(candidates)
        return trace.stats.starttime + onset / sample_rate

    # Weak arrivals sometimes never cross the fixed threshold.  Retain the
    # largest in-window characteristic-function sample as a flagged automatic
    # candidate rather than silently omitting a station from the comparison.
    first = max(0, int(np.ceil((start - trace.stats.starttime) * sample_rate)))
    last = min(len(characteristic), int(np.floor((end - trace.stats.starttime) * sample_rate)) + 1)
    if first >= last:
        raise RuntimeError(f"Phase window lies outside {trace.id}.")
    return trace.stats.starttime + (first + int(np.argmax(characteristic[first:last]))) / sample_rate


def kurtosis_pick(trace: Trace, start: UTCDateTime, end: UTCDateTime) -> UTCDateTime:
    """Select the strongest rolling-kurtosis peak in a model-gated phase window."""
    sample_rate = trace.stats.sampling_rate
    characteristic = rolling_excess_kurtosis(trace.data, int(0.5 * sample_rate))
    peaks, _ = find_peaks(characteristic, distance=max(1, int(0.2 * sample_rate)))
    candidates = [
        index
        for index in peaks
        if start <= trace.stats.starttime + index / sample_rate <= end
    ]
    if candidates:
        index = max(candidates, key=characteristic.__getitem__)
    else:
        first = max(0, int(np.ceil((start - trace.stats.starttime) * sample_rate)))
        last = min(len(characteristic), int(np.floor((end - trace.stats.starttime) * sample_rate)) + 1)
        if first >= last:
            raise RuntimeError(f"Phase window lies outside {trace.id}.")
        index = first + int(np.argmax(characteristic[first:last]))
    return trace.stats.starttime + index / sample_rate


def station_coordinates(inventory) -> dict[tuple[str, str], tuple[float, float, float]]:
    """Return station latitude, longitude, and elevation in metres."""
    return {
        (network.code, station.code): (station.latitude, station.longitude, station.elevation)
        for network in inventory
        for station in network
    }


def predicted_arrivals(origin, latitude: float, longitude: float, elevation_m: float) -> tuple[float, float]:
    """Estimate local P/S travel times from 3-D distance and constant velocities."""
    horizontal_km = gps2dist_azimuth(origin.latitude, origin.longitude, latitude, longitude)[0] / 1_000
    vertical_km = origin.depth / 1_000 + elevation_m / 1_000
    hypocentral_km = float(np.hypot(horizontal_km, vertical_km))
    return hypocentral_km / P_VELOCITY_KM_S, hypocentral_km / S_VELOCITY_KM_S


def catalog_picks(event, station: str) -> list[tuple[str, UTCDateTime, float]]:
    """Return the earliest catalog P/S pick for each phase at a station."""
    earliest: dict[str, tuple[UTCDateTime, float]] = {}
    for pick in event.picks:
        waveform_id = pick.waveform_id
        phase = (pick.phase_hint or "").upper()[:1]
        if not waveform_id or waveform_id.station_code != station or phase not in {"P", "S"}:
            continue
        uncertainty = float(pick.time_errors.uncertainty or 0.15)
        if phase not in earliest or pick.time < earliest[phase][0]:
            earliest[phase] = (pick.time, uncertainty)
    return [(phase, *earliest[phase]) for phase in ("P", "S") if phase in earliest]


def nlloc_arrival_line(station: str, phase: str, time: UTCDateTime, uncertainty_s: float) -> str:
    """Format one valid NLLOC_OBS arrival using the Day 2 station aliases."""
    alias = f"CI{station}"
    seconds = time.second + time.microsecond / 1_000_000
    return (
        f"{alias:<6} ? ? ? {phase:<6} ? "
        f"{time.strftime('%Y%m%d')} {time.strftime('%H%M')} {seconds:8.4f} "
        f"GAU {uncertainty_s:8.2e} -1.00e+00 -1.00e+00 -1.00e+00"
    )


def nlloc_event_block(label: str, description: str, arrivals: list[tuple[str, str, UTCDateTime, float]]) -> list[str]:
    """Use an NLLOC_OBS comment/header and terminating '#' for one event block."""
    lines = [f"# EQEVENT: Label: {label}  Comment: {description}", f"PUBLIC_ID smi:local/ridgecrest/{label}"]
    lines.extend(nlloc_arrival_line(station, phase, time, uncertainty) for station, phase, time, uncertainty in arrivals)
    lines.append("#")
    return lines


def main() -> None:
    for path in (WAVEFORM_PATH, EVENT_PATH, INVENTORY_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"Missing required downloaded input: {path}")

    stream: Stream = read(WAVEFORM_PATH)
    event = read_events(EVENT_PATH)[0]
    origin = event.preferred_origin() or event.origins[0]
    coordinates = station_coordinates(read_inventory(INVENTORY_PATH))
    stations = sorted({trace.stats.station for trace in stream})

    sta_lta_arrivals: list[tuple[str, str, UTCDateTime, float]] = []
    kurtosis_arrivals: list[tuple[str, str, UTCDateTime, float]] = []
    catalog_arrivals: list[tuple[str, str, UTCDateTime, float]] = []

    for station in stations:
        components = {component: stream.select(station=station, channel=f"HH{component}") for component in "ZNE"}
        if any(len(component_stream) != 1 for component_stream in components.values()):
            raise ValueError(f"{station} does not have exactly one HHZ/HHN/HHE trace.")
        vertical, north, east = (prepare(components[component][0]) for component in "ZNE")
        horizontal = horizontal_resultant(north, east)
        latitude, longitude, elevation_m = coordinates[(vertical.stats.network, station)]
        p_seconds, s_seconds = predicted_arrivals(origin, latitude, longitude, elevation_m)
        p_window = phase_window(origin.time, p_seconds, "P")
        s_window = phase_window(origin.time, s_seconds, "S")

        sta_p = stalta_pick(vertical, *p_window)
        kurtosis_p = kurtosis_pick(vertical, *p_window)
        # A method's own P candidate imposes a second guard against assigning
        # its P coda to S, in addition to the independent geometry gate.
        sta_s_window = (max(s_window[0], sta_p + 1.5), s_window[1])
        kurtosis_s_window = (max(s_window[0], kurtosis_p + 1.5), s_window[1])
        if sta_s_window[0] >= sta_s_window[1] or kurtosis_s_window[0] >= kurtosis_s_window[1]:
            raise RuntimeError(f"Invalid S gate at {station}.")

        sta_lta_arrivals.extend([
            (station, "P", sta_p, AUTOMATIC_UNCERTAINTY_S),
            (station, "S", stalta_pick(horizontal, *sta_s_window), AUTOMATIC_UNCERTAINTY_S),
        ])
        kurtosis_arrivals.extend([
            (station, "P", kurtosis_p, AUTOMATIC_UNCERTAINTY_S),
            (station, "S", kurtosis_pick(horizontal, *kurtosis_s_window), AUTOMATIC_UNCERTAINTY_S),
        ])
        catalog_arrivals.extend((station, phase, time, uncertainty) for phase, time, uncertainty in catalog_picks(event, station))

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    blocks = [
        nlloc_event_block(
            "38469415_sta_lta",
            "automatic STA/LTA; 0.75 s teaching uncertainty; geometry-gated",
            sta_lta_arrivals,
        ),
        nlloc_event_block(
            "38469415_kurtosis",
            "automatic rolling excess kurtosis; 0.75 s teaching uncertainty; geometry-gated",
            kurtosis_arrivals,
        ),
        nlloc_event_block(
            "38469415_catalog",
            "source catalog P/S picks; original per-pick uncertainties retained",
            catalog_arrivals,
        ),
    ]
    OUTPUT_PATH.write_text("\n".join(line for block in blocks for line in block) + "\n", encoding="utf-8")

    print(f"Downloaded MiniSEED already covers {len(stations)} stations: {', '.join(stations)}")
    print(f"Wrote {OUTPUT_PATH.relative_to(PROJECT_ROOT)}")
    print(f"STA/LTA: {len(sta_lta_arrivals)} arrivals; kurtosis: {len(kurtosis_arrivals)}; catalog: {len(catalog_arrivals)}")


if __name__ == "__main__":
    main()
