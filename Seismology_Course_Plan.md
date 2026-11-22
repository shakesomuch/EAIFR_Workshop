# Observational Seismology Workshop — Step-by-Step Implementation Plan

**Revision:** 2026-11-03 (notebook-first external-tools revision)
**Teaching duration:** 3 days × 4 hours (12 hours)  
**Development platform:** macOS (Apple Silicon supported)  
**Student platforms:** Linux and Windows (native where tested; WSL2 fallback)  
**Environment:** Pixi, Python 3.12  
**Primary data candidate:** July 2019 Ridgecrest earthquake sequence, California  
**Course software:** ObsPy; Pyrocko/Snuffler (external tutorial); SeisBench/PhaseNet; PyOcto; NonLinLoc; SKHASH; Grond (demonstration); GrowClust3D.jl (demonstration)

> **Mandatory design rule:** **ObsPy is the single data-acquisition, waveform-preprocessing, waveform-measurement and canonical seismic-data-I/O layer for the entire project.** All earthquake catalogs, station metadata, waveforms and available reference picks are retrieved through ObsPy clients or read from files through ObsPy. Other tools are specialized consumers of already prepared data; they must not independently download station or waveform data or implement competing waveform-preprocessing pipelines. Numerical computations needed by specialist algorithms may use their internal routines, but their input signals and metadata must originate from the ObsPy-managed dataset. Plots can use Matplotlib; tables may use pandas. Notebook cells may write the small, documented tool-specific text inputs required by NonLinLoc, SKHASH, Grond and GrowClust from canonical ObsPy inputs.

## 0. What the agent must deliver

Create a runnable, offline-capable teaching repository, **not just a syllabus**. Implementation must proceed in the order below; do not build later notebooks around assumed events or invented files. Every step specifies an output and a pass/fail gate. If a mandatory gate fails, fix it before continuing.

The end-to-end student workflow is:

1. Learn minimal Python from synthetic signals.
2. Retrieve a real earthquake catalog, waveforms and StationXML **with ObsPy**.
3. Process recordings **with ObsPy** and inspect/pick phases in Snuffler.
4. Compare picks with ObsPy TauP travel times and estimate pick uncertainties.
5. Detect events with ObsPy STA/LTA, then run PhaseNet on ObsPy-prepared traces.
6. Associate picks with PyOcto (its inputs generated from ObsPy data).
7. Locate events with NonLinLoc (OBS input and travel-time model prepared from ObsPy-managed observations/metadata).
8. Quantify location sensitivity to pick errors, geometry and velocity models.
9. Estimate ML using ObsPy waveform preparation, Wood–Anderson simulation and a documented regional formula.
10. Determine a first-motion mechanism with SKHASH (polarity and geometry inputs generated from ObsPy-managed measurements).
11. **Download an existing earthquake catalog using ObsPy FDSN**, examine basic statistics (event rates, magnitude–frequency distribution, depth and spatial patterns), and explain completeness and interpretation caveats. Do not construct the catalog from events located earlier in the course.
12. Compare SKHASH mechanism uncertainty and inspect prepared Grond/GrowClust demonstrations; review how their scientific assumptions affect interpretation.

**Boundary note:** ObsPy cannot replace NonLinLoc's probabilistic locator, SKHASH's focal-mechanism search, Grond's source inversion or GrowClust's relative relocation. These applications remain responsible for their distinct algorithms. The instruction to use ObsPy for *all processing* means all shared waveform handling and seismic-data preparation/measurement, not rewriting those specialist algorithms inside ObsPy.

**Notebook-first external-tool policy:** `src/` contains only small, shared ObsPy utilities. Each specialist-tool tutorial keeps its data hand-off, command invocation and result inspection visible in its own notebook. NonLinLoc and SKHASH are called through explicit notebook `subprocess.run(...)` cells that show the executable, working directory, control file, captured log and return-code check. Pyrocko/Snuffler is not imported, launched or parsed by project code: its tutorial notebook explains how to open the ObsPy-prepared miniSEED externally, make/review picks, and enter the reviewed times into the notebook's simple pick table. The canonical result remains ObsPy/QuakeML. Grond and GrowClust notebooks inspect or call separately prepared external examples without a Python integration layer.

## 1. Repository scaffold (implement first)

Create these directories and placeholder files, then commit the scaffold:

```text
observational-seismology/
├── pixi.toml
├── pixi.lock
├── pyproject.toml
├── README.md
├── IMPLEMENTATION.md
├── .gitignore
├── docs/
│   ├── student_setup.md
│   ├── instructor_guide.md
│   ├── data_provenance.md
│   ├── scientific_assumptions.md
│   ├── external_tool_tutorials.md
│   └── platform_support.md
├── configs/
│   ├── dataset.yaml
│   ├── velocity_models/
│   ├── nonlinloc/
│   ├── skhash/
│   ├── grond/
│   └── growclust/
├── scripts/
│   ├── 01_discover_events.py
│   ├── 02_discover_stations.py
│   ├── 03_download_obspy.py
│   ├── 04_validate_data.py
│   ├── 05_prepare_obspy.py
│   ├── 06_prepare_reference.py
│   ├── 07_verify_workflows.py
│   └── check_install.py
├── src/seismology_course/
│   ├── __init__.py
│   ├── io_obspy.py
│   ├── acquisition.py
│   ├── validation.py
│   ├── processing.py
│   ├── picks.py
│   ├── travel_times.py
│   ├── detection.py
│   ├── location_uncertainty.py
│   ├── magnitude.py
│   ├── catalog.py
│   └── plotting.py
├── course/
│   ├── day1/
│   │   ├── 01_python_basics.ipynb
│   │   ├── 02_obspy_download.ipynb
│   │   ├── 03_processing_snuffler.ipynb
│   │   └── 04_travel_times_pick_errors.ipynb
│   ├── day2/
│   │   ├── 05_stalta_phasenet.ipynb
│   │   ├── 06_association.ipynb
│   │   ├── 07_nonlinloc.ipynb
│   │   └── 08_location_uncertainty.ipynb
│   └── day3/
│       ├── 09_local_magnitude.ipynb
│       ├── 10_skhash.ipynb
│       ├── 11_download_catalog_statistics.ipynb
│       └── 12_advanced_uncertainty.ipynb
├── data/
│   ├── raw/                 # immutable downloaded miniSEED, StationXML, QuakeML
│   ├── processed/           # ObsPy-generated miniSEED and measured observations
│   ├── reference/           # vetted catalog, picks, polarity and reference results
│   ├── prepared/            # per-exercise frozen inputs and offline fallback
│   └── manifests/           # checksums, provenance, QC and inventories
├── results/
│   ├── day1/
│   ├── day2/
│   └── day3/
├── solutions/               # instructor-only
├── tests/
└── reports/
```

Project storage is persistent: students edit scripts and notebooks inside the repository, and output files under `results/`. Do not write exercise outputs inside `.pixi`, temporary directories or container filesystems. Commit source, instructions, small configurations and lockfiles; exclude `.pixi/`, caches, large waveform archives and student outputs unless intentionally distributing a small teaching-data bundle. Include checksummed packaged offline datasets or a documented separate release/download.

**Gate 1:** A clean clone contains all expected directories, writable output paths and a documented place for offline data.

## 2. Environment and platform validation

1. Initialize Pixi on macOS and declare `osx-arm64`, `linux-64`, `win-64` **only for environments that actually resolve and run**. Python 3.12, ObsPy, NumPy, SciPy, pandas, Matplotlib and JupyterLab form the core. Do not make Pyrocko or Snuffler an in-environment dependency. Add SeisBench and PyOcto as optional features/environments to reduce resolver conflicts. Keep external applications' executable paths and configurations explicit.
2. Pin packages using `pixi.lock`; do not assume availability of each Python dependency or native Qt window on Windows because a lock was generated on macOS.
3. Install/verify command-line availability and executable version of Snuffler, NonLinLoc, SKHASH and Grond. Julia/GrowClust may use a separate environment. Never silently download dependencies during a student exercise.
4. Write `scripts/check_install.py`: import ObsPy and key modules; verify `Stream`/`Inventory` read-write; check configured external executable paths and versions without launching a GUI; check output directory permissions. Provide a non-GUI CI subset.
5. Create native Linux and Windows smoke tests. If an externally installed Snuffler or NonLinLoc route fails natively on Windows, document a tested WSL2 route and access to the same repository files. No untested claim of full Windows support.
6. Provide `pixi run` tasks for installation checks, acquisition, preparation, notebook launching and test execution. Students should not manually compile applications in class.

**Gate 2:** Platform matrix records *tested*, *partially tested* or *unsupported* with commands, version numbers and results; at minimum macOS development execution and a clean Linux execution must pass, and the Windows route must be documented and tested before release.

## 3. Select and verify the exact Ridgecrest teaching datasets (blocking milestone)

**Do not equate a publicly documented archive with verified availability of a particular station/time window.** All selected data must be downloaded and validated before the course is written around them. Use ObsPy `obspy.clients.fdsn.Client` and public FDSN services, preferentially SCEDC (`https://service.scedc.caltech.edu`), with a documented ObsPy-compatible fallback provider only if needed. Do not use `curl`, shell `wget`, separate web downloads or Pyrocko's downloader for seismic observations.

### 3.1 Event discovery — `01_discover_events.py`

1. With ObsPy FDSN `Client.get_events()`, search the July 2019 Ridgecrest sequence for candidate M3–4 aftershocks and a multi-event time interval.
2. Retrieve the result as an ObsPy `Catalog`; extract stable event resource IDs, origin time, latitude, longitude, depth and magnitude, with source/agency attribution.
3. Identify **three roles**, which may belong to different events in the same sequence: (a) single clear event for manual picks, location and ML; (b) several events within a continuous window for detection/association; (c) event with a sufficient distribution of reliable P-polarity observations for SKHASH. Prepare additional events for the relocation demonstration.
4. Do not choose the first returned catalog event automatically. Rank candidates by available stations, SNR, gaps, coverage and usable polarities.
5. Save the fetched catalog with ObsPy `Catalog.write(..., format="QUAKEML")` and a candidate report.

**Gate 3a:** Selected event IDs and exact UTC intervals are recorded, along with provider, retrieval date and event metadata. No placeholder is presented as the final teaching event.

### 3.2 Station discovery — `02_discover_stations.py`

1. For each event/time interval, call ObsPy `Client.get_stations(..., level="response")`, using bounded station searches and relevant channels; include station/channel epoch checks.
2. Record full `NET.STA.LOC.CHA`, coordinates, elevation, sensor/channel orientation, sample rate, and channel epochs.
3. Select approximately 8–15 suitable three-component stations for the introductory event, but optimize geographic azimuthal coverage rather than requiring an arbitrary number. Use an appropriately larger polarity set for SKHASH if needed.
4. Confirm channel compatibility and response metadata. Save `Inventory.write(..., format="STATIONXML")`.
5. Produce an ObsPy-derived station inventory table and map; no hard-coded station coordinates.

**Gate 3b:** Every selected channel has a matching inventory response and valid epoch; station geometry is adequate for planned exercises.

### 3.3 Waveform downloads — `03_download_obspy.py`

1. Query waveforms with ObsPy FDSN `get_waveforms()` or bounded `get_waveforms_bulk()` using explicit network/station/location/channel/time tuples. Limit concurrency and request sizes to the service policy.
2. Request raw waveform windows long enough for noise, arrivals and coda, and a short continuous-data segment that truly contains multiple detections. Include provenance of each request.
3. Catch and log service failures; retry conservatively. Never treat missing stations as zero-amplitude observations and never fabricate empty trace replacements.
4. Save exactly the raw returned traces as miniSEED using `Stream.write(..., format="MSEED")`. Keep originals immutable.
5. Save a machine-readable manifest: source endpoint, query parameters, UTC download time, file hashes, ObsPy version, event/station IDs and success/failure status.
6. Write a small *offline* subset (not a fake simulation) that can be used when SCEDC is unavailable during class.

**Gate 3c:** A new machine can retrieve the same frozen selection or use the checksum-verified offline copy. A successful request alone does not pass the gate: check returned traces.

### 3.4 QC validation — `04_validate_data.py`

Use ObsPy to read raw miniSEED and StationXML. Validate:

- Continuous time coverage for each required exercise, traces/gaps/overlaps, non-empty samples and sampling rate.
- Appropriate vertical and horizontal components and valid instrument-response epochs; identify orientation anomalies.
- Saturation/clipping indicators, waveform noise and usable P/S arrivals; visually review ambiguous cases rather than trusting one automatic threshold.
- UTC handling, sample timing, network/station/location/channel identifier consistency.
- Event azimuthal gap, distance range and station distribution.
- Availability of authentic first-motion polarity data or independently reviewed polarities for the selected mechanism event.

Generate an HTML/Markdown QC report, station map, waveforms and exclusions list. If a dataset fails, return to step 3.1 and select another event/time window. **Never silently replace real observations with synthetic values.**

**Gate 3d:** Instructor signs off on fixed event(s), station/channel list, sufficient P/S and polarity coverage, raw files and QC report. All downstream agents use this frozen manifest.

## 4. Implement one canonical ObsPy data and processing layer

Implement reusable tested ObsPy modules *before* notebooks. Specialist-tool orchestration stays in clear, short notebook cells rather than in an adapter layer.

### Step 4.1 — ObsPy I/O (`io_obspy.py`)

- Read and write ObsPy `Stream`/`Trace` ↔ miniSEED, `Inventory` ↔ StationXML, and `Catalog`/`Event`/`Pick`/`Origin`/`Magnitude`/`FocalMechanism` ↔ QuakeML.
- Use ISO UTC strings, preserve `ResourceIdentifier`, `WaveformStreamID`, phase hints, uncertainties and source attribution.
- Supply pick-to/from normalized CSV only as a presentation/interchange convenience, with a schema validator. QuakeML/ObsPy event objects remain authoritative.
- Store source and transformation metadata; never overwrite raw files.

### Step 4.2 — Waveform preparation (`processing.py`)

Write explicit, documented ObsPy functions for:

1. Trace selection by full SEED ID and time.
2. Gap/overlap inspection and a **declared** policy (skip unusable traces; interpolate only where justified and recorded).
3. Detrending, tapering, bandpass/highpass/lowpass filters, optional response removal and units.
4. Component orientation/rotation when metadata allow, and optional resampling **only with proper anti-aliasing**.
5. Quality flags, noise windows, SNR estimates, arrival windows and reproducible overview plots.
6. Saving processed miniSEED and a processing recipe with parameters and exact input hashes.

Make separate immutable/raw, visualization/picking, ML-input and magnitude-input products where their processing requirements differ. **Do not blindly apply the same filter or deconvolution to first-motion polarity or local-magnitude measurements.**

### Step 4.3 — Observations (`picks.py`, `travel_times.py`)

- Hold picks with event ID, `WaveformStreamID`, phase, time, `QuantityError`, method, reviewer and quality flags in ObsPy `Pick` objects.
- Compute distances/azimuths from ObsPy geodetics; use ObsPy TauP for theoretical arrivals and takeoff angles where the chosen model is supported.
- The Snuffler tutorial is external-only: document how to open prepared miniSEED and review picks, but do not import Pyrocko, launch Snuffler, or parse marker files in project code. Students transcribe reviewed times into a simple notebook pick table, which the notebook turns into authoritative ObsPy `Pick` objects and QuakeML.
- Read vetted analyst/reference picks when publicly provided, using an ObsPy-compatible reader or a clearly tested translator into ObsPy `Pick` objects; record provenance.

**Gate 4:** Round-trips preserve IDs, times, units and uncertainties; preprocessing has deterministic tests against fixtures; source raw files are unmodified.

## 5. Implement notebook-based specialist-tool walkthroughs (no extra data downloaders)

### Step 5.1 — SeisBench/PhaseNet

- Input: ObsPy-prepared `Stream` with validated three-component selection and correct sampling rate, channel ordering and trace alignment. Follow the model's expected preprocessing explicitly; let SeisBench carry out only algorithm-specific internal transformation.
- Output: predictions/picks converted to ObsPy `Pick` and QuakeML with model/version/score annotations. Record score thresholds; avoid treating raw model scores as calibrated probabilities.
- Compare with manual picks after a documented event/phase/station match, including false/missed picks.

### Step 5.2 — PyOcto

- Use short, visible notebook cells to convert ObsPy picks and `Inventory` geometry into the exact PyOcto input schema. No PyOcto acquisition of waveforms or stations.
- Select a teaching 1D velocity model consistent with the association exercise; expose one or two association thresholds.
- Convert associated events/picks back to ObsPy `Catalog`; map algorithm-generated event IDs to reference events using justified time/space matching.

### Step 5.3 — NonLinLoc notebook call

- In the NonLinLoc notebook, build NLL station and arrival files from ObsPy `Inventory` and `Pick` objects; show station aliases, coordinate frames, phase naming, quality/uncertainty and time formats next to the generated files.
- Package a **documented, independently checked** NonLinLoc 1D velocity model and precomputed travel-time grids. Grids are created with NonLinLoc utilities; ObsPy provides their observational inputs and model documentation, not a substitute for the NonLinLoc grid engine.
- Call the installed NonLinLoc executable from an explicit notebook `subprocess.run(...)` cell with captured stdout/stderr and a non-zero exit check.
- Read the small set of reviewed location fields into an ObsPy `Origin` in the notebook, retain native NonLinLoc outputs for review, and avoid a general-purpose wrapper.
- Validate with a known/reference event, cross-checking coordinate conventions, depth sign, origin time and arrival residuals.

### Step 5.4 — Local magnitude

- Perform all shared waveform preparation and amplitude measurements with ObsPy; simulate Wood–Anderson response using the correct instrument metadata and selected regional magnitude convention.
- Verify measured amplitude units, component selection, zero-to-peak versus peak-to-peak convention and distance definition. Document and cite the chosen Southern California ML attenuation relationship, applicable ranges and units.
- Flag clipped signals, missing responses and outlying station estimates rather than reporting misleading values.
- Add ObsPy `Amplitude`, `StationMagnitude` and `Magnitude` objects to the final `Event`.

### Step 5.5 — SKHASH focal-mechanism notebook call

- Prepare reviewed first-motion polarities, station geometry, event origin/depth and takeoff-angle inputs from ObsPy-managed picks, metadata and documented velocity assumptions. Do not claim an arbitrary 8–15-station dataset guarantees a usable mechanism.
- Use visible notebook cells to write the version-specific SKHASH polarity, station and control formats; compare takeoff-angle polarity/coordinate conventions on synthetic fixtures and a vetted real mechanism.
- Call SKHASH with an explicit notebook `subprocess.run(...)` cell, capture logs, and read reviewed acceptable solutions, quality metrics and preferred mechanism into ObsPy `FocalMechanism` when possible. Do not create a general-purpose Python wrapper.

### Step 5.6 — Grond and GrowClust demonstrations

- **Grond:** Provide a known-good precomputed source-inversion example. All input waveforms/metadata must be drawn from the ObsPy-managed dataset; any native Pyrocko assets are prepared externally and their provenance is supplied with the example. The notebook inspects the files and explains the command-line workflow; it does not import Pyrocko or fetch data.
- **GrowClust3D.jl:** Provide a small cluster, ObsPy catalog, and differential times derived from validated ObsPy waveform pairs using ObsPy/numerical routines; notebook cells translate these to GrowClust input and either call a prepared configuration or inspect reviewed outputs. Julia is only used for the specialist relocation algorithm.
- Students do not need to compile either application or compute Green's functions during their 12 hours.

**Gate 5:** Each specialist-tool notebook has an executable preflight, a fixture-based input/output check, a version-specific command example where applicable, and explicit data lineage to ObsPy-managed files. Nothing invokes an external data downloader.

## 6. Build 12 student exercises in teaching order

Every notebook must include: objective; 5–15 minutes of clear theory; beginner-friendly executable cells; a student-editable task; expected output filenames; two interpretation questions; one explicit uncertainty or quality-control question; fallback prepared inputs; and a matching instructor solution. Notebooks call only small shared ObsPy helpers from `src/`; specialist-tool hand-offs, command cells, and result inspection remain concise and visible in the notebook. Keep the hourly durations below.

### Day 1 — Python and observations

#### Hour 1 (00:00–01:00): Python basics using synthetic seismic signals

**Implement in order:**
1. Introduce `pixi run`, notebooks, variables, numeric types, strings, lists and dictionaries (10 min).
2. Explain `import`, NumPy arrays, indexing, sampling frequency and time vectors (15 min).
3. Introduce functions, `for` loops, conditional logic and NumPy statistics (15 min).
4. Plot a reproducible noisy signal with synthetic P and S wave packets using Matplotlib (10 min).
5. Let students change arrival separation, amplitude, SNR and sampling frequency; save `results/day1/synthetic_seismogram.png` (10 min).

**Gate:** Starter notebook runs top to bottom without internet; plots and numerical checks pass.

#### Hour 2 (01:00–02:00): ObsPy data acquisition and data objects

1. Demonstrate `UTCDateTime`, `Trace`, `Stream`, `Inventory`, `Catalog` and `Event` (15 min).
2. Inspect fixed event IDs and waveform/station selection in `configs/dataset.yaml` (10 min).
3. Run the **ObsPy** FDSN event/station/waveform downloader for a small verified subset (15 min).
4. Load fallback miniSEED, StationXML and QuakeML using **ObsPy** if offline (10 min).
5. Inspect sampling rate, channel IDs, station coordinates and instrument responses; save overview plot and table (10 min).

**Outputs:** frozen real data under `data/raw/`, `results/day1/waveform_overview.png`, `results/day1/stations.csv`.

#### Hour 3 (02:00–03:00): ObsPy preprocessing and Snuffler picks

1. With ObsPy, inspect gaps and raw recordings (10 min).
2. Demonstrate detrend, taper, filters, response correction and the distinction between counts/velocity/displacement (15 min).
3. Save processed data with ObsPy; use the notebook's external-tool tutorial to open it in Snuffler for display only (10 min).
4. Pick/review P/S phases in the externally run Snuffler session (15 min).
5. Enter the reviewed times into the notebook pick table and write ObsPy `Pick` objects and QuakeML (10 min).

**Outputs:** `data/processed/...mseed`, `results/day1/manual_picks.xml` (QuakeML), arrival plot. Preserve original raw traces.

#### Hour 4 (03:00–04:00): Travel-time calculations and pick uncertainty

1. Explain phase travel time, P/S intervals, source depth and velocity models (15 min).
2. Calculate theoretical arrivals with **ObsPy TauP**; compare with manual picks (15 min).
3. Repeat picks across students or filtering conditions; assign uncertainty intervals (15 min).
4. Compare pick errors and possible systematic shifts, then save updated ObsPy picks and summary (15 min).

**Outputs:** `results/day1/travel_times.png`, `results/day1/pick_uncertainty.csv` and QuakeML.

### Day 2 — Detection and location

#### Hour 5 (00:00–01:00): STA/LTA and PhaseNet

1. Load ObsPy-prepared continuous recordings (10 min).
2. Compute STA/LTA characteristic functions and triggers using **ObsPy** (15 min).
3. Change thresholds and compare false/missed detections (10 min).
4. Pass ObsPy-prepared three-component traces to pretrained SeisBench PhaseNet (15 min).
5. Convert model picks to ObsPy objects, plot with the recordings and save (10 min).

**Outputs:** `results/day2/stalta.png`, `results/day2/automatic_picks.xml`, detection summary.

#### Hour 6 (01:00–02:00): Pick comparison and PyOcto association

1. Load reference, manual and PhaseNet picks as ObsPy `Catalog`/`Pick` objects (10 min).
2. Match by station/phase/event window and compute residuals/false/missed picks (15 min).
3. Convert picks and ObsPy station geometry to PyOcto (10 min).
4. Run prepared association, adjusting one threshold (15 min).
5. Convert association output to ObsPy catalog; compare matched events and save (10 min).

**Outputs:** `results/day2/pick_comparison.csv`, `results/day2/associated_events.xml`.

#### Hour 7 (02:00–03:00): NonLinLoc absolute location

1. Explain origin time, hypocenter, travel times, residuals, and the inverse problem (15 min).
2. Use visible notebook cells to write ObsPy manual picks and inventory to NonLinLoc formats (10 min).
3. Run a prepared NonLinLoc configuration from an explicit notebook command cell using vetted travel-time grids (15 min).
4. Read the reviewed solution into an ObsPy `Event`/`Origin`; check reference catalog agreement and residuals (10 min).
5. Plot epicenter, depth cross-sections and the sampled location distribution (10 min).

**Outputs:** `results/day2/nonlinloc_location.xml`, map, cross section, residual table, native solver logs.

#### Hour 8 (03:00–04:00): Location uncertainty experiments

1. Establish baseline and explain precision, model bias and station geometry (10 min).
2. Repeat with several stations from one azimuth removed (15 min).
3. Repeat with pick perturbations based on `QuantityError`, using fixed seed and multiple realizations (15 min).
4. Run with a second plausible 1D velocity model (10 min).
5. Compare horizontal/depth spread, shifts and residuals; identify omitted error sources (10 min).

**Outputs:** reproducible ensembles, `results/day2/location_sensitivity.csv`, figures and written interpretation. Do **not** call ensemble spread the full uncertainty unless all relevant terms are modelled.

### Day 3 — Earthquake characterization

#### Hour 9 (00:00–01:00): Local magnitude from ObsPy-prepared amplitudes

1. Explain ML, Wood–Anderson simulation and the selected Southern California formula (15 min).
2. Select suitable raw traces and response metadata with ObsPy; reject clipping (10 min).
3. Measure amplitudes with ObsPy, applying correct filtering/instrument simulation and unit conventions (15 min).
4. Calculate station ML and network magnitude; inspect distance dependence (15 min).
5. Summarize inter-station scatter and biases (5 min).

**Outputs:** ObsPy `StationMagnitude`/`Magnitude` values, `results/day3/station_magnitudes.csv`, scatter figure.

#### Hour 10 (01:00–02:00): First-motion focal mechanisms with SKHASH

1. Explain polarities, radiation patterns, the two nodal planes, and lower-hemisphere projection (15 min).
2. Review actual first-motion observations and ObsPy source/station geometry (10 min).
3. Use visible notebook cells to create SKHASH inputs; inspect takeoff-angle conventions (10 min).
4. Run SKHASH from an explicit notebook command cell using prepared configuration (15 min).
5. Plot mechanism(s), misfits and acceptable solutions; save results (10 min).

**Outputs:** focal-mechanism beachball and polarity plot, SKHASH logs, machine-readable acceptable solutions, and ObsPy `FocalMechanism` where possible.

#### Hour 11 (02:00–03:00): Download an existing catalog and explore basic statistics

**Teaching principle:** This is an **independent, existing catalog downloaded from a published earthquake service**. Students must not build it by combining their Day 1–3 detections, locations, or focal mechanisms. ObsPy remains the only means of acquiring the catalog.

1. Explain catalog sources, event selection, magnitude types, time windows, coordinate conventions, and reporting bias (10 min).
2. Use `obspy.clients.fdsn.Client.get_events(...)` to download an existing Ridgecrest-area catalog for an **explicitly configured region, time span and minimum magnitude**. Inspect `Catalog`/`Event`/`Origin`/`Magnitude`; record provider, query, retrieval time, event resource IDs, and magnitude/origin selection policy (15 min).
3. Save the **unaltered downloaded catalog** as `data/raw/catalogs/ridgecrest_existing_catalog.xml` via ObsPy QuakeML. Convert its selected fields to a pandas DataFrame, with explicit handling of events without origin, magnitude or depth; create a derived CSV under `results/day3/` (10 min).
4. Make simple plots and calculate descriptive statistics: earthquakes per day (or week), cumulative event counts, magnitude histogram and cumulative magnitude–frequency distribution, map of epicenters, depth histogram, and summary counts/median/magnitude range (15 min).
5. Discuss interpretation (10 min): temporal clustering and aftershock decay; spatial clustering and possible fault-zone alignments; depth distribution; Gutenberg–Richter behavior and **magnitude of completeness**. Explain that catalog completeness, location/magnitude uncertainty and changing network detection sensitivity can bias the trends. Do **not** fit b-values unless a defensible magnitude-of-completeness estimate and magnitude homogeneity checks are included.

**Implementation steps for the agent:**

- Add `src/seismology_course/catalog.py` functions `fetch_existing_catalog`, `select_event_parameters`, `catalog_to_dataframe`, `catalog_summary`, and `plot_catalog_statistics`; implement only actual supported APIs, not stubs. All event network calls must use the central ObsPy acquisition module.
- Add a deterministic `configs/catalog_query.yaml` describing provider, bounding box or radius, UTC start/end, minimum magnitude and catalog selection policy. Query limits must avoid server overload or truncated result sets; paginate or split time ranges if required, deduplicate by stable event resource IDs, and record query provenance.
- Cache the unmodified QuakeML download for offline classroom use. The notebook should demonstrate the actual ObsPy query, but load the validated cache when offline; explicitly distinguish downloaded versus cached data.
- Do not reuse the small hand-built course exercise catalog as the statistical dataset. Never silently mix different magnitude scales; label them or filter to a homogeneous type with justified consequences.
- Provide plots with labelled axes and units; plot a cumulative frequency–magnitude relation and **mark any illustrative completeness threshold as illustrative** unless it has been estimated.
- Add automated tests for conversion, missing fields, UTC handling, duplicate IDs and numerical summary counts using a small frozen QuakeML fixture.

**Outputs:** `data/raw/catalogs/ridgecrest_existing_catalog.xml` (immutable QuakeML), `results/day3/existing_catalog.csv`, `results/day3/catalog_statistics.csv`, `results/day3/catalog_rate.png`, `results/day3/catalog_magnitude_frequency.png`, `results/day3/catalog_map.png`, `results/day3/catalog_depth.png`, plus a brief written interpretation of basic trends and limitations.

#### Hour 12 (03:00–04:00): Mechanism uncertainty and advanced demonstrations

1. Re-run SKHASH after removing an azimuthal sector and modifying one reviewed polarity; compare preferred and acceptable mechanism families (20 min).
2. Show a prepared Grond waveform-inversion example; explain the meaning of waveform misfit, Green's functions, moment tensor and model dependence (20 min).
3. Show a prepared GrowClust3D.jl relative-relocation example. Compare original and relocated catalogs and discuss relative versus absolute precision (15 min).
4. Summarize how uncertainty in observations and velocity/source models affects the interpretations, and identify the roles of ObsPy versus the specialist solvers (5 min).

**Outputs:** `results/day3/mechanism_sensitivity.png`, reviewed Grond and GrowClust comparison figures, and a concise interpretation note. This hour is an advanced guided demonstration, not a requirement to run a full new inversion during class.

## 7. Uncertainty and scientific integrity rules

Integrate uncertainty into teaching, code and saved outputs:

| Stage | Perturbation/assessment | Meaning and caveat |
|---|---|---|
| Manual picks | repeated picks; filter dependence; time uncertainty | estimates measurement repeatability, not necessarily accuracy |
| Automatic picks | residual distribution; false/missed phases; score thresholds | model output scores are not automatically calibrated probabilities |
| Location | station removal; Monte Carlo pick times; alternative velocity models | shows different measurement, geometric and structural sensitivities |
| Magnitude | station ML scatter; response and amplitude-window choices | scatter alone does not cover all systematic uncertainty |
| Mechanisms | fewer polarities; polarity reversals; takeoff-angle model | acceptable solutions and nodal-plane ambiguity matter |
| Relocation | compare initial/relocated clusters and differential-time fit | improved relative precision does not ensure accurate absolute position |

Use fixed random seeds for reproducible teaching demonstrations. Always record sample size and perturbation distribution. Store per-run parameter files and raw solver logs. Distinguish empirical sensitivity analyses from statistically calibrated confidence or credible intervals; do not equate formal precision with accuracy.

## 8. Test plan and acceptance gates

Implement both unit tests (small offline fixtures) and end-to-end smoke tests (frozen real data).

1. **Environment:** Pixi installs; imports and runnable version checks succeed; external-tool tutorials document tested command paths and version checks. No GUI launch is required in CI.
2. **Acquisition:** only ObsPy FDSN client routines retrieve real waveform, event and station data; network outages yield clear fallback messages.
3. **Provenance:** frozen event/station manifest, raw file hashes, provider, UTC retrieval time and exact response metadata are recorded.
4. **Waveform QC:** corrupt/missing channels, response mismatches, gaps, clipping and invalid epochs cause actionable errors or quality exclusions.
5. **Processing:** raw files never change; processed outputs have exact processing history, channels, units and reproducible numeric results.
6. **Pick entry:** the Snuffler tutorial produces a documented manual hand-off; notebook pick-table validation preserves station ID, phase, UTC time and uncertainty in ObsPy/QuakeML.
7. **Auto pick/associate:** SeisBench and PyOcto consume ObsPy-generated inputs and produce documented ObsPy-backed output objects.
8. **Location:** the NonLinLoc notebook's generated inputs and reviewed output import pass reference checks for lat/lon, depth, origin time, arrivals and residuals.
9. **Magnitude:** independently checked reference amplitude/ML cases pass with explicit units, WA response and regional calibration.
10. **Mechanisms:** the SKHASH notebook's version-specific conventions and at least one reviewed real example pass scientific comparison, including acceptable-solution metrics.
11. **Existing catalog and statistics:** the independent published catalog is actually fetched through ObsPy, preserved unaltered as QuakeML, re-readable with ObsPy, and accompanied by deterministic statistics and plots. The notebook handles missing data and explains completeness, magnitude-type and temporal/spatial selection biases.
12. **Teaching:** every notebook runs from a clean prepared state; exercise outputs appear under persistent `results/`; instructor solutions exist; full rehearsal completes within the 12-hour course.
13. **No hidden downloads:** static scan and run-time inspection find no FDSN clients, HTTP downloaders or auto-fetch calls outside the centralized ObsPy acquisition module. Model weights or software dependencies may be downloaded once during **environment preparation**, not during class, and must be cached/documented.

For network access, retry conservatively and honor SCEDC provider limits; never run many simultaneous wildcard requests. A passing offline test is mandatory.

## 9. Exact work-package sequence for agents

**WP-01 — Scaffold and Pixi.** Create project structure, environment, launch tasks, platform checks and persistence tests. Deliver commit and test log. **Then gate 1–2.**

**WP-02 — ObsPy-only dataset acquisition.** Implement event discovery, station discovery, bounded waveform downloads, StationXML and QuakeML saving, manifests, hashes, QC, and offline archive. Propose real event IDs, selected stations and windows. **Stop at gate 3 until all real input data are verified and instructor-reviewed.**

**WP-03 — ObsPy processing and canonical data models.** Implement reusable I/O, filtering, response correction, quality metadata, picks, travel times, amplitude measurements and round-trip tests. **Gate 4.**

**WP-04 — Day 1 notebooks.** Implement hours 1–4; solve all beginner exercises and save fallback outputs.

**WP-05 — Day 2 detection/association.** Implement ObsPy STA/LTA, ObsPy-to-PhaseNet inputs, ObsPy-to-PyOcto conversion, outputs and comparison tests.

**WP-06 — NonLinLoc and location uncertainty.** Implement the notebook call, prepared travel-time grids, reference solution and automated perturbation experiment. Validate physical units, geometry and reproducibility.

**WP-07 — Day 3 local magnitude.** Implement correct Southern California ML formula and ObsPy amplitude/response workflow, with calibration tests.

**WP-08 — SKHASH and uncertainty.** Select/review a polarity-ready event; implement visible notebook input cells, controls, command execution, results and robustness tests.

**WP-09 — Existing catalog statistics and advanced demonstrations.** Implement the Hour 11 ObsPy-only published-catalog download, immutable QuakeML cache, tabular extraction, event-rate, magnitude–frequency, depth and spatial statistics, tests and basic interpretation. Separately build Hour 12 reviewed SKHASH sensitivity, Grond and GrowClust offline demonstrations with strict provenance to ObsPy-prepared data.

**WP-10 — Integration and student release.** Assemble all 12 notebooks, instructor/student guides, frozen data package, clean-room platform tests and the independently downloaded existing catalog, its basic statistics and the reviewed advanced demonstrations. Run and time a full rehearsal. **Gate 5 and final acceptance checklist.**

Parallel development is allowed **only after** shared schemas, event selections, dataset manifests and scientific assumptions are frozen. Each agent must return: files changed, commands run, tests passed/failed, dataset IDs used, and outstanding limitations. Agents must never claim unverified waveforms or mechanisms work.

## 10. Final release checklist

- [ ] All observed seismic data are accessed/downloaded via ObsPy only.
- [ ] All shared waveform preprocessing and amplitude measurement use ObsPy.
- [ ] No second, undocumented seismic-data acquisition path exists.
- [ ] Real Ridgecrest events/stations are frozen after actual download and QC.
- [ ] Data, metadata and reference observations work fully offline.
- [ ] Raw waveforms and StationXML remain immutable, with provenance and checksums.
- [ ] All specialist programs use documented notebook hand-offs from ObsPy-managed inputs.
- [ ] Python and ObsPy work on tested student platforms; external Snuffler instructions and any WSL2 fallback are documented and tested.
- [ ] The 12 hourly notebooks each run successfully and have solutions.
- [ ] NonLinLoc location and uncertainty exercises reproduce reviewed outputs.
- [ ] Local magnitude uses the correct Wood–Anderson and regional calibration conventions.
- [ ] SKHASH mechanisms use genuine reviewed polarity data and tested takeoff-angle conventions.
- [ ] Grond and GrowClust have runnable or fully reviewed offline demonstrations.
- [ ] Student work persists in project directories and survives environment restarts.
- [ ] Hour 11 downloads an existing published catalog with ObsPy; its unmodified QuakeML cache, summary statistics and figures reproduce offline.
- [ ] Hour 11 includes basic interpretation of seismicity rates, frequency–magnitude, spatial and depth patterns, plus completeness and magnitude-type caveats.
- [ ] Hour 12 includes SKHASH sensitivity and prepared Grond/GrowClust demonstrations.
- [ ] Complete course fits 3 × 4 hours in a rehearsal.

**Implementation rule for every agent:** perform the current step, test its outputs and only then progress. If an event lacks usable waveform/StationXML/polarity data, revise the event selection; never solve the problem by inventing measurements.
