# AO_analysis: changes still needed after the segment refactor

Status as of commit `9633596` ("ready for AO re-computation"). `dataset_analysis.ipynb` now saves
segment-averaged profiles, indexed `(run, trial, frame, segment)`, via `save_segment_average_dataset`.
`AO_analysis.ipynb` still expects the old row-averaged format.

## Will break (renamed or removed names)

| Cell | Code | Fix |
|---|---|---|
| 9 | `get_data_root(kind=DataRoot.ROWAVG)` | `DataRoot.ROWAVG` no longer exists. Use `DataRoot.SEGAVG`. |
| 9 | `load_rowavg_dataset(...)` | Renamed `load_segment_average_dataset` (fileops). It returns the same 6-tuple, so only the name changes. (Its docstring says "5-tuple", which is wrong.) |
| 9 | `groupby([RUN, FRAME, Label.ROW])` | Use `get_subframe_key(dFF.index)` (or `Label.SEGMENT`). |
| 9 | `lpf = get_singleton(info_table, Label.LPF)` | Replace with the number of samples per frame, from `index.get_level_values(subkey).max() + 1`, and the number of pixels per segment, `npix`, from the info table once it is saved there. |

## Row/LPF assumptions in the notebook (replace with segment equivalents)

- **Cell 9 (lines 135–142): `FRAMEROW` time column.** It assumes evenly spaced samples (`fps * lpf`).
  Replace with
  `trialagg_dFF[Label.TIME] = get_sample_times(trialagg_dFF.index, fidx, fps, tsub=seg_times)`,
  where `seg_times = get_segment_times(dims, dwell_time, line_period, npix, bidir)`.
  - This needs `dwellTime`, `scanLinePeriod`, `npix` and `bidir` for each dataset. They are **not saved
    yet**: add them to the info table in `dataset_analysis` before saving.
- **Cell 11 (`np.arange(lpf)`) and cell 13 (`swaplevel(group_key, Label.ROW)[np.arange(lpf)]`):** these
  select the columns of the **frame** dataframes (`Fbase`, `stim_mask`, ...), which are still pixel
  images. They should use the number of image columns (frame width), not `lpf`. Their behaviour is
  unchanged; only the variable name is wrong.
- **Cells 23, 25 and 27 (step-by-step detrending, scan-artifact profile, rolling baseline):**
  - Cell 23 uses `Label.ROW` and `lpf - 1`.
  - Cell 25 uses `groupby([..., Label.ROW])`.
  - Cell 27 uses `wroll * fps * lpf`.

  These cells redo `process_intraframe_fluorescence` (cell 29) by hand, which already works with
  segment data. Either swap in the subkey and the number of samples per frame, or delete them and keep
  cell 29.
- **Cell 41: `split_by_pulse(trialagg_dFF[ykey], fidx, fps, dur, PRF, onset=...)`.**
  - Without `tsub=seg_times` it falls back to evenly spaced timing and logs a warning.
  - With the new PRF range, `PRF` should be the per-run mapper series, as in `dataset_analysis`, not a
    singleton, and `DC` should be passed too.
- **Cell 9: `PRF = get_singleton(info_table, Label.PRF)`, `npulses = int(dur * PRF)`.** This fails
  if datasets mix several PRFs.
- **Cell 33 (`get_stitch_points`): uses the global `PRF`.** Use each group's PRF.
- **Cell 43: dip metric `-(x.max() - x.min())`.** This is biased by noise at high sample counts (the
  flat runs sit around −5%). Consider referencing each dip to its pre-pulse baseline instead.

## Library functions that still assume rows / evenly spaced sampling

- **`postpro.get_stimulus_dFF_template(onset, BD, PRF, DC, fps, lpf)`.** Builds the template on an
  evenly spaced `1/(lpf*fps)` grid. Make it take the sample times `tsub` (from `get_segment_times`) and
  evaluate `get_stim_envelope(tsub, tpulses)`.
  - The one-sample causality offset should be in seconds, not samples.
- **`postpro.extract_matching_parameters(..., fps, lpf, ...)`.** Uses `fs = fps * lpf` to convert
  `max_shift` and to report `effective fs` and `offset (ms)`. Pass `tsub` / the number of samples per
  frame instead.
  - Shift-in-samples is only meaningful for evenly spaced samples. With line flyback, segment samples
    are not evenly spaced in time, so shifting/stretching by an index (`shift_signal`,
    `stretch_signal`) is only approximate.
  - Consider aligning in time (interpolating onto `tsub + delay`) instead.
- **Cell 31 `align_signal`:** `rel_stim_shift = round(rel_stim_delay * fps * lpf)` has the same issue.
  - With true sample times, `get_stim_trig_delay(dataset)` can go straight into
    `split_by_pulse(onset=...)` / `get_sample_times`.
  - That may make the template-matching alignment step unnecessary.
- **`postpro.fit_raster_artifact`:** already handles both segment and row indexes, but builds its time
  axis from sample indices, which is not exact with flyback. Low priority.

## Already working with segment data (no change needed)

- `process_intraframe_fluorescence`, `split_by_pulse`, `get_sample_times` and
  `interp_over_smooth_pulse_relative_time`.
- `plot_rowagg_profiles`: uses `Label.TIME` only, but its name could be generalized.
- `harmonize_run_index`, `free_expand_and_add` and `get_mux_slice`: index-agnostic.

## Data-size note

With small `npix`, the saved files are about `ncols / npix` times larger than row-averaged ones.
- Cell 9 loads every dataset into memory and concatenates them.
- Consider restricting the saved frames to a window around `fidx.iref` in `dataset_analysis` first.
