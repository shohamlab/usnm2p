# AO_analysis: changes needed to run on segment-averaged data

Checked against commit `5326bbd`.

`dataset_analysis` now saves one `segavg` file per dataset via `save_segment_average_dataset`:
- **Data:** profiles indexed `(run, trial, frame, segment)`.
- **Info table:** gains these columns:
  - `npix_per_seg`
  - `is_bidir_scanning`
  - `dwell_time` (s)
  - `line_period` (s)
  - `lpf`
- **`npix_per_seg` varies between datasets.** It is chosen from each dataset's maximum PRF: 256 (row
  averaging) at ≤ 100 Hz, 16 at 1 kHz. Segment *indices* therefore mean different things in different
  datasets. This is the main structural change for this notebook.

---

## A. Decisions to make first

1. **How to aggregate across datasets when `npix_per_seg` differs.**
   - `aggregate_across_datasets` (cell 19) groups by `(group_key, frame, segment)`. Segment 5 is a
     different time in a 16-segment dataset than in a 1-segment-per-line dataset.
   - **(a) Simplest:** in `aggregate_across_datasets`, group by `(group_key, Label.TIME)` instead of
     `(frame, segment)`, after rounding `Label.TIME` onto a common grid. You could also interpolate onto
     a common time vector per group. Every plot that calls it (cells 21, 23, 25, 27, 29, 31, 33)
     depends on this.
   - **(b)** Force one `npix_per_seg` for every dataset in `dataset_analysis` (e.g. set from the
     highest PRF across all datasets). Simpler downstream, but low-PRF files become 16× larger.
   - **(c)** Only aggregate across datasets after `split_by_pulse` +
     `interp_over_smooth_pulse_relative_time` (cell 41 onwards), which already put everything on a
     common time axis. Keep cells 17–33 per dataset.
2. **Grouping variable when PRF varies.**
   - `group_key` is `ISPTA` (main) or `OFFSET`. Runs with different PRFs but the same P and DC have
     the same ISPTA, so they get merged in every `groupby(group_key)` (cells 19, 33, 35, 37, 39, 43,
     48, 50).
   - `get_param_code` / `harmonize_run_index` do include PRF if it varies, so run matching is fine;
     only the plotting/aggregation key is ambiguous.
   - Options:
     - add a `prf` `analysis_type` with `group_key = Label.PRF`;
     - group by `(group_key, PRF)`;
     - restrict this notebook to one PRF at a time.
3. **Keep or drop template alignment (cells 31, 33).** With exact sample times, each dataset's
   trigger delay can be passed directly as the time origin (`onset=get_stim_trig_delay(dataset)`).
   That makes the index shift/stretch alignment mostly unnecessary. If you keep it, see C2.

---

## B. Hard failures: the notebook stops here (in order)

| Cell | Code | Fix |
|---|---|---|
| 9 | `get_data_root(kind=DataRoot.ROWAVG)` | `DataRoot.ROWAVG` no longer exists. Use `DataRoot.SEGAVG`. |
| 9 | `load_rowavg_dataset(...)` | Use `load_segment_average_dataset`. Same 6-tuple output. |
| 9 | `dFF.groupby([RUN, FRAME, Label.ROW])` | `Label.SEGMENT`, or `get_subframe_key(dFF.index)` to also accept old files. |
| 9 | `PRF = get_singleton(info_table, Label.PRF)`, `npulses = int(dur * PRF)` | Raises if PRF varies. Use a PRF series per (dataset, run), like `col_PRF_mapper` in `dataset_analysis`. `npulses` is unused later. |
| 9 | `lpf = get_singleton(info_table, Label.LPF)` | Works (lpf is still saved) but no longer means "samples per frame". Remove, see C1. |
| 9 | `FRAMEROW` + `add_time_to_table(fps=fps * lpf)` (end of cell) | Wrong for segments. Replace with per-dataset true time (C1). |
| 15 | `pltkwargs['stimPRF'] = PRF` | `plot_segagg_profiles` has no `stimPRF` argument → `TypeError`. Pass `col_PRF_mapper` (a map from `group_key` to PRF) instead. |
| 17, 21, 23, 25, 27, 29, 31, 33 | `plot_rowagg_profiles(...)` | Renamed `plot_segagg_profiles`. |
| 41 | `split_by_pulse(..., PRF, onset=...)` | Scalar PRF and no `tsub`. See C3. |

---

## C. Changes needed for correct results

1. **Time column (end of cell 9).** Compute each dataset's segment times from its own info table, then
   the sample times:
   ```python
   def get_dataset_seg_times(table, dims):
       dt, lp, npix, bidir = get_singleton(table, ['dwell_time', 'line_period', Label.NPIXPERSEG, 'is_bidir_scanning'])
       if dt is None or lp is None or np.isnan(dt) or np.isnan(lp):
           return None  # -> uniform timing fallback
       return get_segment_times(dims, dt, lp, npix=npix, bidir=bidir)

   seg_times = {
       d: get_dataset_seg_times(info_table.loc[d], Fbase.loc[d].groupby(Label.RUN).first().shape)  # frame shape
       for d in info_table.index.unique(Label.DATASET)}
   trialagg_dFF[Label.TIME] = trialagg_dFF.groupby(Label.DATASET, group_keys=False).apply(
       lambda df: pd.Series(get_sample_times(df.droplevel(Label.DATASET).index, fidx, fps, tsub=seg_times[df.name]), index=df.index))
   ```
   - Get the frame shape `dims` from `Fbase` (`(nrows, ncols)`), not from `lpf`.
   - `info_table` loses the extra columns if `exp_keys` restricts it. Read them before
     `harmonize_run_index`, or keep `seg_times` as a dict keyed by dataset as above.
2. **Template matching (cell 31) → library functions.**
   - `get_stimulus_dFF_template(onset, BD, PRF, DC, fps, lpf)` and
     `extract_matching_parameters(..., fps, lpf)` assume `fps * lpf` evenly spaced samples per frame.
     Change them to take the stimulus-frame sample times `tsub`: template =
     `get_stim_envelope(tsub, tpulses)`, with the causality offset expressed in seconds.
   - `align_signal`: `rel_stim_shift = round(rel_stim_delay * fps * lpf)` and
     `shift_signal`/`stretch_signal` work in samples. Samples are not evenly spaced (no samples during
     line flyback), so convert to a time shift and interpolate. Or drop the step (A3).
   - PRF and DC must come from each run's info, not from globals.
3. **Splitting by pulse (cell 41).**
   - `split_by_pulse` takes one `tsub` series indexed by segment, but `tsub` differs per dataset.
     Either call it per dataset:
     ```python
     dFF_by_pulse = pd.concat({
         d: split_by_pulse(trialagg_dFF.loc[d, ykey], fidx, fps, dur, PRF_mapper.loc[d],
                           onset=..., DC=DC_mapper.loc[d], tsub=seg_times[d])
         for d in seg_times}, names=[Label.DATASET])
     ```
     or extend `split_by_pulse` to accept a dict / dataset-indexed `tsub`, resolved per group like PRF.
   - `onset`: with alignment dropped, use `get_stim_trig_delay(d)` per dataset. `'auto'` already does
     this when `Label.DATASET` is in the index.
4. **Stitching (cell 33, `get_stitch_points`).** Uses the global `PRF` for
   `toff`, `tpulses` and `tbounds`. Get it from the group (`get_singleton(df, Label.PRF)` after adding
   PRF to `exp_keys`).
5. **Pulse-duration shading (cells 41, 46).** `PD = DC / PRF` uses the global PRF. Use each run's PRF.
6. **Dip metric (cells 43, 48).** `-(max - min)` is biased by noise when there are many samples per
   pulse (the flat controls sit around −5%). Consider `baseline − min`, where the baseline is the
   mean of the pre-pulse (negative pulse-relative time) samples.

---

## D. Cleanup and minor issues

- **Cells 11 and 13: `np.arange(lpf)`.** These select the image columns of the pixel-wise frame
  dataframes (`Fbase`, `stim_mask`, ...), which are unchanged 256×256 images. They work by accident
  because nrows = ncols. Use `Fbase.columns` instead.
- **Cells 23, 25 and 27** (only run with `show_processing_steps = True`):
  - They repeat `process_intraframe_fluorescence` step by step, using `Label.ROW` and `lpf`.
  - Replace with `get_subframe_key(...)` and the number of samples per frame, or delete them (cell 29
    already does the whole process).
  - Their `groupby([DATASET, RUN, FRAME])` is fine.
- **Memory:** cell 9 concatenates every dataset. 1 kHz datasets are about 16× larger than before.
  - Average across trials immediately after loading (already done).
  - Consider dropping frames outside `tbounds['default']` at load time.
- **`fit_raster_artifact` (postpro):** handles both index types, but uses sample index as time.
  Not used in this notebook.

## Already working with segment data (no change needed)

- **Processing functions:** `process_intraframe_fluorescence`, `split_by_pulse` (single dataset),
  `get_sample_times`, `get_segment_times`, `interp_over_smooth_pulse_relative_time`.
- **Run handling:** `harmonize_run_index`, `free_expand_and_add`, `expand_and_add`, `get_mux_slice`.
- **Plotting:** `plot_segagg_profiles` uses `Label.TIME` only.
