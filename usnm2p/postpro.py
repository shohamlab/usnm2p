# -*- coding: utf-8 -*-
# @Author: Theo Lemaire
# @Date:   2021-10-15 10:13:54
# @Last Modified by:   Theo Lemaire
# @Last Modified time: 2026-12-18 13:27:13

''' Collection of utilities to process fluorescence signals outputed by suite2p. '''

import logging
import warnings
from collections import Counter
from itertools import combinations, product
import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
import matplotlib.pyplot as plt
from tqdm import tqdm
from scipy.ndimage import maximum_filter1d, minimum_filter1d, gaussian_filter1d
from scipy.optimize import curve_fit
from scipy.signal import butter, sosfiltfilt, find_peaks, peak_widths, welch, hilbert, periodogram, stft, correlate, correlation_lags
from scipy.stats import skew, norm, ttest_ind, linregress, chi2
from scipy.stats import t as tstats
from scipy.stats import f as fstats
from scipy.stats import zscore
from scipy.interpolate import griddata, interp1d
import spectrum
import statsmodels.api as sm
from statsmodels.formula.api import ols
from functools import wraps
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from patsy import dmatrix

from .constants import *
from .logger import logger
from .utils import *
from .parsers import parse_2D_offset
from .surrogates import generate_surrogate


# Register tqdm progress functionality to pandas
tqdm.pandas()


def split_first_dim(arr, npersplit, verbose=False):
    '''
    Split the first dimension of an array into two dimensions.

    :param arr: input array
    :param npersplit: number of elements per split (must be an integer divider of first dimension)
    :verbose (optional): whether to log process (defaults to False)
    :return: reshaped array with first dimension split into two dimensions
    '''
    shape = arr.shape
    if shape[0] % npersplit != 0:
        raise ValueError(f'cannot split first dimension length ({shape[0]}) into {npersplit}-long segments')
    nsplits = shape[0] // npersplit
    new_shape = (nsplits, npersplit) + shape[1:]
    if verbose:
        logger.info(f'splitting input array first dimension into {nsplits} {npersplit}-long segments')
    return arr.reshape(new_shape)


def ravel_first_two_dims(arr):
    '''
    Ravel the first two dimensions of an array into a single dimension.

    :param arr: input array (at least 2D)
    :return: reshaped array with first two dimensions raveled into a single dimension
    '''
    if arr.ndim < 2:
        raise ValueError(f'cannot ravel {arr.ndim}D array')
    shape = arr.shape
    new_shape = (shape[0] * shape[1],) + shape[2:]
    return arr.reshape(new_shape)


def bin_along_scan_path(F, npix, bidir=False):
    '''
    Average a fluorescence stack by groups of consecutive pixels along the raster scanning path.

    Groups are formed within each scan line (never across line boundaries), since
    consecutive lines are separated by a flyback (unidirectional) or turnaround (bidirectional)
    period during which no samples are acquired.

    :param F: 3D (nframes, nrows, ncols) fluorescence stack, stored in spatial orientation
    :param npix: number of consecutive pixels per group
    :param bidir: whether scanning is bidirectional (e.g. resonant-galvo), in which case
        odd lines are acquired right-to-left. Otherwise (e.g. galvo-galvo), all lines are
        acquired left-to-right.
    :return: 3D (nframes, nrows, ngroups) array of group-averaged fluorescence, where the last
        two axes are ordered in acquisition (temporal) order, such that raveling them yields a
        chronologically ordered sequence.
    '''
    nframes, nrows, ncols = F.shape
    if npix < 1 or npix > ncols:
        raise ValueError(f'invalid number of pixels per group ({npix}) for {ncols}-pixels lines')

    # For bidirectional scanning, flip odd lines so that columns follow acquisition order
    # (acquisition software stores lines in spatial orientation, i.e. already "un-flipped")
    if bidir:
        logger.info('reordering odd lines to match bidirectional scanning path')
        F = F.copy()
        F[:, 1::2, :] = F[:, 1::2, ::-1]

    # Discard trailing pixels of each line (in acquisition order) that do not fill a complete group
    ngroups, nrem = divmod(ncols, npix)
    if nrem > 0:
        logger.warning(
            f'{ncols} pixels per line not divisible by {npix} -> discarding last {nrem} pixels of each line')
        F = F[:, :, :ngroups * npix]

    # Average across consecutive pixels within each group
    logger.info(f'averaging fluorescence across groups of {npix} consecutive pixels along scan path')
    return F.reshape(nframes, nrows, ngroups, npix).mean(axis=-1)


def extract_fluorescence_profile(F, qbase=None, avgkey=None, npix=None, bidir=False, relchange=False, zscore=False, serialize=False, nsplit=None):
    '''
    Extract fluorescence profile (either absolute or relative change) from a stack,
    by averaging across a specific dimension.

    :param F: 3D (single channel) or 4D (multi-channel) fluorescence stack
    :param qbase (optional): quantile for baseline extraction, if change or relative change is required
    :param avgkey (optional): key specifying dimension to average across, if any. One of:
        - None: no aggregation
        - 'frame': average across entire frame
        - 'row': average across column for each frame row
        - 'segment': average across segments of `npix` consecutive pixels along the scan path,
            yielding a (nframes, nsegments) profile with segments in acquisition order 
            (row-averaging being the special case npix = ncols)
    :param npix (optional): number of consecutive pixels per segment (required if avgkey='segment')
    :param bidir (optional): whether raster scanning is bidirectional (e.g. resonant-galvo) or
        unidirectional (e.g. galvo-galvo). Determines the temporal ordering of pixels within
        odd lines, used for 'segment' averaging and for pixel-level serialization (defaults to False)
    :param relchange (optional): whether to compute relative change in fluorescence (only when qbase is provided, defaults to False)
    :param serialize (optional): whether to serialize data, if not already frame-averaged (defaults to False)
    :param nsplit (optional): number of segments to split the output profile into
    :return: 1D (if linear) or 2D (if split) frame-average or row-average fluoresence profile
    '''
    # Check valididty of averaging key
    if avgkey is not None and avgkey not in ('frame', 'row', 'segment'):
        raise ValueError(f'cannot compute "{avgkey}"-average')
    if avgkey == 'segment' and npix is None:
        raise ValueError('"npix" must be provided for "segment" averaging')

    # Check input dimensionality
    nd = F.ndim
    if nd > 4 or nd < 3:
        raise ValueError(f'cannot extract fluorescence profile from {nd}-dimensional input')

    # If multi-channel, run independently on each channel
    if nd == 4:
        return np.array([extract_fluorescence_profile(
            x, qbase=qbase, avgkey=avgkey, npix=npix, bidir=bidir,
            relchange=relchange, zscore=zscore, serialize=serialize, nsplit=nsplit) for x in F])

    # Segment averaging along scan path: flatten (row, segment) dimensions into a single
    # segment dimension, in acquisition order
    if avgkey == 'segment':
        F = bin_along_scan_path(F, npix, bidir=bidir)
        F = F.reshape(F.shape[0], -1)

    # No aggregation + bidirectional scanning: reorder odd lines to acquisition order,
    # so that pixel-level serialization yields a chronologically ordered sequence
    elif avgkey is None and bidir and serialize:
        F = bin_along_scan_path(F, 1, bidir=True)

    # Average across specified axi(e)s, if any
    elif avgkey is not None:

        # Select averaging axis dimensions based on proivided key
        avgax = {
            'frame': (1, 2),  # frame-average: average across row and column axes
            'row': 2  # row-average: average across column axis
        }[avgkey]

        # Average across relevant axes to get temporal profile(s)
        logger.info(f'extracting {avgkey}-average profile')
        F = np.mean(F, axis=avgax)

    # If baseline quantile is provided, compute pixel-wise baseline fluorescence
    if qbase is not None:
        F0 = np.quantile(F, qbase, axis=0)
        # If specified, compute relative change in fluorescence
        if relchange:
            logger.debug('computing element-wise dFF profiles')
            F = (F - F0) / F0
        # Otherwise, compute absolute changes in fluorescence
        else:
            logger.debug('computing element-wise (F - F0) profiles')
            F = F - F0

    # If specified, zscore the fluorescence profile
    if zscore:
        logger.info('z-scoring fluorescence profile')
        F = (F - np.mean(F, axis=0)) / np.std(F, axis=0)

    # If requested, serialize to convert to single time-varying profile
    if serialize and F.ndim > 1:
        logger.debug(f'serializing across {F.shape[1:]} {avgkey if avgkey is not None else "pixel"}s to yield single time-varying vector')
        F = F.ravel()

    # If nsplit provided, apply
    if nsplit is not None:
        logger.debug('splitting across first dimension')
        F = split_first_dim(F, nsplit)
    
    # Return profile
    return F


def process_intraframe_fluorescence(y, fidx, fps, npre=3, detrend=False, wroll=None, subkey=None, verbose=True):
    '''
    Process intraframe fluorescence signal.

    :param y: multi-indexed (*:, frame, segment) series containing fluorescence data. A (*, frame, row)
        index is also accepted (row-averaging being the special case of 1 segment per line).
    :param fidx: FrameIndexer object
    :param fps: frame sampling frequency (frame per second)
    :param npre: number of pre-stimulus frames to average from to get predictive
        scanning-induced intraframe variation profile
    :param detrend: boolean stating whether or not to remove the slow physiological baseline by linearly detrending
        between the last sample of each frame.
    :param wroll: size of rolling window (in seconds) for "rolling max" computation. If none, no baseline smoothing is applied.
    :param subkey: name of the intra-frame sample index level (inferred from index if None)
    :param verbose: whether to log different process steps
    :return: pandas dataframe with pulse-evoked dips
    '''
    # Check that data contains frame and intra-frame sample indexes
    idxdims = y.index.names
    if Label.FRAME not in idxdims:
        raise ValueError(f'"{Label.FRAME}" dimension not found in data index')
    if subkey is None:
        subkey = get_subframe_key(y.index)
    
    # If data contains extra dims, call function recursively for each extra dims group
    extradims = [k for k in idxdims if k not in [Label.FRAME, subkey]]
    if extradims:
        logger.info(f'processing intraframe fluorescence signal across {extradims} combinations')
        yout = (y
            .groupby(extradims)
            .apply(lambda yy: process_intraframe_fluorescence(
                yy.droplevel(extradims), fidx, fps, npre=npre, detrend=detrend, wroll=wroll,
                subkey=subkey, verbose=False))
        )
        if isinstance(yout, pd.DataFrame):
            yout = yout.stack(level=[Label.FRAME, subkey])
        return yout

    # Ensure (frame, sample) level ordering and sorting
    y = y.reorder_levels([Label.FRAME, subkey]).sort_index()

    # Store series name, and temporarily replace it
    name = y.name
    y.name = 'tmp'
    
    # Subtract pre-stimulus baseline level
    y = y - y.loc[:fidx.iref].median()

    # Extract intra-frame sample index, and number of samples per frame
    isub = y.index.get_level_values(subkey).values
    nsub = isub.max() + 1

    # If frame-rate detrending is requested 
    if detrend:
        # Interpolate values between the last sample of each frame to extract "physiological response trend"
        if verbose:
            logger.info('interpolating slow physiological response trend')
        yresp = y.copy()
        yresp[isub != nsub - 1] = np.nan
        yresp.iloc[0] = y.iloc[0]
        yresp = yresp.interpolate(method='linear')

        # Subtract interpolated response trend from original profile
        if verbose:
            logger.info('subtracting interpolated response trend')
        y = y - yresp

    # Compute average intra-frame variation (scanning artifact) profile from n preceding frames
    if verbose:
        logger.info(f'computing average scanning-induced intra-frame variation profile from {npre} baseline frames')
    ypreavg = y.loc[pd.IndexSlice[fidx.iref - npre:fidx.iref - 1]].groupby(subkey).mean()

    # Expand average profile across frames, and subtract
    if verbose:
        logger.info('subtracting baseline intra-frame variation profile')
    yscan = expand_to_match(ypreavg, y.index)
    yscan = yscan.swaplevel(0, 1).sort_index()
    y = y - yscan

    # If specified, apply frame-by-frame rolling filter to extract baseline
    if wroll is not None:
        if verbose:
            logger.info('applying frame-by-frame rolling filter to extract remaining intra-frame LF baseline')
        w = int(np.round(wroll * fps * nsub))  # Rolling window size (in samples)
        if w % 2 == 0:  # Ensure odd window size
            w += 1
        ybaseline = (y
            .groupby(Label.FRAME)
            .transform(lambda x: gaussian_filter1d(quantile_filter(x.values, w, 1), w // 2))
        )

        # Subtract frame-by-frame baseline fit from baseline corrected profile
        if verbose:
            logger.info('subtracting frame-by-frame baseline fit')
        y = y - ybaseline

    # Reset series name and return
    return y.rename(name)


def get_sampling_gap_mask(tgrid, t, gap_factor=3.):
    '''
    Identify points of a time grid that fall within sampling gaps of an irregularly sampled signal
    (e.g. line flyback periods), i.e. between consecutive samples separated by more than
    gap_factor times the median sampling interval. Values interpolated at these points would
    be fabricated (linear ramps across the gap), rather than measured.

    :param tgrid: time grid (sorted array)
    :param t: signal sample times (array, not necessarily sorted)
    :param gap_factor: gap detection threshold, relative to median sampling interval.
        If None, no gap is detected.
    :return: boolean array of the same size as tgrid (True = within sampling gap)
    '''
    tgrid = np.asarray(tgrid, dtype=float)
    mask = np.zeros(tgrid.size, dtype=bool)
    tu = np.unique(np.asarray(t, dtype=float))  # sorted unique sample times
    if gap_factor is None or tu.size < 3:
        return mask
    dt = np.diff(tu)
    isgap = dt > gap_factor * np.median(dt)
    if not isgap.any():
        return mask
    # For each grid point strictly between 2 samples, check whether the enclosing interval is a gap
    idx = np.searchsorted(tu, tgrid, side='left')
    inside = (idx > 0) & (idx < tu.size)
    ii = idx[inside]
    mask[inside] = isgap[ii - 1] & (tu[ii] != tgrid[inside])
    return mask


def interp_over_smooth_pulse_relative_time(y, npts=50, by=None, gap_factor=3.):
    '''
    Harmonize pulse-relative relative vectors across pulses and other dimensions, by interpolating
    each pulse profile over a smooth, uniform pulse-relative time vector.

    :param y: (*, pulse, pulse-relative time) indexed series
    :param npts: number of points of smooth pulse-relative time vector
    :param by (optional): defines groups of profiles that must share the same pulse-relative time vector
        (e.g. conditions with identical PRF), while allowing different vectors across groups (e.g.
        conditions with different PRFs). Either the name of an index level (e.g. Label.RUN), or a series
        indexed by one of the index levels (e.g. a run-indexed PRF mapper), in which case profiles are
        grouped by mapped value. If None, a single vector is used for all profiles.
    :param gap_factor (optional): grid points falling within sampling gaps of a given profile (i.e.
        intervals larger than gap_factor times its median sampling interval, e.g. due to line flyback
        at high PRFs) are set to NaN instead of being linearly interpolated, so that subsequent averaging
        across pulses only relies on measured samples. If None, no gap masking is applied.
    :return: (*, pulse, pulse-relative time) indexed series with uniform pulse-relative time vectors
    '''
    logger.info(f'interpolating {y.name} values over smooth {npts}-points pulse-relative time vector...')
    gby = [k for k in y.index.names if k != Label.PULSERELTIME]
    trel = y.index.get_level_values(Label.PULSERELTIME).values.astype(float)
    yvals = y.values.astype(float)

    # Assign each sample to a pulse-relative time vector group
    if by is None:
        gridkeys = np.zeros(len(y), dtype=int)
    elif isinstance(by, pd.Series):
        gridkeys = y.index.get_level_values(by.index.name).map(by).values
    else:
        gridkeys = y.index.get_level_values(by).values

    # Compute smooth pulse-relative time vector for each group, spanning its entire pulse-relative time range
    smooth_trels = {}
    for k in pd.unique(gridkeys):
        trel_k = trel[gridkeys == k]
        smooth_trels[k] = np.linspace(trel_k.min(), trel_k.max(), npts)

    # Interpolate each profile over its group's smooth pulse-relative time vector
    gkeys, yinterp, tinterp = [], [], []
    for gkey, ipos in y.groupby(gby).indices.items():
        tg = smooth_trels[gridkeys[ipos[0]]]
        x, yy = trel[ipos], yvals[ipos]
        isort = np.argsort(x)
        yi = np.interp(tg, x[isort], yy[isort], left=np.nan, right=np.nan)
        yi[get_sampling_gap_mask(tg, x, gap_factor=gap_factor)] = np.nan
        gkeys.append(gkey if isinstance(gkey, tuple) else (gkey,))
        yinterp.append(yi)
        tinterp.append(tg)

    # Assemble output series
    gkeys = np.array(gkeys, dtype=object)
    levels = [np.repeat(gkeys[:, i], npts) for i in range(len(gby))]
    index = pd.MultiIndex.from_arrays(
        [*levels, np.concatenate(tinterp)], names=[*gby, Label.PULSERELTIME])
    return pd.Series(np.concatenate(yinterp), index=index, name=y.name)


def get_segment_times(dims, dwell_time, line_period, npix, bidir=False):
    '''
    Compute acquisition time of each scan segment (i.e. group of npix consecutive pixels
    along the scan path), relative to frame onset, taken as the mean acquisition time of
    its constituent pixels.

    :param dims: 2D frame dimensions (nrows, ncols), in pixels
    :param dwell_time: pixel dwell time (s)
    :param line_period: time between the onsets of consecutive scan lines (s)
    :param npix: number of consecutive pixels per segment (npix = ncols for row segments)
    :param bidir (optional): whether raster scanning is bidirectional (defaults to False)
    :return: segment-indexed series of segment acquisition times (s), with segments
        in acquisition order (consistent with extract_fluorescence_profile(avgkey='segment'))
    '''
    tscan = get_scan_time_vector(dims, dwell_time, line_period, bidir=bidir)
    tseg = bin_along_scan_path(tscan[None], npix, bidir=bidir)[0].ravel()
    return pd.Series(tseg, index=pd.Index(np.arange(tseg.size), name=Label.SEGMENT), name=Label.TIME)


def get_row_times(dims, dwell_time, line_period):
    '''
    Compute acquisition time of each scan line, relative to frame onset, taken as the
    center of the line's active (i.e. pixel acquisition) window.

    :param dims: 2D frame dimensions (nrows, ncols), in pixels
    :param dwell_time: pixel dwell time (s)
    :param line_period: time between the onsets of consecutive scan lines (s)
    :return: segment-indexed series of line acquisition times (s), where each segment is a row
    '''
    return get_segment_times(dims, dwell_time, line_period, npix=dims[1])


def segment_to_pixel_coords(isegment, ncols, npix, bidir=False):
    '''
    Map segment indexes (in acquisition order) back to their spatial location in the frame.

    :param isegment: segment index (scalar or array)
    :param ncols: number of pixels per line
    :param npix: number of consecutive pixels per segment
    :param bidir (optional): whether raster scanning is bidirectional (defaults to False)
    :return: 3-tuple with row index, and first and last (inclusive) column indexes of
        each segment, in spatial orientation (i.e. matching stored frames)
    '''
    nseg_per_row = ncols // npix
    isegment = np.asarray(isegment)
    irow, iseg_in_row = np.divmod(isegment, nseg_per_row)
    # Column bounds in acquisition order
    colstart, colend = iseg_in_row * npix, iseg_in_row * npix + npix - 1
    # For bidirectional scanning, convert odd lines to spatial orientation
    if bidir:
        isodd = irow % 2 == 1
        colstart, colend = (
            np.where(isodd, ncols - 1 - colend, colstart),
            np.where(isodd, ncols - 1 - colstart, colend))
    return irow, colstart, colend


def get_subframe_key(index):
    '''
    Identify the intra-frame sample dimension of a fluorescence data index.

    :param index: pandas (multi-)index
    :return: name of intra-frame sample level (segment, or row for legacy row-averaged data)
    '''
    for k in [Label.SEGMENT, Label.ROW]:
        if k in index.names:
            return k
    raise ValueError(f'no intra-frame sample dimension ({Label.SEGMENT} or {Label.ROW}) found in data index')


def get_sample_times(index, fidx, fps, tsub=None, subkey=None, verbose=True):
    '''
    Compute acquisition time of each sample of an intra-frame fluorescence profile,
    relative to the onset of the stimulus frame.

    :param index: (*, frame, subkey) pandas multi-index
    :param fidx: FrameIndexer object
    :param fps: frame sampling frequency (frames per second)
    :param tsub (optional): acquisition time of intra-frame samples, relative to frame onset (s),
        as a series indexed by subkey, or an array indexed by subkey value. If None, samples are
        assumed to be uniformly distributed across the frame period, and are timed at the center
        of their acquisition window (inaccurate in the presence of line/frame flyback).
    :param subkey (optional): name of intra-frame sample level. If None, inferred from index.
    :param verbose (optional): whether to warn about uniform timing assumption (defaults to True)
    :return: array of sample times (s)
    '''
    if subkey is None:
        subkey = get_subframe_key(index)
    iframe = index.get_level_values(Label.FRAME).values
    isub = index.get_level_values(subkey).values
    if tsub is None:
        if verbose:
            logger.warning('no intra-frame time vector provided -> assuming uniform sample timing across frame')
        nsub = isub.max() + 1
        tsubvals = (isub + 0.5) / (fps * nsub)
    else:
        if not isinstance(tsub, pd.Series):
            tsub = pd.Series(np.asarray(tsub), index=pd.Index(np.arange(len(tsub)), name=subkey))
        tsubvals = tsub.reindex(isub).values
        if np.isnan(tsubvals).any():
            raise ValueError('intra-frame time vector does not cover all intra-frame indexes in data')
    return (iframe - fidx.iref) / fps + tsubvals


def interp_on_common_time(data, dt, gby, ykeys, tbounds=None, tkey=Label.TIME, margin=10e-3, gap_factor=3.):
    '''
    Interpolate time-varying profiles onto a common, uniform time grid, so they can be
    aggregated across groups with different sample timing (e.g. datasets with different scan settings).

    :param data: dataframe containing a time column and profile columns
    :param dt: time step of the common time grid (s)
    :param gby: index level(s) identifying individual profiles (e.g. [dataset, run])
    :param ykeys: column(s) to interpolate. Other columns (except time) are assumed constant
        within each profile, and their first value is kept.
    :param tbounds (optional): (tmin, tmax) time bounds of the common grid (s). If None, the whole
        data time range is used.
    :param tkey: name of time column (default: Label.TIME)
    :param margin: time margin (s) around bounds used to select samples for interpolation
    :param gap_factor (optional): grid points falling within sampling gaps of a given profile (i.e.
        intervals larger than gap_factor times its median sampling interval, e.g. line flyback periods
        when sampling several segments per line) are set to NaN instead of being linearly interpolated.
        If None, no gap masking is applied.
    :return: dataframe indexed by (*gby, time), with time values identical across profiles
    '''
    gby, ykeys = as_iterable(gby), as_iterable(ykeys)
    otherkeys = [k for k in data.columns if k not in ykeys and k != tkey]

    # Define common time grid (rounded, to ensure identical values across profiles)
    if tbounds is None:
        tbounds = (data[tkey].min(), data[tkey].max())
    tgrid = np.round(np.arange(np.ceil(tbounds[0] / dt), np.floor(tbounds[1] / dt) + 1) * dt, 9)

    # Restrict data to samples around time bounds
    data = data[data[tkey].between(tbounds[0] - margin, tbounds[1] + margin)]

    # Interpolate each profile onto common time grid
    out = {}
    for gkey, gdata in data.groupby(gby):
        tg = gdata[tkey].values
        isort = np.argsort(tg)
        df = pd.DataFrame(
            {k: np.interp(tgrid, tg[isort], gdata[k].values[isort], left=np.nan, right=np.nan) for k in ykeys},
            index=pd.Index(tgrid, name=tkey))
        df.loc[get_sampling_gap_mask(tgrid, tg, gap_factor=gap_factor), ykeys] = np.nan
        for k in otherkeys:
            df[k] = gdata[k].iloc[0]
        out[gkey] = df
    return pd.concat(out, names=gby)


def _resolve_group_param(param, gdict, pname):
    '''
    Resolve value of a (potentially group-specific) parameter for a given group.

    :param param: scalar, or series indexed by one of the grouping dimensions
    :param gdict: dictionary of {dimension: value} for the current group
    :param pname: parameter name (for error messages)
    :return: scalar parameter value for the current group
    '''
    if not isinstance(param, pd.Series):
        return param
    key = param.index.name
    if key not in gdict:
        raise ValueError(
            f'{pname} series index ("{key}") does not match any of the grouping dimensions {list(gdict.keys())}')
    return param.loc[gdict[key]]


def split_by_pulse(y, fidx, fps, dur, PRF, onset=0., DC=None, tpre=None, subkey=None, tsub=None,
                   t=None, rectify='max', verbose=True, name=None):
    '''
    Split continous fluorescence profile by pulse.

    Each sample is assigned to the pulse whose pre-onset-extended repetition interval contains it,
    i.e. sample at time t (w.r.t. stimulus onset) is assigned to pulse k if
        k * PRI - tpre <= t < (k + 1) * PRI - tpre
    such that each pulse window contains pre-pulse baseline samples (negative pulse-relative times),
    pulse-evoked samples and post-pulse recovery samples. This relies on pulses being shorter than
    the pulse repetition interval (PRI), i.e. on the last samples of each PRI being "stim-off".

    :param y: (*, frame, subkey) indexed series containing fluorescence data
    :param fidx: FrameIndexer object
    :param fps: frame sampling frequency (frames per second)
    :param dur: stimulus duration (s)
    :param PRF: stimulus PRF (Hz). Either a scalar, or a series indexed by one of the
        extra (i.e. non frame/subframe) index dimensions of y (e.g. a run-indexed PRF mapper)
    :param onset: stimulus onset w.r.t. stimulus frame onset (s). Either a scalar, a series indexed
        by one of the extra index dimensions of y, or "auto" to use dataset-specific trigger delays
    :param DC (optional): stimulus duty cycle (%). Either a scalar, or a series indexed by one of the
        extra index dimensions of y. Only used to check that pre-pulse baseline samples fall within
        the "stim-off" phase of the preceding PRI.
    :param tpre (optional): pre-pulse window duration (s) used to assign baseline samples to each pulse.
        Either a scalar, or a series indexed by one of the extra index dimensions of y. If None,
        it is set to the maximal interval between consecutive samples (including line/frame flyback),
        which guarantees at least one pre-pulse baseline sample per pulse.
    :param subkey (optional): name of index level identifying intra-frame samples. If None, 
        inferred from data index (segment, or row for legacy row-averaged data)
    :param tsub (optional): acquisition time of intra-frame samples, relative to frame onset (s),
        as a series indexed by subkey, or an array indexed by subkey value (see get_segment_times).
        If None, samples are assumed to be uniformly distributed across the frame period
        (inaccurate in the presence of line/frame flyback).
    :param t (optional): pre-computed sample times w.r.t. stimulus frame onset (s), as an array or
        series of the same length and order as y (e.g. a time column of the same dataframe). If provided,
        overrides the computation of sample times from the index (fidx, fps, tsub). Useful when sample
        timing differs across extra index dimensions (e.g. datasets with different scan settings).
    :param rectify (optional): how to reference each pulse profile. One of:
        - 'max' (default): subtract the maximum value within the pulse window. Robust to slow drifts,
            but biased by noise: the expected maximum of noisy samples grows with noise amplitude,
            which shifts profiles of noisy signals downward (e.g. small segments at high sampling rate).
        - 'baseline': subtract the median of pre-pulse samples (negative pulse-relative times).
            Unbiased w.r.t. noise, but relies on few samples per pulse (variance averages out across
            pulses). Pulses without valid pre-pulse samples become NaN.
        - None: no rectification
    :param verbose: whether to log process (default to True, unless in recursive call)
    :param name (optional): name to give to procesed fluorescence data. If None, the original name is used
    :return: (*, pulse, pulse-relative time) indexed series of rectified fluorescence data,
        with negative pulse-relative times corresponding to pre-pulse baseline samples
    '''
    # Check rectification mode
    if rectify not in ('max', 'baseline', None):
        raise ValueError(f'invalid rectification mode: "{rectify}" (must be "max", "baseline" or None)')

    # Check that data contains frame and intra-frame sample indexes
    if subkey is None:
        subkey = get_subframe_key(y.index)
    idxdims = list(y.index.names)
    for k in [Label.FRAME, subkey]:
        if k not in idxdims:
            raise ValueError(f'"{k}" dimension not found in data index')

    # If data contains extra dims, call function recursively for each extra dims group
    extradims = [k for k in idxdims if k not in [Label.FRAME, subkey]]
    if extradims:
        logger.info(f'splitting fluorescence signal by pulse across {extradims} combinations')
        name = y.name if name is None else name
        if t is not None:
            t = np.asarray(t, dtype=float)
            if t.size != y.size:
                raise ValueError(f'time vector size ({t.size}) does not match data size ({y.size})')
        elif tsub is None:
            logger.warning('no intra-frame time vector provided -> assuming uniform sample timing across frame')

        # Split each group (using positional indexes to slice time vector consistently)
        yout = {}
        for gkey, ipos in y.groupby(extradims).indices.items():
            gdict = dict(zip(extradims, gkey if isinstance(gkey, tuple) else (gkey,)))
            if isinstance(onset, str) and onset == 'auto':
                if Label.DATASET not in gdict:
                    raise ValueError('automatic onset extraction only works on dataset-indexed inputs')
                gonset = DATASET_STIM_TRIG_DELAY.get(gdict[Label.DATASET], DEFAULT_STIM_TRIG_DELAY)
            else:
                gonset = _resolve_group_param(onset, gdict, 'onset')
            yout[gkey] = split_by_pulse(
                y.iloc[ipos].droplevel(extradims), fidx, fps, dur,
                _resolve_group_param(PRF, gdict, 'PRF'),
                onset=gonset,
                DC=_resolve_group_param(DC, gdict, 'DC'),
                tpre=_resolve_group_param(tpre, gdict, 'tpre'),
                subkey=subkey, tsub=tsub, t=t[ipos] if t is not None else None,
                rectify=rectify, verbose=False, name=name)
        yout = pd.concat(yout, names=extradims)
        _check_samples_per_pulse(yout)
        return yout

    # Check that parameters are scalars at this stage
    for k, v in {'PRF': PRF, 'onset': onset, 'DC': DC, 'tpre': tpre}.items():
        if isinstance(v, (pd.Series, str)):
            raise ValueError(f'{k} must be resolved to a scalar for single-group inputs')

    # Compute sample times relative to stimulus onset
    if t is None:
        t = get_sample_times(y.index, fidx, fps, tsub=tsub, subkey=subkey, verbose=verbose)
    tstim = np.asarray(t, dtype=float) - onset
    if tstim.size != y.size:
        raise ValueError(f'time vector size ({tstim.size}) does not match data size ({y.size})')

    # If not provided, set pre-pulse window to mean interval between consecutive samples
    # around the stimulus window (including any line/frame flyback periods), which should guarantee
    # at least one sample in the pre-pulse window of every pulse
    T = 1 / PRF  # pulse repetition interval (s)
    if tpre is None:
        tsorted = np.unique(tstim[(tstim >= -T) & (tstim < dur)])
        if tsorted.size < 2:
            raise ValueError('not enough samples around stimulus window to define pre-pulse window')
        tpre = np.diff(tsorted).mean()
    if tpre >= T:
        raise ValueError(
            f'pre-pulse window ({tpre * 1e3:.3f} ms) must be shorter than pulse repetition interval ({T * 1e3:.3f} ms)')

    # If duty cycle provided, check that pre-pulse window falls within stim-off phase of preceding PRI
    if DC is not None:
        toff = (1 - DC * 1e-2) * T  # stim-off duration within PRI (s)
        if tpre > toff:
            logger.warning(
                f'pre-pulse window ({tpre * 1e3:.3f} ms) exceeds stim-off phase of PRI ({toff * 1e3:.3f} ms) '
                f'at PRF = {PRF:.0f} Hz and DC = {DC:.0f}% -> some baseline samples may overlap with preceding pulse')

    # Extract profile during stim window, extended backward by the pre-pulse window
    tbounds = np.array([-tpre, dur - tpre])
    if verbose:
        logger.info(
            f'extracting profile within [{onset + tbounds[0]:.4f} - {onset + tbounds[1]:.4f}] s window '
            f'(stimulus window shifted by {tpre * 1e3:.3f} ms pre-pulse window)')
    isstim = (tstim >= tbounds[0]) & (tstim < tbounds[1])
    if not isstim.any():
        raise ValueError('no samples found within stimulus window')
    tall, yall = tstim, y.values.astype(float)  # (full profile, used for baseline extraction)
    tstim = tstim[isstim]

    # Compute pulse index, and relative time w.r.t pulse onset (negative for pre-pulse baseline samples)
    if verbose:
        logger.info('computing pulse index and relative time w.r.t pulse onset')
    ipulse = np.floor((tstim + tpre) / T).astype(int)
    y = pd.Series(
        y.values[isstim],
        index=pd.MultiIndex.from_arrays(
            [ipulse, (tstim - ipulse * T) * 1e3],  # ms
            names=[Label.PULSE, Label.PULSERELTIME]),
        name=y.name if name is None else name
    ).sort_index()

    # Rectify within-pulse profiles
    if rectify == 'max':
        if verbose:
            logger.info('max-rectifying pulse profiles')
        y = y.groupby(Label.PULSE).transform(lambda x: x - x.max())
    elif rectify == 'baseline':
        if verbose:
            logger.info('baseline-rectifying pulse profiles (w.r.t. pre-pulse samples)')
        # Sort valid samples of full profile by time
        isvalid = ~np.isnan(yall)
        isort = np.argsort(tall[isvalid])
        ts, ys = tall[isvalid][isort], yall[isvalid][isort]
        # Maximal look-back for fallback baseline sample: stim-off phase of PRI (if DC provided), or PRI
        tlookback = toff if DC is not None else T
        # For each pulse, compute baseline as median of valid samples within pre-pulse window,
        # or (if none) as the last valid sample preceding pulse onset within look-back window
        # (pre-pulse window being as short as 1 sampling interval, it can miss samples)
        ybase = {}
        for k in np.unique(ipulse):
            tk = k * T
            i0, i1 = np.searchsorted(ts, [tk - tpre, tk], side='left')
            if i1 > i0:
                ybase[k] = np.median(ys[i0:i1])
            elif i1 > 0 and ts[i1 - 1] >= tk - tlookback:
                ybase[k] = ys[i1 - 1]
            else:
                ybase[k] = np.nan
        nmissing = int(np.isnan(list(ybase.values())).sum())
        if nmissing > 0:
            (logger.warning if verbose else logger.debug)(
                f'no valid baseline sample for {nmissing}/{len(ybase)} pulses -> setting them to NaN')
        y = y - y.index.get_level_values(Label.PULSE).map(ybase).values

    # Check temporal sampling of pulses
    if verbose:
        _check_samples_per_pulse(y)

    # Return series
    return y


def _check_samples_per_pulse(y, nmin=3):
    '''
    Warn if pulse-split profile contains too few samples per pulse to resolve within-pulse dynamics

    :param y: (*, pulse, pulse-relative time) indexed series
    :param nmin: minimum number of samples per pulse
    '''
    gby = [k for k in y.index.names if k != Label.PULSERELTIME]
    nperpulse = y.groupby(gby).size()
    if Label.RUN in gby:
        nperpulse = nperpulse.groupby(Label.RUN).median()
    else:
        nperpulse = pd.Series([nperpulse.median()])
    if (nperpulse < nmin).any():
        details = '' if Label.RUN not in gby else f' (runs {nperpulse.index[nperpulse < nmin].tolist()})'
        logger.warning(
            f'median number of samples per pulse below {nmin}{details} -> '
            'insufficient temporal resolution to resolve within-pulse dynamics')


def get_onoff_times(dur, PRF, DC, onset=0):
    '''
    Get on and off time in a pulse train

    :param dur: total duration of the pulse train (s)
    :param PRF: pulse repetition frequency (Hz)
    :param DC: duty cycle (%)
    :param onset: onset time of the pulse train (s). Defaults to 0.
    :return: 2D array of ON and OFF time on and time off vectors (s)
    '''
    if DC == 0.:
        return None
    npulses = int(np.round(dur * PRF))  # number of pulses in the burst
    ton = np.arange(npulses) / PRF + onset  # pulse onset times
    toff = ton + (DC * 1e-2) / PRF  # pulse offset times
    return np.array([ton, toff]).T


def get_stim_envelope(tvec, tpulses):
    '''
    Construct stimulus envelope vector
    
    :param tvec: time vector (s)
    :param tpulses: matrix of pulse onsets and onsets (s) 
    :return: binary stimulus vector sampled at the input time vector. 
    '''
    y = np.zeros(tvec.size)
    if tpulses is not None:
        for ton, toff in tpulses:
            y[np.logical_and(tvec >= ton, tvec <= toff)] = 1
    return y


def get_scan_time_vector(dims, dwell_time, line_period, frame_period=None, nframes=None, bidir=False, centered=True, rtol=1e-9):
    '''
    Compute acquisition time of each pixel in a raster-scanned frame (or stack of frames),
    accounting for line and frame flyback periods during which no pixels are acquired.

    Pixel times are computed as:
        t = iframe * frame_period + irow * line_period + icol_scan * dwell_time
    where icol_scan is the column index in acquisition order (i.e. reversed on odd lines
    for bidirectional scanning). Each line is assumed to start acquiring at the onset of its
    line period, with any remaining time (line_period - ncols * dwell_time) spent in flyback
    (unidirectional) or turnaround (bidirectional).

    .. note:: constant pixel dwell time is assumed, which holds for galvo-galvo scanning but
        not for resonant scanning, where the sinusoidal mirror velocity yields non-uniform
        pixel timing across the line.

    :param dims: 2D frame dimensions (nrows, ncols), in pixels
    :param dwell_time: pixel dwell time (s)
    :param line_period: time between the onsets of consecutive scan lines (s)
    :param frame_period (optional): time between the onsets of consecutive frames (s).
        Required only if nframes is provided.
    :param nframes (optional): number of frames. If provided, a 3D (nframes, nrows, ncols)
        array is returned. Otherwise, a 2D (nrows, ncols) array of times relative to frame onset is returned.
    :param bidir (optional): whether raster scanning is bidirectional (odd lines acquired
        right-to-left) or unidirectional (all lines acquired left-to-right). Defaults to False.
    :param centered (optional): whether to return the time at the center of each pixel's dwell
        window (True, default) or at its onset (False)
    :param rtol: relative tolerance for timing parameters check
    :return: array of pixel acquisition times (s), in spatial orientation (i.e. matching stored frames)
    '''
    # Unpack frame dimensions
    nrows, ncols = dims

    # Check consistency of timing parameters (with small relative tolerance for floating point errors)
    if ncols * dwell_time > line_period * (1 + rtol):
        raise ValueError(
            f'line acquisition time ({ncols} pixels x {dwell_time * 1e6:.2f} us = {ncols * dwell_time * 1e3:.3f} ms) '
            f'exceeds line period ({line_period * 1e3:.3f} ms)')
    if frame_period is not None and nrows * line_period > frame_period * (1 + rtol):
        raise ValueError(
            f'frame acquisition time ({nrows} lines x {line_period * 1e3:.3f} ms = {nrows * line_period * 1e3:.2f} ms) '
            f'exceeds frame period ({frame_period * 1e3:.2f} ms)')

    # Compute pixel column indexes in acquisition order
    icol = np.tile(np.arange(ncols), (nrows, 1))
    if bidir:
        icol[1::2] = icol[1::2, ::-1]

    # Compute pixel times relative to frame onset
    tframe = np.arange(nrows)[:, None] * line_period + (icol + (0.5 if centered else 0.)) * dwell_time

    # If no frame number specified, return single-frame times
    if nframes is None:
        return tframe

    # Otherwise, add frame onset offsets and return stack-level times
    if frame_period is None:
        raise ValueError('frame period must be provided to compute multi-frame time vector')
    return np.arange(nframes)[:, None, None] * frame_period + tframe[None]


def get_stim_mask(dims, fps, tpulses, bidir=False, dwell_time=None, line_period=None):
    '''
    Construct mask of "stim-on" pixels on stimulus frame

    :param dims: 2D dimensions of the frame (in pixels)
    :param fps: frame sampling frequency (Hz)
    :param tpulses: list of onset and offset times for each pulse (s, relative to frame onset)
    :param bidir (optional): whether raster scanning is bidirectional (e.g. resonant-galvo),
        in which case odd lines are acquired right-to-left. Otherwise (e.g. galvo-galvo),
        all lines are acquired left-to-right (defaults to False)
    :param dwell_time (optional): pixel dwell time (s)
    :param line_period (optional): time between the onsets of consecutive scan lines (s)
    :return mask: 2D numpy array, in spatial orientation (i.e. matching stored frames)

    .. note:: if dwell_time and line_period are not both provided, pixels are assumed to be
        uniformly distributed across the frame period (i.e. without line and frame flyback),
        which can misplace pixel times by up to ~1 line period.
    '''
    nrows, ncols = dims
    # If scan timing parameters not provided, assume uniform pixel distribution across frame period
    if dwell_time is None or line_period is None:
        logger.warning(
            'pixel dwell time and/or line period not provided -> assuming uniform pixel timing across frame')
        dwell_time = 1 / (fps * nrows * ncols)
        line_period = ncols * dwell_time
    # Compute pixel acquisition times relative to frame onset
    tscan = get_scan_time_vector(dims, dwell_time, line_period, frame_period=1 / fps, bidir=bidir)
    # Populate mask for each pulse, and reshape to frame dimensions
    return get_stim_envelope(tscan.ravel(), tpulses).reshape(dims)


def frame_to_dataframe(y):
    ''' Format a 2D numpy frame array as a pandas dataframe '''
    df = pd.DataFrame(y)
    df.columns.name = Label.COL
    df.index.name = Label.ROW
    return df


def separate_runs(data, nruns):
    '''
    Split fluorescence dataframe into separate runs.

    :param df: multi-index dataframe with 2D (ROI, frame) index
    :param nruns: number of runs
    :return: multi-index dataframe with 3D (ROI, run, frame) index
    '''
    # Check that data was not already split by run
    if Label.RUN in data.index.names:
        logger.warning('data already split by run -> ignoring')
        return data
    logger.info(f'splitting fluorescence data into {nruns} separate runs...')
    # Get dimensions of dataframe index 
    nROIs, nframes_per_ROI = [len(data.index.unique(level=k)) for k in data.index.names]
    # Make sure that #frames / ROI is an integer multiple of #frames / run 
    if nframes_per_ROI % nruns != 0:
        raise ValueError(f'specified number of runs {nruns} incompatible with number of frames per ROI ({nframes_per_ROI})')
    # Add run indexes as an extra column
    iruns = np.arange(nruns)
    nframes_per_run = nframes_per_ROI // nruns
    data[Label.RUN] = np.repeat(np.tile(iruns, (nROIs, 1)), nframes_per_run)
    # Re-arrange frame indexes on a per-run basis
    iframes_per_run = np.arange(nframes_per_run)
    iframes_per_run_ext = np.tile(iframes_per_run, (nROIs * nruns, 1)).flatten()
    # Re-generate data index with new "run" level
    data = data.droplevel(Label.FRAME)
    data = data.set_index(Label.RUN, append=True)
    data[Label.FRAME] = iframes_per_run_ext
    data = data.set_index(Label.FRAME, append=True)
    # Return data
    return data
    

def separate_trials(data, ntrials):
    '''
    Split fluorescence dataframe into separate trials.

    :param data: multi-index dataframe with 3D (ROI, run, frame) index
    :param ntrials: number of trials
    :return: multi-index dataframe with 4D (ROI, run, trial, frame) index
    '''
    # Check that data was already split by run but not yet by trial
    if Label.RUN not in data.index.names:
        raise ValueError(f'attempting to split by {Label.TRIAL} but dataset missing {Label.RUN} information')
    if Label.TRIAL in data.index.names:
        logger.warning(f'data already split by {Label.TRIAL} -> ignoring')
        return data
    logger.info(f'splitting fluorescence data into {ntrials} separate trials...')
    # Get dimensions of dataframe index
    nROIs, nruns, nframes_per_run = [len(data.index.unique(level=k)) for k in data.index.names]
    # Make sure that #frames / run is an integer multiple of #frames / trial
    if nframes_per_run % ntrials != 0:
        raise ValueError(f'specified number of trials {ntrials} incompatible with number of frames per run ({nframes_per_run})')
    # Add trial indexes as an extra column
    itrials = np.arange(ntrials)
    nframes_per_trial = nframes_per_run // ntrials
    itrials_ext = np.repeat(np.tile(itrials, (nROIs * nruns, 1)), nframes_per_trial)
    data[Label.TRIAL] = itrials_ext
    # Re-arrange frame indexes on a per-trial basis
    iframes_per_trial = np.arange(nframes_per_trial)
    iframes_per_trial_ext = np.tile(iframes_per_trial, (nROIs * nruns * ntrials, 1)).flatten()
    # Re-generate data index with new "trial" level 
    data = data.droplevel(Label.FRAME)
    data = data.set_index(Label.TRIAL, append=True)
    data[Label.FRAME] = iframes_per_trial_ext
    data = data.set_index(Label.FRAME, append=True) 
    # Return data
    return data


def get_window_size(wlen, fps):
    ''' Compute window size (in number of frames) from window length (in s) and fps. '''
    # Convert seconds to number of frames
    w = int(np.round(wlen * fps))
    # Adjust to odd number if needed
    if w % 2 == 0:
        w += 1
    return w


def robust_linreg(y, x=None, norm='HuberT', add_cst=True):
    '''
    Perform linear regression on 2 signals
    
    :param y: output signal
    :param x (optional): input signal
    :param norm (default: HuberT): name of the norm used to compute the linear regression
    :param add_cst (default: True): whether to consider an additional constant in the
        linear regression model 
    :return: fitted regression parameter(s)
    '''
    if x is None:
        x = np.arange(y.size)
    if add_cst:
        x = sm.add_constant(x)
    norm = getattr(sm.robust.norms, norm)()
    model = sm.RLM(y, x, M=norm)
    fit = model.fit()
    params = fit.params
    if not add_cst:
        return [0, params[0]]
    else:
        return params
    

def force_positive_Fc(costfunc):
    '''
    Wrapper around cost function that forces positivity of the corrected fluorescence trace
    by heavily penalizing the presence of negative samples
    
    :param costfunc: cost functiopn object
    :return: modified cost function object with enforced non-negativity constraint
    '''
    @wraps(costfunc)
    def wrapper(F_ROI, F_NEU, alpha):
        cost = costfunc(F_ROI, F_NEU, alpha)
        Fc = F_ROI - alpha * F_NEU
        if Fc.min() < 0:
            cost += 1e10
        return cost
    return wrapper


def maximize_skewness(F_ROI, F_NEU, alpha):
    '''
    Maximize skewness of corrected fluorescence profile
    
    :param F_ROI: ROI fluorescence profile (1D array)
    :param F_NEU: associated neuropil fluorescence profile (1D array)
    :param alpha: candidate neuropil subtraction factor (scalar)
    :return: associated cost (scalar)
    '''
    # Compute corrected fluorescence signal
    Fc = F_ROI - alpha * F_NEU
    # Maximize skewness by penalizing negative skewness values
    return -skew(Fc)


def center_around(alpha_ref):
    '''
    Create a cost function that minimizes deviations of alpha from a reference value

    :param alpha_ref: reference alpha value
    :return: cost function object
    '''
    def costfunc(a, b, alpha):
        # Attract alpha towards reference value by penalizing absolute distance from default 
        return np.abs(alpha - alpha_ref)
    costfunc.__name__ = f'center_around({alpha_ref})'
    return costfunc


def optimize_alpha(data, costfunc, bounds=(0, 1)):
    '''
    Compute optimal neuropil subtraction coefficient that minimizes a specific cost function 

    :param data: fluorescence timeseries dataframe
    :param costfunc: cost function object
    :param bounds (default: (0, 1)): bondary values for neuropil subtraction coefficient
    :return: optimal neuropil subtraction coefficient value
    '''
    # Generate vector of alphas
    alphas = np.linspace(*bounds, 100)
    # Extract fluorescence profiles as 2D arrays
    F_ROI = data[Label.F_ROI].values
    F_NEU = data[Label.F_NEU].values
    # Compute cost for each alpha
    costs = np.array([costfunc(F_ROI, F_NEU, alpha) for alpha in alphas])
    # Return alpha corresponding to minimum cost
    return alphas[np.argmin(costs)]


def quantile_filter(x, w, q):
    '''
    Apply a quantile detection filter on signal
    
    :param x: input signal
    :param w: window size (number of samples)
    :param q: quantile value
    :return: filtered signal
    '''
    return apply_rolling_window(x, w, func=lambda xx: xx.quantile(q))


def skew_to_quantile(s, qthr=0.05, sigma=1.):
    ''' Function mapping a distribution skewness value to a baseline extraction quantile '''
    return sigmoid(-s, sigma=sigma, A=1 - 2 * qthr, y0=qthr)


def get_quantile_baseline_func(fs, wquantile, q=None, wsmooth=None):
    '''
    Construct a quantile-based baseline computation function
    
    :param fs: sampling rate of the signal (in fps)
    :param wquantile: window length of the quantile filter (in s)
    :param q (optional): quantile value used for the quantile filter 
    :param wsmooth (optional): width of smoothing Gaussian filter (in seconds)
    :return: baseline function object
    '''
    if q is not None:
        # Define quantile description string
        qstr = f'{q * 1e2:.0f}{get_integer_suffix(q * 1e2)} percentile'
    else:
        qstr = 'adaptive percentile'

    # If window length not given, return constant baseline computation function
    if wquantile is None:
        logger.info(f'defining baseline function as {qstr} of signal')
        return lambda s: s.quantile(q)

    # Otherwise, define quantile filter computation function
    else:
        wquantile_len = get_window_size(wquantile, fs)
        bstr = f'{wquantile:.1f}s ({wquantile_len} frames) long {qstr} filter'
        if wsmooth:
            wsmooth_len = get_window_size(wsmooth, fs)
            bstr = [bstr] + [f'{wsmooth:.1f}s ({wsmooth_len} frames) long gaussian filter']
            bstr = f'successive application of:\n{itemize(bstr)}'    
        logger.info(f'defining baseline function as {bstr}')

        # Define baseline extraction function per run
        def bfunc_per_run(y, q_):
            y = quantile_filter(y.values, wquantile_len, q_)
            if wsmooth is not None:
                y = gaussian_filter1d(y, wsmooth_len)
            return y
        
        # Define baseline extraction function per ROI
        def bfunc_per_ROI(s):
            if q is None:
                q_ = skew_to_quantile(skew(s))
            else:
                q_ = q
            return s.groupby(Label.RUN).transform(lambda ss: bfunc_per_run(ss, q_))
        
        return bfunc_per_ROI


def maximin(y, w):
    '''
    Apply maximin function to signal with specific window size
    
    :param y: 1D signal
    :param w: window size (number of samples)
    :return: maximin-filtered signal
    '''
    return maximum_filter1d(minimum_filter1d(y, w), w)


def get_maximin_baseline_func(fs, wmaximin, wsmooth=None):
    ''' 
    Construct a maximin baseline function

    :param fs: sampling rate (Hz)
    :param wmaximin: window size for maximum and minimum filters (in seconds)
    :param wsmooth (optional): width of smoothing Gaussian filter (in seconds)
    :return: baseline function object
    '''
    s = []
    if wsmooth is not None:
        wsmooth_len = get_window_size(wsmooth, fs)
        s.append(f'{wsmooth:.1f}s ({wsmooth_len} frames) long gaussian filter')
    wmaximin_len = get_window_size(wmaximin, fs)
    s += [
        f'{wmaximin:.1f}s ({wmaximin_len} frames) long mininum filter',
        f'{wmaximin:.1f}s ({wmaximin_len} frames) long maximum filter'
    ]
    logger.info(f'defining baseline extraction function as successive application of:\n{itemize(s)}')
    # Define baseline extraction function
    def bfunc(y):
        if wsmooth is not None:
            y = gaussian_filter1d(y, wsmooth_len)
        y = maximin(y, wmaximin_len)
        return y
    # Return baseline extraction function
    return pandas_proof(bfunc)


def get_butter_filter_func(fs, fc, order=2, kind='pass', verbose=True, pdproof=True):
    '''
    Construct zero-phase filter func
    
    :param fs: sampling frequency (Hz)
    :param fc: tuple of cutoff frequencies (Hz)
    :param order: filter order
    :param kind: filter type ("pass" or "stop")
    :param verbose: whether to log process
    :param pdproof: whether to make filter function pandas-proof
    :return: 
        - Second-order sections representation of the IIR filter.
        - (pandas-proof or regular) filter function
    '''
    # Check validity of inputs
    all_kinds = ('pass', 'stop')
    if kind not in all_kinds:
        raise ValueError(f'invalid filter kind: "{kind}" (options are {all_kinds})')
    fc = np.asarray(fc)
    if fc.size != 2:
        raise ValueError(f'invalid cutoff frequencies: {fc} (you must provide a pair of values)')
    if any(fc != np.sort(fc)):
        raise ValueError('cutoff frequencies must be provided in ascending order')
    if fc[0] < 0:
        raise ValueError(f'invalid cutoff frequency: {fc[0]} (must be positive)')
    if fc[0] == 0. and fc[1] >= fs:
        raise ValueError(f'invalid cutoff frequencies: {fc} (no filtering needed)')
    # Determine filter range (low, high or band)
    brange = 'band'
    if fc[0] == 0.:
        brange = 'low'
        fc = fc[1]
    elif fc[1] >= fs:
        brange = 'high'
        fc = fc[0]
    if kind == 'stop' and brange != 'band':
        raise ValueError(f'cannot design "{brange}{kind}" filter') 
    btype = f'{brange}{kind}'
    # Log process
    fc_str = ' - '.join([f'{x:.3f} Hz' for x in as_iterable(fc)])
    if verbose:
        logger.info(f'defining order {order} {btype} BW filter with fc = {fc_str}')
    # Determine Nyquist frequency
    nyq = fs / 2
    # Calculate Butterworth filter second-order sections
    sos = butter(order, np.asarray(fc) / nyq, btype=btype, output='sos')
    # Define filter function
    def myfiltfunc(y):
        return sosfiltfilt(sos, y)
    # If requested, make pandas proof
    if pdproof:
        myfiltfunc = pandas_proof(myfiltfunc)
    # Return butter output and filter function
    return sos, myfiltfunc


def compute_baseline(data, bfunc):
    '''
    Compute the baseline of a signal.

    :param data: multi-indexed Series object contaning the signal of interest
    :param bfunc: baseline function
    :return: fluorescence baseline series
    '''
    # Group data by ROI and run, and apply sliding window on F to compute baseline fluorescence
    groupkeys = [Label.ROI, Label.RUN]
    nconds = np.prod([len(data.index.unique(level=k)) for k in groupkeys])
    # Apply function to each ROI & run, and log progress
    with tqdm(total=nconds - 1, position=0, leave=True) as pbar:
        baselines = data.groupby(groupkeys).transform(pbar_update(nan_proof(bfunc), pbar))
    return baselines


def find_response_peak(s, n_neighbors=0, full_output=False, **kwargs):
    '''
    Find the response peak (if any) of a signal
    
    :param s: pandas Series (or numpy array) containing the signal
    :param n_neighbors: number of neighboring elements to include on each side
        to compute average value around the peak
    :param full_output: whether to return a full dictionary of peak properties
    '''
    # If series input, convert to array and extract index
    idx = None
    if isinstance(s, pd.Series):
        idx = s.index
        s = s.values
    
    # Find peaks
    ipeaks, props = find_peaks(s, **kwargs)

    # If no peak detected, set both peak value and index to NaN
    if ipeaks.size == 0: 
        ipeak, ypeak = np.nan, np.nan
    
    # Otherwise
    else:
        # Get index of max amplitude peak within the array
        imax = np.argmax(s[ipeaks])
        ipeak = ipeaks[imax]
        # Make sure it's not at the signal boundary
        if ipeak == 0 or ipeak == s.size - 1:
            raise ValueError(f'max peak found at signal boundary (index {ipeak})')
        # Compute average value of peak and its neighbors
        ypeak = np.mean(s[ipeak - n_neighbors:ipeak + n_neighbors + 1])
        # Select properties for that peak
        props = {k: v[imax] for k, v in props.items()}
        # If input was series, convert index to series index
        if idx is not None:
            ipeak = idx[ipeak]
            for k, v in props.items():
                if k.startswith('left') or k.startswith('right'):
                    if isinstance(v, int):
                        props[k] = idx[v]
                    else:
                        props[k] = np.interp(v, np.arange(len(idx)), idx)

    props['index'] = ipeak
    props['value'] = ypeak

    # If requested, return full output
    if full_output:
        return props
    
    # Otherwise, return only peak value
    else:
        return ypeak


def convert_peak_props(props, fs, ioffset=0):
    '''
    Convert peak properties from frames to seconds
    
    :param props: dictionary of peak properties
    :param fs: sampling frequency (Hz)
    :param ioffset (optional): index offset to apply to peak index metrics
    :return: dictionary of peak properties with time units
    '''
    props = props.copy()
    for k, v in props.items():
        if k.startswith(('left', 'right', 'index', 'widths')):
            if k != 'widths':
                v -= ioffset
            props[k] = v / fs
    return props


def find_max(s, n_neighbors=0):
    x = s.values
    if n_neighbors > 0:
        w = 2 * n_neighbors + 1
        x = np.convolve(x, np.ones(w), 'valid') / w
    return x.max()


def get_baseline_subtracted_dataset_traces(data, ykey, cond, fidx):
    ''' 
    Compute baseline-subtracted average trace for each dataset (rows: datasets, columns: frames)
    
    :param data: DataFrame containing the data to process
    :param ykey: str, the column name of the variable to extract
    :param cond: boolean Series, condition to filter the data
    :param fidx: FrameIndex object, used to identify pre-stimulus frames for baseline computation
    :return: DataFrame, the baseline-subtracted average trace for each dataset
    '''
    # Compute average ykey trace for each dataset over subset of conditions defined by cond
    traces = (
        data.loc[cond, ykey]
        .groupby([Label.DATASET, Label.FRAME])
        .mean()
        .unstack(Label.FRAME)
    )

    # Compute baseline (mean of pre-stimulus window) for each dataset
    baselines = traces[fidx.get_window_idxs('pre')].mean(axis=1)

    # Subtract baseline from each dataset's trace, and return
    return traces.sub(baselines, axis=0)


def get_timing_features(traces, fidx, fps):
    ''' 
    Extract timing features of the dataset-averaged trace
    
    :param traces: baseline-subtracted average traces per dataset
    :param fidx: frame index object
    :param fps: sampling frequency (frames per second)
    :return: dictionary of timing features
    '''
    # Compute average trace across datasets
    y = traces.mean(axis=0)
    
    # Extract response window trace
    win_iframes = fidx.get_window_idxs('post')
    ywin = y.loc[win_iframes]
    
    # Find peak of response window
    ipeak = ywin.idxmax()
    tpeak = fidx.index_to_time(ipeak, 1 / fps)
    ypeak = ywin.loc[ipeak]
    
    # Half-max rise time: first crossing of 50% of peak after stim frame, linearly interpolated
    t50 = np.nan
    if ypeak > 0:
        ypost = y.loc[fidx.iref:ipeak]
        iabove = np.where(ypost.values >= 0.5 * ypeak)[0]
        if iabove.size > 0 and iabove[0] > 0:
            k = iabove[0]
            y0, y1 = ypost.values[k - 1], ypost.values[k]
            i50 = ypost.index[k - 1] + (0.5 * ypeak - y0) / (y1 - y0)
            t50 = fidx.index_to_time(i50, 1 / fps)

    # Compute early response (i.e. trace value at frame following stim frame)
    early = y.loc[fidx.iref + 1]

    # Compute mean of response window
    wmean = ywin.mean()

    return {
        'tpeak (s)': tpeak,
        't50 (s)': t50,
        'early (frame +1)': early,
        'window mean': wmean,
        'window peak': ypeak,
        'early / window mean': early / wmean,
        'early / window peak': early / ypeak,
    }


def is_bounded(x, lb, ub):
    '''
    Determine if vector lies within an interval
    
    :param x: vector (array or series)
    :param lb: interval lower bound
    :param ub: interval upper bound
    :return: boolean stating whether vector lies within the interval (True) or not (False)
    '''
    if x.min() < lb:
        return False
    if x.max() > ub:
        return False
    return True


def compute_displacement_velocity(ops, mux, um_per_pixel, fps, isubs=None, full_output=False):
    '''
    Compute displacement velocity profiles frrom registration offsets
    
    :param ops: suite2p output options dictionary
    :param mux: (run, trial, frame) multi-index object
    :param um_per_pixel: spatial resolution of the images
    :param fps: sampling frequency (in frames/second)
    :param isubs (optional): indices of frames that have been substituted by 
        by their preceding frames
    :param full_output (default: False): whether to return the entire dataframe of intermediate
        metrics or simply the resulting displacement velocity series 
    :return: Series of displacement velocity profiles
    '''
    logger.info('computing diplacement velocity over time from registration offsets...')
    # Gather pixel offsets from reference frame
    df = pd.DataFrame({f'{k[0]} (pixels)': ops[k] for k in ['xoff', 'yoff']}, index=mux)
    # Add mean of sub-block offsets if present
    if 'xoff1' in ops:
        df[Label.X_PX] += ops['xoff1'].mean(axis=1)
        df[Label.Y_PX] += ops['yoff1'].mean(axis=1)
    # Compute Euclidean distance from reference frame (in pixels)
    df[Label.DISTANCE_PX] = np.sqrt(df[Label.X_PX]**2 + df[Label.Y_PX]**2)
    # Translate distance from pixels to microns
    df[Label.DISTANCE_UM] = df[Label.DISTANCE_PX] * um_per_pixel
    # Compute absolute displacement velocity (in um/frame) for each run independently
    df[Label.SPEED_UM_FRAME] = df[Label.DISTANCE_UM].groupby(Label.RUN).diff().abs()
    # Frames substitution (if applied) can create consecutive identical frames, resulting
    # in zero (or very low) displacement velocity artifacts at specific indexes. In this case, we
    # also substitute displacement velocity at these indexes by values at the preceding indexes.
    if isubs is not None:
        logger.info(
            f'correcting displacement velocity at indices {isubs} to compensate '
            'for frames substitution...')
        # Set substituted frames velocities to NaN
        df.loc[pd.IndexSlice[:, :, isubs], Label.SPEED_UM_FRAME] = np.nan
        # Interpolate stimulus frames velocities using forward fill method
        df = df.fillna(method='ffill')
        # Reset first velocity value of each run to NaN
        df.loc[pd.IndexSlice[:, 0, 0], Label.SPEED_UM_FRAME] = np.nan
    # Translate displacement velocity to um/s
    df[Label.SPEED_UM_S] = df[Label.SPEED_UM_FRAME] * fps
    # Return
    if full_output:
        return df
    else:
        return df[Label.SPEED_UM_S]


def apply_in_window(data, wslice, ykey=None, aggfunc='mean', weights=None, verbose=True, log_completion_rate=False):
    '''
    Apply function to a given signal within a specific observation window
    
    :param data: multi-indexed fluorescence timeseries series/dataframe
    :param ykey: name of the column containing the signal of interest
    :param wslice: slice object (or index) representing the indexes of the window
    :param aggfunc: aggregation function (name or callable)
    :param weights (optional): weights to apply to the samples prior to aggregation
    '''
    # If dataframe input, extract column containing signal of interest
    if isinstance(data, pd.DataFrame):
        if ykey is None:
            raise ValueError('ykey must be specified for dataframe input')
        data = data[ykey]

    # Extract non-frame index levels in input series
    idxlevels = [k for k in data.index.names if k != Label.FRAME]

    # If window slice is an integer, convert to slice object
    if isinstance(wslice, (int, np.int64)):
        wslice = slice(wslice, wslice + 1)
    
    # Compute slice length
    wlen = wslice.stop - wslice.start + 1
    
    # If weights vector provided
    if weights is not None:
        weights = np.asarray(weights)
        # Make sure it is of the same length as the slice
        if len(weights) != wlen:
            raise ValueError(f'weights vector length ({len(weights)}) must match slice length ({wlen})')

        # Make sure they sum up to slice length
        if np.abs(weights.sum() - wlen) > 1e-6:
            raise ValueError(f'weights must sum up to slice length ({wlen})')
    
    # If verbosity specified, log process
    if verbose:
        wstr = wslice.start
        if wslice.stop > wslice.start + 1:
            wstr = f'[{wstr}-{wslice.stop}] index window'
        else:
            wstr = f'{wstr} index'
        istr = ', '.join(idxlevels)
        funcstr = aggfunc.__name__ if callable(aggfunc) else aggfunc
        logstr = f'applying {funcstr} function on {data.name} in {wstr} across {istr}'
        if weights is not None:
            logstr = f'{logstr} with weights {weights}'
        logger.info(logstr)
    mux_slice = slice_last_dim(data.index, wslice)

    # Compute vector of slice indexes
    idx_slice = pd.Index(
        np.arange(wslice.start, wslice.stop + 1), name=Label.FRAME)
    
    # Extract slice data
    sdata = data.loc[mux_slice]

    # If weights are provided, multiply slice data
    if weights is not None:
        weights = pd.Series(weights, index=idx_slice, name='weights')
        sdata = sdata * weights

    # Group by non-frame index levels and apply aggregation function 
    out = sdata.groupby(idxlevels).agg(aggfunc)

    # If specified, log completion rate
    if log_completion_rate:
        outs_found = out.notna().sum()
        nwindows = len(data.groupby(idxlevels).first())
        out_pct = outs_found / nwindows * 100
        logger.info(
            f'identified outputs in {outs_found}/{nwindows} windows ({out_pct:.1f} %)')
    
    # Return aggregated output
    return out


def detect_across_trials(func, data, iwindow=None, key=Label.ZSCORE):
    '''
    Apply detection function in a given time window across all trials

    :param func: event detection function
    :param data: multi-indexed fluorescence timeseries dataframe
    :param iwindow: list (or slice) of indexes to consider (i.e. window of interest) in the trial interval
    :param key: name of the column containing the variable of interest
    :return: multi-indexed series of detect event values across conditions    
    '''
    # Compute number of trials to consider (i.e. those not starting by a NaN)
    ntrials = data[Label.ZSCORE].groupby([Label.ROI, Label.RUN, Label.TRIAL]).first().notna().sum()
    # Restrict dataset to given trial window if specified
    if iwindow is not None:
        data = data.loc[pd.IndexSlice[:, :, :, iwindow], key]
        s = f' in {iwindow} index window'
    else:
        s = ''
    # Apply detection function for each ROI, run and trial in the dataset
    logger.info(f'applying {func.__name__} function to detect events in {key} signals across trials{s}...')
    events = data.groupby([Label.ROI, Label.RUN, Label.TRIAL]).agg(func)
    # Compute number of detected events from function output
    nevents = events.notna().sum()
    # Log events detection statistics
    logger.info(f'identified {nevents} events over {ntrials} valid trials (detection rate = {nevents / ntrials * 1e2:.1f} %)')
    # Return events
    return events


def slide_along_trial(func, data, ref_wslice, iseeds):
    '''
    Call a specific function while sliding a detection window along the trial length.

    :param func: function called on each sliding iteration
    :param data: fluorescence timeseries data
    :param ref_wslice: reference window slice (in frames)
    :param iseeds: either the index list or the number of sliding iterations along the trial length
    :return: stacked function output series with window starting index as a new index level
    '''
    # Normalize reference window
    ref_wslice = slice(0, ref_wslice.stop - ref_wslice.start)
    # Extract available frame indexes
    iframes = data.index.unique(Label.FRAME)
    nframes_per_trial = iframes.size
    # Get window length
    wlen = ref_wslice.stop - ref_wslice.start
    # If not provided, generate vector of starting positions for the analysis window
    if isinstance(iseeds, int):
        iseeds = np.round(np.linspace(0, nframes_per_trial - wlen, iseeds)).astype(int)
        iseeds = iframes[iseeds]
    duplicates = set(iseeds) - set(np.unique(iseeds))
    if len(duplicates) > 0:
        raise ValueError(f'duplicate seeding indexes ({duplicates})')
    outs = []
    # For each starting position
    for i in tqdm(iseeds):
        # Call function and get output series
        out = func(data.copy(), shiftslice(ref_wslice, i))
        # Transform to dataframe and add column with istart info
        out = out.to_frame()
        out[Label.ISTART] = i
        # Append to list
        outs.append(out)
    # Concatenate outputs
    df = pd.concat(outs, axis=0)
    # Add istart to index
    df.set_index(Label.ISTART, append=True, inplace=True)
    # Return
    return df, iseeds
    

def add_time_to_table(data, key=Label.TIME, idxkey=Label.FRAME, fidx=None, fps=None):
    '''
    Add time information to info table
    
    :param data: dataframe contanining all the info about the experiment.
    :param key: name of the time column in the new info table
    :param idxkey: name of the index level containing reference indexes
    :param fidx (optional): frame indexer object
    :return: modified info table
    '''
    if key in data:
        logger.warning(f'"{key}" column is already present in dataframe -> ignoring')
        return data
    logger.info('adding time info to table...')
    # Extract sampling frequency
    if fps is None:
        fps = get_singleton(data, Label.FPS)
        del data[Label.FPS]
    if fidx is not None:
        frame_offset = fidx.iref
    else:
        frame_offset = 0.
    # Extract frame indexes
    try:
        idxs = data.index.get_level_values(idxkey)
    except KeyError:
        idxs = data[idxkey]
    # Add time column
    data[key] = (idxs - frame_offset) / fps
    # Set time as first column
    cols = data.columns
    data = data.reindex(columns=[cols[-1], *cols[:-1]])
    return data


def get_index_along_experiment(mux, reset_every=None, runid_map=None):
    '''
    Compute frame indexes along experiment specific temporal delimiter
    
    :param mux: multi-index of experiment dataframe 
    :param reset_every (optional): temporal delimiter at which to reset the frame index
    :param runid_map (optional): run <-> run ID mapper (useful for whole-experiment indexing) 
    :return: frame index array
    '''
    if reset_every is None and runid_map is None:
        raise ValueError('run ID mapper must be provided for full experiment indexing')
    # Extract frame indexes along trials
    frame_idxs = mux.get_level_values(Label.FRAME)
    # If temporal delimiter = trial, return index array as is
    if reset_every == Label.TRIAL:
        return frame_idxs
    # Compute index offset for each trial and add them to frame indexes
    npertrial = frame_idxs.max() + 1
    trial_idx_offsets = mux.get_level_values(Label.TRIAL) * npertrial
    frame_idxs += trial_idx_offsets
    # If temporal delimiter = run, return index array as is
    if reset_every == Label.RUN:
        return frame_idxs
    # Compute index offset for each run (based on run ID), and add them to frame indexes
    ntrials_per_run = len(mux.unique(Label.TRIAL))
    runid_map -= runid_map.min()
    run_idx_offsets = mux.get_level_values(Label.RUN).map(runid_map) * ntrials_per_run * npertrial
    frame_idxs += run_idx_offsets
    # Return frame indexes
    return frame_idxs


def add_intensity_to_table(table, precision=None):
    '''
    Add information about pulse and time average acoustic intensity to a table
    
    :param table: dataframe with pressure and duty cycle columns
    :param precision (optional): precision of the intensity values
    :return: dtaframe with extra intensity columns
    '''
    if Label.ISPTA not in table:
        logger.info('deriving acoustic intensity information...')
        table[Label.ISPPA] = pressure_to_intensity(table[Label.P] * 1e6) * 1e-4  # W/cm2
        table[Label.ISPTA] = table[Label.ISPPA] * table[Label.DC] * 1e-2   # W/cm2
        if precision is not None:
            table[Label.ISPTA] = table[Label.ISPTA].round(precision)
            table[Label.ISPPA] = table[Label.ISPPA].round(precision)
    return table


def get_response_types_per_ROI(data, verbose=True):
    '''
    Extract the response type per ROI from experiment dataframe.

    :param data: experiment dataframe
    :return: pandas Series of response types per ROI
    '''
    if verbose:
        logger.info('extracting responses types per ROI...')
    return data.groupby(Label.ROI).first()[Label.ROI_RESP_TYPE]


def aggregate_along(data, level=Label.TRIAL, aggfunc=None, verbose=True):
    '''
    Aggregate data along a given level of the index
    
    :param data: multi-indexed series (or dataframe)
    :param aggfunc: aggregation function
    :param level: index level to aggregate along
    :return: aggregated data
    '''
    if aggfunc is None:
        aggfunc = lambda s: s.mean()
    if verbose:
        logger.info(f'aggregating {describe_dataframe_index(data)} data along {level} dimension...')
    gby = [n for n in data.index.names if n != level]
    return data.groupby(gby).mean()


def get_trial_aggregated(data, aggfunc=None, full_output=False):
    '''
    Compute trial-aggregated statistics
    
    :param data: multi-indexed (ROI x run x trial) statistics dataframe
    :return: data aggregated across trials
    '''
    # Default aggregating function to mean if not provided
    if aggfunc is None:
        aggfunc = np.mean # lambda s: s.mean()
    
    # If data contains any non-numeric columns, make aggfunc string-proof
    is_numeric = [is_numeric_dtype(dt) for dt in data.dtypes.values]
    if not all(is_numeric):
        logger.info('data contains non-numeric columns -> string-proofing aggfunc')
        aggfunc = str_proof(aggfunc)

    # Extract non-trial index dimensions
    gby_dims = [k for k in data.index.names if k != Label.TRIAL]
    gby_str = ", ".join(gby_dims)

    # Log process 
    logger.info(f'computing trial-{aggfunc.__name__} of data over {gby_str}...')

    # Cast to dataframe
    is_series = isinstance(data, pd.Series)
    if is_series:
        data = data.to_frame()
    
    # Group data across grouping dimensions
    groups = data.groupby(gby_dims)

    # Compute aggregate of data across trials
    agg_data = groups.agg(aggfunc)
    
    # Remove time column if present
    if Label.TIME in agg_data:
        del agg_data[Label.TIME]

    # If channel2 ROI is present, re-cast to boolean
    if Label.CH2_ROI in agg_data:
        agg_data[Label.CH2_ROI] = agg_data[Label.CH2_ROI].astype(bool)
    
    # Rename relevant input columns to their trial-aggregated meaning
    # from constants import Label
    cols = {}
    for k, v in Label.RENAME_UPON_AGG.items():
        if k in agg_data:
            cols[k] = v
    if len(cols) > 0:
        agg_data.rename(columns=cols, inplace=True)

    # Resolve close elements for relevant input columns  
    for k in Label.RESOLVE_UPON_AGG:
        if k in agg_data:
            agg_data[k] = resolve_close_elements(agg_data[k])
    
    # Identify z-score (or z-score metrics) related columns in data
    is_zscore_col = [Label.ZSCORE in col for col in data.columns]

    # If z-score columns are present
    if any(is_zscore_col):
        # Compute number of valid trials per condition group
        logger.info(f'computing number of valid trials per {gby_str}')
        nvalid_trials_per_group = groups.count().iloc[:, 0]
        # Compute corresponding z-score scaling factors
        zfactors = np.sqrt(nvalid_trials_per_group)

        # Rescale z-score columns by scaling factors
        zscore_cols = list(data.columns[is_zscore_col])
        logger.info(f'rescaling z-score columns {zscore_cols}')
        for col in zscore_cols:
            agg_data[col] = agg_data[col] * zfactors
    
    # Cast back to series if input was a series
    if is_series:
        agg_data = agg_data.squeeze()

    # Return output
    if full_output:
        # Compute std of metrics across trials
        trialstd_data = groups.std()
        # Determine whether metrics is a repeated value or a real distribution
        is_repeat = ~(trialstd_data.max() > 0)
        return agg_data, is_repeat
    else:
        return agg_data


def weighted_average(data, avg_name, weight_name):
    '''
    Compute a weighted-average of a particular column of a dataframe using the weights
    of another column.
    
    :param data: dataframe
    :param avg_name: name of the column containing the values to average
    :param weight_name: name of the column containing the weights
    :return: weighted average
    '''
    d = data[avg_name]
    w = data[weight_name]
    return (d * w).sum() / w.sum()


def filter_data(data, iROI=None, irun=None, itrial=None, idataset=None, rtype=None, P=None, DC=None, tbounds=None, full_output=False):
    ''' Filter data according to specific criteria.
    
    :param data: experiment dataframe
    :param iROI (optional): ROI index(es)
    :param irun: run index(es)
    :param itrial: trial index(es)
    :param rtype (optional): response type code(s), within (-1, 0, 1)
    :param P (optional): pressure amplitude value(s) (MPa)
    :param DC (optional): duty cycle value(s) (%)
    :param tbounds (optional): time limits
    :param full_output (optional): whether to return also a dictionary of filter labels.
    :return: filtered dataframe (and potential filters dictionary)
    '''
    # Initialize empty filters dictionary
    filters = {}

    ###################### Sub-indexing ######################
    logger.info('sub-indexing data...')
    idxnames = data.index.names
    subindex = [slice(None)] * len(idxnames)
    if iROI is not None:
        subindex[idxnames.index(Label.ROI)] = iROI
        filters[Label.ROI] = f'{Label.ROI}{plural(iROI)} {iROI}'
    if irun is not None:
        subindex[idxnames.index(Label.RUN)] = irun
        filters[Label.RUN] = f'{Label.RUN}{plural(irun)} {irun}'
    if itrial is not None:
        subindex[idxnames.index(Label.TRIAL)] = itrial
        filters[Label.TRIAL] = f'{Label.TRIAL}{plural(itrial)} {itrial}'
    if idataset is not None:
        subindex[idxnames.index(Label.DATASET)] = idataset
        filters[Label.DATASET] = f'{Label.DATASET}{plural(idataset)} {idataset}'
    # Check for each sub-index level that elements are in global index
    for k, v in zip(data.index.names, subindex):
        if is_iterable(v) or v != slice(None):
            subset, globalset = set(as_iterable(v)), set(data.index.unique(level=k))
            if not subset.issubset(globalset):
                missings = list(subset - globalset)
                raise ValueError(f'{k}{plural(missings)} {missings} not found in dataset index')
    data = data.loc[tuple(subindex)]

    ###################### Filtering ######################
    logger.info('filtering data...')
    # Initialize global inclusion criterion
    include = np.ones(len(data)).astype(bool)
    # Refine inclusion criterion based on response type
    if rtype is not None:
        if iROI is not None:  # cannot filter on response type if ROI index is provided
            raise ValueError(f'only 1 of "iROI" and "rtype" can be provided')
        include = include & (data[Label.ROI_RESP_TYPE] == rtype)
        filters[Label.ROI_RESP_TYPE] = f'{rtype} ROIs'
    # Refine inclusion criterion based on stimulation parameters
    if P is not None:
        include = include & (data[Label.P] == P)
        filters[Label.P] = (f'P = {P} MPa')
    if DC is not None:
        include = include & (data[Label.DC] == DC)
        filters[Label.DC] = f'DC = {DC} %'
    # Refine inclusion criterion based on time range (not added to filters list because obvious)
    if tbounds is not None:
        include = include & (data[Label.TIME] >= tbounds[0]) & (data[Label.TIME] <= tbounds[1])
    # Slice data according to filters
    data = data[include]

    ###################### Filters completion ######################
    logger.info('cross-checking filters...')
    # Single run selected -> indicate corresponding stimulation parameters
    if irun is not None and P is None and DC is None:
        if Label.P in data and Label.DC in data:
            try:
                parsed_P, parsed_DC = get_singleton(data, [Label.P, Label.DC])
                filters[Label.RUN] += f' (P = {parsed_P} MPa, DC = {parsed_DC} %)'
            except ValueError as err:
                logger.warning(err)
    # No ROI selected  but ROI in data index -> indicate number of ROIs
    if iROI is None and Label.ROI in data.index.names:
        if Label.DATASET in data.index.names:
            nROIs = len(data.groupby([Label.DATASET, Label.ROI]).first())
        else:
            nROIs = len(data.index.unique(level=Label.ROI).values)
        filters['nROIs'] = f'({nROIs} ROIs)'

    # Set filters to None if not filter was applied 
    if len(filters) == 0:
        filters = None
    
    # Conditional return
    if full_output:
        return data, filters
    else:
        return data


def histogram_fit(data, func, bins=100, p0=None, bounds=None):
    '''
    Fit a specific function to a dataset's histogram distribution
    
    :param data: data array
    :param func: function to be fitted
    :param bins (optional): number of bins in histogram  (or bin edges values)
    :param p0 (optional): initial guess for function parameters
    :param bounds (optional): bounds for function parameters
    :return: (bin mid-points, fitted function parameters) tuple
    '''
    hist, xedges = np.histogram(data, bins=bins)
    xmid = (xedges[1:] + xedges[:-1]) / 2
    try:
        popt, _ = curve_fit(func, xmid, hist, p0=p0, bounds=bounds)
    except RuntimeError:
        logger.warning('histogram fit requires more iterations than expected...')
        popt, _ = curve_fit(func, xmid, hist, p0=p0, bounds=bounds, max_nfev=1000)
    return xmid, popt


def gauss_histogram_fit(data, bins=100, plot=False):
    '''
    Fit a gaussian function to a dataset's histogram distribution
    
    :param data: data array
    :param bins (optional): number of bins in histogram  (or bin edges values)
    :param plot (default: False): whether to plot fit results
    :return: (bin mid-points, fitted function parameters) tuple
    '''
    # Compute histogram distribution
    hist, edges = np.histogram(data, bins=bins)
    mids = (edges[1:] + edges[:-1]) / 2

    # Identify location of histogram peak and estimate its width
    ipeak = np.argmax(hist)
    pw = peak_widths(hist, [ipeak])[0][0] * (mids[1] - mids[0])

    # Initial guesses
    H = hist.min()  # vertical offset -> min histogram value
    A = np.ptp(hist)  # vertical range -> histogram amplitude range
    x0 = mids[ipeak]  # gaussian mean -> index of max histogram value
    sigma = pw / 2  # gaussian width -> 1/2 of the estimated histogram peak width
    p0 = (H, A, x0, sigma)

    # Bounds
    Hbounds = (0, H + A / 2)  # vertical offset -> between 0 and min + half-range
    Abounds = (A / 2, 2 * A)   # vertical range -> between half and twice initial guess
    x0bounds = (x0 - pw, x0 + pw)  # gaussian mean -> within 2 peak width ranges
    sigmabounds = (1e-10, 3 * pw)  # sigma -> between 0 and 3 peak width ranges (non-negativity constraint)
    pbounds = tuple(zip(*(Hbounds, Abounds, x0bounds, sigmabounds)))

    # Fit gaussian to histogram distribution
    try:
        xmid, popt = histogram_fit(data, gauss, bins=bins, p0=p0, bounds=pbounds)
    except (ValueError, RuntimeError) as err:
        logger.warning(err)
        xmid = mids
        fig, ax = plt.subplots()
        ax.hist(data, bins=50)
        popt = p0
        plot = True
        
    # Optional plot
    if plot:
        fig, ax = plt.subplots()
        ax.set_xlabel('signal values')
        ax.set_ylabel('count')
        for sk in ['top', 'right']:
            ax.spines[sk].set_visible(False)
        ax.plot(mids, hist, label='histogram')
        ax.plot(mids, gauss(mids, *p0), label='initial guess')
        ax.plot(mids, gauss(mids, *popt), label='fit')
        ax.legend(frameon=False)

    # Check that x-axis parameters (mean and std) are correct
    s = popt[3]
    if s <= 0.:
        err_msg = f'non-positive stdev found during Gaussian histogram fit'
        data_desc = 'Data:\n' + '\n'.join([f'  - {x}' for x in [
            f'range = {bounds(data)}',
            f'mean = {np.mean(data)}',
            f'stdev = {np.std(data)}'
        ]])
        popt_desc = 'Optimal parameters:\n' + '\n'.join([f'  - {x}' for x in [
            f'H = {popt[0]}',
            f'A = {popt[1]}',
            f'x0 = {popt[2]}',
            f'sigma = {popt[3]}'
        ]]) 
        logger.warning(
            f'{err_msg}\n{data_desc}\n{popt_desc}\n->falling back to data mean and stdev')
        popt = (0., 1., np.mean(data), np.std(data))

    # Return outputs
    return xmid, popt


def compute_correlation_coeffs(data, xkey, ykey):
    '''
    Compute correlation coefficients between an input (independent) variable and
    an output (dependent) variable for each ROI in a dataset.

    :param data: fluorescence dataset
    :param xkey: name of the column containing the input (independent) variable 
    :param ykey: name of the column containing the output (dependent) variable 
    :return: series of correlation coefficients per ROI
    '''
    # Trial-average if required
    if Label.TRIAL in data.index.names:
        logger.info('computing trial-averaged stats...')
        data = get_trial_aggregated(data)
    # Filter data according to independent variable
    if xkey not in data:
        raise ValueError(f'"{xkey}" variable not found in dataset')
    if ykey not in data:
        raise ValueError(f'"{ykey}" variable not found in dataset')
    if xkey == Label.P:
        data = filter_data(data, DC=DC_REF)
    elif xkey == Label.DC:
        data = filter_data(data, P=P_REF)
    else:
        logger.warning(f'x-variable "{xkey}" does not look independent...')
    # Group by ROI and compute correlation coefficients
    logger.info('computing correlation coefficients...')
    r = data.groupby(Label.ROI).apply(lambda df: df.corr().loc[xkey, ykey])
    # Rename and return
    return r.rename(f'r[{xkey}, {ykey}]')


def corrcoeff_to_tscore(r, n):
    '''
    Compute t-score associated with a given correlation coefficient
    
    :param r: correlation coefficient (scalar, array or series)
    :param n: sample size
    :return: associated t-score (same type as input)
    '''
    t = r * np.sqrt((n - 2) / (1 - r**2))
    if isinstance(r, pd.Series):
        t = t.rename(f't[{r.name}]')
    return t


def tscore_to_corrcoeff(t, n):
    '''
    Compute correlation coefficient associated with a given t-score
    
    :param t: t-test score (scalar, array or series)
    :param n: sample size
    :return: associated correlation coefficient (same type as input)
    '''
    x = t**2 / (n - 2)
    r = np.sqrt(x / (1 + x))
    if isinstance(t, pd.Series):
        r = r.rename(f'r[{r.name}]')
    return r


def tscore_to_pvalue(t, n, directional=True):
    '''
    Compute p-value associated with a given t-score
    
    :param t: t-score (scalar, array or series)
    :param n: sample size
    :param directional (default: True): whether to assume a directional effect (i.e. 1-tailed test) or not (i.e. 2-tailed test)
    :return: associated p-value (same type as input)
    '''
    p = tstats.sf(np.abs(t), df=n - 1)
    if directional:
        p *= 2
    if isinstance(t, pd.Series):
        p = pd.Series(data=p, index=t.index).rename(f'p[{t.name}]')
    return p


def pvalue_to_tscore(p, n, directional=True):
    '''
    Compute t-score associated with a given p-value
    
    :param p: p-value (scalar, array or series)
    :param n: sample size
    :param directional (default: True): whether to assume a directional effect (i.e. 1-tailed test) or not (i.e. 2-tailed test)
    :return: associated t-score (same type as input)
    '''
    if not directional:
        p /= 2
    t = tstats.ppf(1 - p, df=n - 1)
    if isinstance(t, pd.Series):
        t = pd.Series(data=t, index=p.index).rename(f't[{p.name}]')
    return t


def pvalue_to_zscore(p=.05, directional=False):
    '''
    Compute the z-score corresponding to a given chance probability level
    
    :param p: associated probability
    :param directional (default: True): whether to assume a directional effect (i.e. 1-tailed test) or not (i.e. 2-tailed test)
    :return: corresponding z-score
    '''
    if not directional:
        p /= 2
    return norm.ppf(1 - p)


def get_pvalue_per_sample(p, n):
    ''' 
    Return the p-value per sample given a p-value for the aggregate over n samples
    
    :param: p: aggregate p-value over sample distribution
    :param: n: number of samples
    :return: resolved p-value per sample
    '''
    # Get inverse probability 
    pinv = 1 - p
    # Probability that all samples are inferior = product of individual probabilities
    # Assuming all samples are independent, we therefore take the n-th root to get the
    # probability at the individual sample level
    pinv_sample = np.power(pinv, 1 / n)
    # Return inverse probability
    return 1 - pinv_sample


def get_zscore_mean(pthr, w, **kwargs):
    '''
    Get the value of the mean from a z-score distribution inside a sample window
    corresponding to a given significance criterion (p-value)
    
    :param pthr: significance threshold (p-value)
    :param w: window size (or window slice)
    :return: characteristic mean z-score
    '''
    # Vectorize function
    if isinstance(w, np.ndarray):
        return np.array([get_zscore_mean(pthr, ww) for ww in w]) 
    # If slice is given, compute size
    if isinstance(w, slice):
        w = w.stop - w.start
    # If window size smaller than 1 -> return NaN
    if w < 1:
        return np.nan
    # Compute and return z-score
    return pvalue_to_zscore(pthr, **kwargs) / np.sqrt(w)


def get_zscore_maximum(pthr, w):
    '''
    Get the value of the maximum from a z-score distribution inside a sample window
    corresponding to a given significance criterion (p-value)
    
    :param pthr: significance threshold (p-value)
    :param w: window size (or window slice)
    :return: characteristic maximum z-score
    '''
    # Vectorize function
    if isinstance(w, np.ndarray):
        return np.array([get_zscore_maximum(pthr, ww) for ww in w]) 
    # If slice is given, compute size
    if isinstance(w, slice):
        w = w.stop - w.start
    # If window size smaller than 1 -> return NaN
    if w < 1:
        return np.nan
    # Compute and return z-score
    return pvalue_to_zscore(get_pvalue_per_sample(pthr, w), directional=True)


def pre_post_ttest(s, fidx, wpre=None, wpost=None, directional=False):
    '''
    Select samples from pre- and post-stimulus windows and perform a t-test
    to test for their statistical significance
    
    :param s: input pandas Series
    :param frame indexer object
    :param wpre: pre-stimulus window slice
    :param wpost: post-stimulus window slice
    :param directional (default: False): whether to expect a directional effect
    :return tuple with t-statistics and associated p-value
    '''
    if wpre is None:
        wpre = fidx.get_window_slice('pre')
    if wpost is None:
        wpost = fidx.get_window_slice('post')
    xpre = s.loc[slice_last_dim(s.index, wpost)].values
    xpost = s.loc[slice_last_dim(s.index, wpre)].values
    tstat, pval = ttest_ind(
        xpre, xpost,
        equal_var=False, 
        nan_policy='raise',
        alternative='greater' if directional else 'two-sided')
    if np.isnan(tstat):
        # If NaN raised because all elements are equal -> return 0 and 0.5
        if np.unique(xpre) == np.unique(xpost):
            return 0., .5
        raise ValueError(f't-test between {xpre} and {xpost} returned NaN') 
    return tstat, pval


def zscore_to_resp_type(z, zthr, directional=False):
    ''' 
    Convert a z-score to a response type
    
    :param z: scalar or array of z-score(s)
    :param zthr: threshold z-score for response detection
    :param directional: whether to look for directional effect
    (i.e. positive side only) or not
    :return: response type representative string(s)
    '''
    dstr = 'directional ' if directional else ''
    logger.info(f'classifying responses using {dstr}z-score thresholding ...')
    # Generate response integer code from z-score
    if directional:
        # If directional effect, classify into 0 (weak) and 1 (positive)
        rcode = (z > zthr).astype(int)
    else:
        # Otherwise, classify into 0 (weak), -1 (negative) and 1 (positive)
        rcode = (np.abs(z) > zthr).astype(int) * np.sign(z)
    # Translate response code to response type string and return
    return rcode.map(RTYPE_MAP)


def is_valid_cond(isv):
    ''' 
    Identify valid conditions per sample as those having more than a 
    specific number of valid trials 
    
    :param isv: multi-index (sample, condition, trial) validity boolean series
    :return: multi-index (sample, condition) validity boolean series
    '''
    # Compute number of valid trials per sample
    groupby = list_difference(isv.index.names, [Label.TRIAL])
    nvalid_trials = isv.groupby(groupby).sum()
    # Identify samples with a minimum number of valid trials for averaging purposes
    logger.info(f'identifying conditions with >= {MIN_VALID_TRIALS} valid trials')
    return nvalid_trials >= MIN_VALID_TRIALS


def is_valid(data, keys=None, full_output=False):
    ''' 
    Return a series with an identical index as that of the input dataframe, indicating
    which rows are valid and must be included for response analysis.

    :param data: multi-index pandas experiment dataframe
    :param keys: list of validity keys to consider
    :param full_output (default: False): whether to return also a list of used validity keys
    :return: multi-index validity column (and optional list of used validity keys)
    '''
    # If no validity keys are provided, use default ones
    if keys is None:
        keys = TRIAL_VALIDITY_KEYS
    
    # Filter out validity keys that are not present in the dataframe
    cols = [k for k in keys if k in data.columns]
    
    # Check that validity columns are boolean
    if (data[cols].dtypes != bool).any():
        raise TypeError(f'invalidity columns must be boolean')
    
    # If no validity keys are present, simply label all samples as valid 
    if len(cols) == 0:
        isv = pd.Series(True, index=data.index).rename('valid?')
        nv, ntot = len(isv), len(isv)
    
    # Otherwise, identify samples without any invalidity criterion
    else:
        colstr = '[' + ', '.join(cols) + '] tags' if len(cols) > 1 else f'"{cols[0]}" tag'
        isv = ~data[cols].any(axis=1).rename('valid?')
        nv, ntot = isv.sum(), len(isv)
        ninv = ntot - nv
        pctinv = ninv / ntot * 1e2
        logger.info(f'identified {ninv}/{ntot} ({pctinv:.1f}%) samples with {colstr}')
    
    # Identify samples with a minimum number of valid trials for averaging purposes
    isv_cond = is_valid_cond(isv)
    isv_cond_exp = expand_to_match(isv_cond, isv.index)
    
    # Update validity index with that information
    isv = np.logical_and(isv, isv_cond_exp)
    ndiff = nv - isv.sum()
    if ndiff > 0:
        logger.info(f'filtered out additional {ndiff} ({ndiff * 1e2:.1f}) samples')
    
    # Return
    if full_output:
        return isv, cols
    else:
        return isv


def valid(df, **kwargs):
    ''' Return a copy of the dataframe with only valid rows that must be included for response analysis. '''
    isv, cols = is_valid(df, full_output=True, **kwargs)
    out = df.loc[isv, :].copy()
    for k in cols:
        del out[k]
    return out


def valid_timeseries(timeseries, stats, **kwargs):
    ''' Return a copy of a timeseries dataframe with only valid rows that must be included for response analysis. '''
    isv = is_valid(stats.copy(), **kwargs)
    logger.info('adding expanded validity index to timeseries ...')
    isv_exp = expand_to_match(isv, timeseries.index)
    logger.info('filtering timeseries ...')
    return timeseries.loc[isv_exp, :]
    

def nonzero(df):
    ''' Return a copy of the dataframe with only rows corresponding to trials with non-zero pressure '''
    return df.loc[df[Label.P] > 0., :]


def get_ROI_masks(stats, iROIs):
    '''
    Get a dataframe of ROI masks containing pixel coordinates and weight information
    
    :param stats: suite2p stats dictionary
    :param iROIs: ROIs index
    :return: ROI-indexed dataframe of (x, y) coordinates and weights
    '''
    if len(stats) != len(iROIs):
        raise ValueError(f'number of ROIs in stats ({len(stats)}) does not match index length ({len(iROIs)})')
    keys = ['ypix', 'xpix', 'lam']
    masks = []
    for iROI, stat in zip(iROIs, stats):
        mask = pd.DataFrame({k: stat[k] for k in keys})
        mask[Label.ROI] = iROI
        masks.append(mask)
    return pd.concat(masks).set_index(Label.ROI, drop=True)


def is_within_quantiles(s, qmin=0.25, qmax=0.75):
    '''
    Return boolean series stating which entries are within a given 
    quantile interval of the input
    
    :param s: pandas Series  object
    :param qmin: quantile of the lower bound
    :param qmax: quantile of the upper bound
    :return: boolean series
    '''
    xmin, xmax = s.quantile([qmin, qmax])
    return (s >= xmin) & (s <= xmax)


def get_quantile_slice(s, key=None, **kwargs):
    '''
    Get the values of a series that lie within a specific quantile interval
    
    :param s: pandas Series/Dataframe  object
    :param key: column key to apply quantile selection on (for dataframe input)
    :return: series/dataframe reduced only to its quantile slice constituents
    '''
    if isinstance(s, pd.DataFrame):
        if key is None:
            raise ValueError('key must be provided for dataframe input')
        cond = is_within_quantiles(s[key], **kwargs)
    else:
        cond = is_within_quantiles(s, **kwargs)
    return s[cond]


def get_quantile_indexes(data, qbounds, ykey, groupby=None):
    '''
    Return the row indexes of the dataframe that belong to a certain quantile interval
    
    :param data: multi-indexed experiment dataframe 
    :param qbounds: 2-tuple indicating the quantile lower and upper bounds
    :param ykey: the column of interest for the quantile slice estimation
    :param groupby (optional): whether to group the data by category before quantile selection
    :return: multi-index of the experiment dataframe specific to the quantile interval
    '''
    idxlevels_in = data.index.names
    logger.debug(f'input index: {idxlevels_in}')
    if qbounds is None:
        return data.index
    qmin, qmax = qbounds
    s = f'selecting {qmin} - {qmax} quantile slice from {ykey}'
    if groupby is not None:
        # Group the data by category
        data = data.groupby(groupby)
        # Expand groupby to iterbale if it is not
        if not is_iterable(groupby):
            groupby = [groupby[0]]
        # Fogure ou
        s = f'{s} for each {" & ".join(groupby)}'
    logger.info(f'{s}...')
    # Apply quantile selection on specific column
    yquantile = data[ykey].apply(
        lambda s: get_quantile_slice(s, qmin=qmin, qmax=qmax)).reset_index(level=1, drop=True)
    # Remove duplicate levels in output index
    logger.debug(f'output index: {yquantile.index.names}')
    counts = dict(Counter(yquantile.index.names))
    duplicates = [key for key, value in counts.items() if value > 1]
    for k in duplicates:
        i = yquantile.index.names.index(k)
        logger.debug(f'removing first instance of duplicate {k} (level {i})')
        yquantile.reset_index(level=i, inplace=True, drop=True)
    # Remove variables in output index that were not in original index from output index 
    for k in yquantile.index.names:
        if k not in idxlevels_in:
            logger.debug(f'removing index level "{k}" (not in original index)')
            yquantile = yquantile.reset_index(level=k)
    logger.debug(f'cleaned output index: {yquantile.index.names}')
    # Return multi-index
    return yquantile.index


def get_data_subset(data, subset_idx):
    '''
    Select a sbuset of traces based on a ROI, run, trial multi-index
    
    :param data: (ROI, run, trial, frame) multi-indexed traces dataframe
    :param subset_idx: (ROI, run, trial) subset index
    :return: (ROI, run, trial, frame) subset traces dataframe
    '''
    logger.info(f'creating new multi-index (with frame level) corresponding to index subset...')
    mux = repeat_along_new_dim(
        pd.DataFrame(index=subset_idx), Label.FRAME, data.index.unique(level=Label.FRAME)).index
    logger.info('selecting traces data from subset...')
    return data.loc[mux, :]


def correlations_to_rcode(corrtypes, j=', '):
    ''' 
    :param corrtypes: dataframe of integer codes {-1, 0 or 1} representing positive,
        nonexistent or negative correlations with different input parameters
    :param j: string used to join between inputs
    :return: series of corresponding response type codes         
    '''
    corrtypes = corrtypes.astype(int)
    # Define map of integers to suffixes
    suffix_map = {-1: '-', 0: 'o', 1: '+'}
    codes = []
    # For each input column
    for inputkey in corrtypes:
        # Get prefix key of the column
        prefix = inputkey.split()[0]
        # Build integer to code mapping dictionary
        code_map = {k: f'{prefix}{v}' for k, v in suffix_map.items()}
        # Apply mapping dictionary over each row entry of the column
        codes.append(corrtypes[inputkey].map(code_map))
    return pd.concat(codes, axis=1).agg(j.join, axis=1)


def get_default_rtypes(directional=False):
    ''' Get default response type codes '''
    rtypes = RTYPE.categories.values.tolist()
    if directional:
        del rtypes[rtypes.index('negative')]
    return rtypes


def get_change_key(y, full_output=False):
    '''
    Get change metrics key for a specific variable name
    
    :param y: variable name
    :param full_output: whether to return pre and post metrics key as well
    return: change metrics name
    '''
    # If input is iterable, apply function recursively to each list element
    if is_iterable(y):
        return [get_change_key(yy, full_output=full_output) for yy in y]

    # Generate keys for pre, post, and diff
    y_prestim_avg = f'pre-stim avg {y}'
    y_poststim_avg = f'post-stim avg {y}'
    y_change = f'evoked {y} change'

    # Return either all keys of only diff
    if full_output:
        return (y_prestim_avg, y_poststim_avg, y_change)
    return y_change


def compute_evoked_change(data, ykey, fidx, verbose=True, full_output=False):
    ''' 
    Compute stimulus-evoked change in specific variable
    
    :param data: timeseries dataframe
    :param ykey: evaluation variable name
    :param fidx: frame indexer object
    :param iref: reference frame index (default: stimulus frame)
    :param verbose: whether to print out results
    :param full_output: whether to return pre and post metrics as well
    :return: evoked change series, or stats dataframe if full_output is True
    '''    
    # Extract keys for pre- and post-stimulus averages and change
    y_prestim_avg, y_poststim_avg, y_change = get_change_key(ykey, full_output=True)
    
    # Define prefix:slice dictionary
    sdict = {
        y_prestim_avg: fidx.get_window_slice('pre'),
        y_poststim_avg: fidx.get_window_slice('post')
    }

    # Compute metrics average in pre- and post-stimulus windows for each ROI & run
    ystats = pd.DataFrame(
        {k: apply_in_window(data[ykey], s, verbose=verbose) for k, s in sdict.items()})

    # Compute evoked change as their difference
    if verbose:
        logger.info(f'computing {y_change}...')
    ystats[y_change] = ystats[y_poststim_avg] - ystats[y_prestim_avg]

    # Return
    if full_output:
        return ystats
    else:
        return ystats[y_change]


def get_xdep_data(data, xkey, add_DC0=False, dc_ref=DC_REF, p_ref=P_REF):
    '''
    Restrict data to relevant subset to estimate parameter dependency.
    
    :param data: multi-indexed experiment dataframe
    :param xkey: input parameter of interest (pressure or duty cycle)
    :param add_DC0: for DC sweeps, whether to add (DC = 0) data taken from P = 0
    :param dc_ref: reference duty cycle (defaults to DC_REF)
    :param p_ref: reference pressure (defaults to P_REF)
    :return: multi-indexed experiment dataframe containing only the row entries
        necessary to evaluate the dependency on the input parameter
    '''
    # If pressure sweep
    if xkey == Label.P:
        # Restrict data to pressures at reference duty cycle
        return data[data[Label.DC] == dc_ref]

    # If duty cycle sweep
    elif xkey == Label.DC:
        # Restrict data to duty cycles at reference pressure
        subdata = data[data[Label.P] == p_ref]
        # If DC = 0 values is required
        if add_DC0:
            # Extract (P = 0, DC = dc_ref) data, and re-format it as (P = Pref, DC = 0)
            data0 = data[data[Label.P] == 0.].copy()
            data0[Label.P] = p_ref
            data0[Label.DC] = 0
            # Add to sub-data and sort index
            subdata = pd.concat([data0, subdata]).sort_index()
        # Return
        return subdata
    
    # If unknown sweep, do nothing
    else:
        logger.info(f'{xkey} not part of ({Label.P}, {Label.DC}) -> no filtering')
        return data


def filter_datasets(*dfs, exclude=None):
    '''
    Filter data by excluding specific datasets from analysis
    
    :param data: list of multi-dataset dataframes
    :param exclude: exclusion criterion. This can be a list of specific datasets 
        (i.e. "date-mouse-region") to be discarded, or simply a common exclusion pattern.
    :return: filtered experiment dataframes
    '''
    # Cast exclude to list (if not None)
    exclude = as_iterable(exclude) if exclude is not None else None

    # If no exclusion -> return as is
    if exclude is None or len(exclude) == 0:
        logger.warning('no exclusion criterion -> ignoring')
        return dfs if len(dfs) > 1 else dfs[0]
    
    # Identify candidate datasets from first dataframe
    candidate_datasets = dfs[0].index.unique(level=Label.DATASET).values

    # Identify all datasets that have a partial match with any exclusion candidate  
    to_exclude = []
    matched_criteria = []
    # For each exclusion criterion
    for e in exclude:
        # Loop through datasets
        for cd in candidate_datasets:
            # If partial match detected
            if e in cd:
                # Add dataset to exclusion list, if not already there
                if cd not in to_exclude:
                    to_exclude.append(cd)
                # Add exclusion criterion to matched criteria list, if not already there
                if e not in matched_criteria:
                    matched_criteria.append(e) 
    
    # Raise warning if exclusion criteria have no match 
    notthere = list(set(exclude) - set(matched_criteria))
    if len(notthere) > 0:
        logger.warning(f'no match found for "{notthere}" exclusion criteria -> ignoring')

    # Intersect exclusion list with candidate datasets
    to_exclude = list(set(candidate_datasets).intersection(set(to_exclude)))

    # If no exclusion candidate in data, return as is
    if len(to_exclude) == 0:
        logger.warning('did not find any datasets to exclude')
        return dfs if len(dfs) > 1 else dfs[0]
    
    # Exclude and return
    logger.info(
        f'excluding the following datasets from analysis:\n{itemize(to_exclude)}')
    remaining = list(set(candidate_datasets) - set(to_exclude))
    logger.info(f'{len(remaining)} datasets remaining')
    query = f'{Label.DATASET} not in {to_exclude}'
    dfs_out = [df.query(query) for df in dfs]
    return dfs_out if len(dfs_out) > 1 else dfs_out[0]


def filter_multilevel(df, selection):
    ''' 
    Filter a multi-index dataframe to keep only the values specified in an input multi-index.
    
    :param df: Multi-index dataframe containing all the levels in "selection"
    :param selection: multi-index containing index values to keep
    :return: filtered dataframe containing only the specified selection
    '''
    # If input is a list, apply function recursively 
    if isinstance(df, list):
        return [filter_multilevel(x, selection) for x in df]

    # Infer index levels to filter from selection mux
    if not isinstance(selection, pd.MultiIndex):
        raise ValueError(f'invalid selection type: {type(selection)} (must be a pandas MultiIndex)')
    levels = selection.names

    # Make sure input dataframe multi-index contains these levels
    for l in levels:
        if l not in df.index.names:
            raise ValueError(f'selection level "{l}" not found in input dataframe with dimensions {df.index.names}')
    
    # Keep only the selection dimensions
    drop = [name for name in df.index.names if name not in levels]
    keys = df.index.droplevel(drop) if drop else df.index
    keys = keys.reorder_levels(levels)

    # Filter based on these
    return df.loc[keys.isin(selection)]


def get_reference_stats_per_run(dfs):
    '''
    Extract reference stats-per-run dataframe from a list of multi-indexed experiment dataframes

    :param dfs: list (or dictionary) of multi-indexed experiment dataframes
    :return: reference stats-per-run dataframe
    '''
    # If dictionary, extract values list
    if isinstance(dfs, dict):
        dfs = list(dfs.values())
    
    # Filter out non-pandas objects
    dfs = [df for df in dfs if isinstance(df, (pd.Series, pd.DataFrame))]

    # Extract length and index dimensions for each dataframe, 
    # and identify those that are stats
    lengths = np.array([len(df) for df in dfs])
    dims = [df.index.names for df in dfs]
    is_stats = ~np.array([Label.FRAME in dim for dim in dims])

    # If no stats dataframe, raise error
    if not is_stats.any():
        raise ValueError('no stats dataframe found in input')

    # Extract shortest stats dataframe
    istats = np.where(is_stats)[0]
    irefstats = istats[np.argmin(lengths[istats])]
    refstats = dfs[irefstats]
    
    # Remove unecessary dimensions (i.e. anything but dataset and run)
    gby = [Label.DATASET, Label.RUN] if Label.DATASET in refstats.index.names else [Label.RUN]
    refstats_per_run = refstats.groupby(gby).first()

    # Return reference stats-per-run dataframe
    return refstats_per_run


def get_param_code(data):
    ''' Get a code string from stimulation parameters column '''
    # Get unique string representation from all varying parameters columns
    varying_params = get_varying_params(data)
    return get_unified_condition_values(data[varying_params], sep='_')
    # P_str = data[Label.P].map('{:01.2f}MPa'.format)
    # DC_str = data[Label.DC].map('{:02.0f}%DC'.format)
    # # Generate new column from concatenated (P, DC) combination 
    # return pd.concat([P_str, DC_str], axis=1).agg('_'.join, axis=1)


def process_runids(s):
    ''' Process run IDs  in a dataset to uncover run sequence '''
    # If multi-dataset series, apply process for each dataset separately
    if Label.DATASET in s.index.names:
        if len(s.index.unique(Label.DATASET)) > 1:
            return s.groupby(Label.DATASET).transform(process_runids)
    # Extract run ID for each run
    org_runids = s.groupby(Label.RUN).first()
    unique_ids = s.unique()
    if len(unique_ids) != len(org_runids):
        raise ValueError(f'found more run IDs ({len(unique_ids)}) than runs ({len(org_runids)})')
    # Subtract minimum value to uncover run sequence
    new_runids = org_runids - org_runids.min()
    # Replace run IDs by run sequence
    runid_map = dict(zip(org_runids.values, new_runids.values))
    return s.map(runid_map).astype(int)
        

def get_offset_code(data):
    ''' Get an offset code string from the suffix column '''
    # Parse offset from suffix
    locs = data[Label.SUFFIX].apply(parse_2D_offset).rename(Label.OFFSET)
    # Convert to string
    return locs.apply(lambda x: f'{x[0]}x_{x[1]}y')


def get_buzzer_code(data):
    ''' Get an buzzer code string from the suffix column '''
    # Parse buzzer condition from suffix
    return data[Label.SUFFIX]


def get_offset_complex(data):
    ''' Get an offset complex number from the suffix column '''
    # Parse offset from suffix
    locs = data[Label.SUFFIX].apply(parse_2D_offset).rename(Label.OFFSET)
    # Convert to complex
    return locs.apply(lambda x: x[0] + 1j * x[1])
    

def get_duplicated_runs(data, condition='param'):
    '''
    Get potential duplicated runs in a dataset 
    '''
    # Extract condition per run
    stats_per_run = get_reference_stats_per_run(data)
    if condition == 'param':
        cond_per_run = get_param_code(stats_per_run)
    elif condition == 'offset':
        cond_per_run = get_offset_code(stats_per_run)
    elif condition == 'buzzer':
        cond_per_run = get_buzzer_code(stats_per_run)
    else:
        raise ValueError(f'unknown condition: "{condition}"')
    # Check for duplicates
    isdup = cond_per_run.duplicated(keep=False)
    # Return none if no duplicates are found
    if isdup.sum() == 0:
        return None
    else:
        # Otherwise, return duplicate table
        return cond_per_run[isdup]


def get_run_mapper(pcodes):
    '''
    Get a dictionary mapping string codes based on P-DC combination with run indexes
    (used to re-mapping datasets)  
    
    :param pcodes: parameter codes
    :return: mapping dictionary
    '''
    # Get unique values and assign ieach of them to run index to form mapping dictionary
    unique_pcodes = np.sort(pcodes.unique())
    idxs = np.arange(unique_pcodes.size)
    return dict(zip(unique_pcodes, idxs))


def update_run_index(data, runidx):
    ''' Get new run indexes column and update appropriate data index level '''
    # Extract current index as dataframe
    mux = data.index.to_frame()
    # Transform to dictionary
    muxdict = {k: mux[k].values for k in mux.columns}
    # Add entry for run index
    muxdict[Label.RUN] = runidx
    # Re-construct multi-index from dictionary entries
    new_mux = pd.MultiIndex.from_arrays(list(muxdict.values()), names=muxdict.keys())
    # Update data index
    data.index = new_mux
    # Return data
    return data


def harmonize_run_index(dfs, condition='param'):
    '''
    Generate a new harmonized run index in multi-region dataset, based on a specific condition
    (e.g. P-DC combination)
    
    :param dfs: dictionary of multi-indexed, multi-dataset dataframes
    :return: dictionary of dataframes with harmonized run indexes
    '''
    # Cast input as dictionary if necessary
    if not isinstance(dfs, dict):
        if isinstance(dfs, pd.DataFrame):
            dfs = {'_': dfs}
        else:
            raise TypeError(f'invalid input type: {type(dfs)}')

    logger.info(f'harmonizing run index by {condition} across datasets')    
    # Determine condition generating function
    try:
        condfunc = {
            'param': get_param_code,
            'offset': get_offset_code,
        }[condition]
    except KeyError:
        raise ValueError(f'unknown condition key: "{condition}"')

    # Conditions are defined per run: all operations below are performed on (dataset, run) keys,
    # and the new run index is then propagated to all rows via index codes (no per-row
    # condition strings), which scales to very large (e.g. intra-frame timeseries) dataframes
    def get_run_keys(df):
        ''' Extract (dataset, run) key of each row from dataframe index '''
        keys = [k for k in (Label.DATASET, Label.RUN) if k in df.index.names]
        rk = df.index.droplevel([k for k in df.index.names if k not in keys])
        if isinstance(rk, pd.MultiIndex) and list(rk.names) != keys:
            rk = rk.reorder_levels(keys)
        return rk

    # Get run-level conditions from each stat dataframe (i.e. without frame dimension),
    # evaluated on the first row of each run
    logger.info('generating run-level conditions...')
    runconds, min_ndims, ref_minkey = {}, np.inf, None
    for k, df in dfs.items():
        if Label.FRAME not in df.index.names:
            rk = get_run_keys(df)
            isfirst = ~rk.duplicated()
            runconds[k] = pd.Series(condfunc(df[isfirst]).values, index=rk[isfirst], name='condition')
            if df.index.nlevels < min_ndims:
                min_ndims, ref_minkey = df.index.nlevels, k
    if ref_minkey is None:
        raise ValueError('could not find any condition stats dataframe (i.e. without frame dimension)')

    # Combine run-level conditions across stat dataframes, and check their consistency
    allconds = pd.concat(runconds.values())
    nconds_per_run = allconds.groupby(level=list(allconds.index.names)).nunique()
    if (nconds_per_run > 1).any():
        raise ValueError(
            f'inconsistent conditions across dataframes for runs:\n{nconds_per_run[nconds_per_run > 1]}')
    allconds = allconds[~allconds.index.duplicated()]

    # Get condition: run-index mapper (from stat dataframe with fewest dimensions),
    # and derive new run index for each (dataset, run) key
    mapper = get_run_mapper(runconds[ref_minkey])
    logger.debug(f'run map:\n{pd.Series(mapper)}')
    newruns = allconds.map(mapper)
    if newruns.isna().any():
        raise ValueError(
            f'conditions not found in "{ref_minkey}" reference: {allconds[newruns.isna()].unique()}')
    newruns = newruns.astype(int)

    # For each dataframe
    dfs_out = {}
    for k, df in dfs.items():
        # If timeseries dataframe with number of frames per trial varying across datasets,
        # crop everything to min number of frames per trial
        if Label.FRAME in df.index.names and Label.DATASET in df.index.names:
            idx = df.index
            nframes_per_dataset = (
                pd.Series(np.asarray(idx.codes[idx.names.index(Label.FRAME)]))
                .groupby(np.asarray(idx.codes[idx.names.index(Label.DATASET)]))
                .nunique()
            )
            if nframes_per_dataset.nunique() > 1:
                logger.info(f'cropping "{k}" to {nframes_per_dataset.min()} frames per trial')
                frameslice = get_mux_slice(idx)
                frameslice[idx.names.index(Label.FRAME)] = slice(0, nframes_per_dataset.min() - 1)
                df = df.loc[tuple(frameslice)]

        # Find new run index of each row from its (dataset, run) key
        logger.info(f'updating {k} run index')
        ipos = newruns.index.get_indexer(get_run_keys(df))
        if (ipos == -1).any():
            raise ValueError(f'could not find conditions for some runs of "{k}"')
        newrun = newruns.values[ipos]

        # Update run index level (in place), by replacing its level values and codes
        idx = df.index
        if isinstance(idx, pd.MultiIndex):
            irun = idx.names.index(Label.RUN)
            df.index = (idx
                .set_levels(pd.Index(np.arange(len(mapper))), level=irun, verify_integrity=False)
                .set_codes(newrun, level=irun, verify_integrity=False)
                .remove_unused_levels())
        else:
            df.index = pd.Index(newrun, name=Label.RUN)
        dfs_out[k] = df

        # SANITY CHECK: Check that RUNID column has a unique value for each dataset and run
        if isinstance(df, pd.DataFrame) and Label.RUNID in df.columns:
            nids = df[Label.RUNID].groupby(level=[Label.DATASET, Label.RUN]).nunique()
            if (nids > 1).any():
                raise ValueError(f'found non-unique run IDs for (dataset, run) combinations:\n{nids[nids > 1]}')
    
    # If only one harmonized dataframe, return it
    if len(dfs_out) == 1 and '_' in dfs_out:
        return dfs_out['_']

    # Otherwise, return harmonized dataframes dictionary
    return dfs_out


def highlight_incomplete(x, xref=None):
    if is_iterable(x):
        return [highlight_incomplete(xx, xref=x.max()) for xx in x]
    if np.isnan(x):
        return 'color:red;'
    if xref is not None:
        if x != xref:
            return 'color:orange;'
    return ''


def get_detailed_ROI_count(data, style=False):
    ''' 
    Generate HTML table showing a detailed ROI count per dataset & run,
    along with parameter references 
    
    :param data: multi-dataset experiment stats dataframe
    :return: formatted HTML table
    '''
    # Get detailed ROI count per dataset & run
    ROI_detailed_count = data.groupby([Label.DATASET, Label.RUN]).apply(
        lambda gdata: len(gdata.index.unique(Label.ROI)))
    ROI_detailed_count = ROI_detailed_count.unstack()
    # Add parametric references
    varying_params = get_varying_params(data)
    params_per_run = data[varying_params].groupby(
        [Label.DATASET, Label.RUN]).first().groupby(Label.RUN).max()
    ROI_detailed_count.columns = pd.MultiIndex.from_arrays(
        [ROI_detailed_count.columns, *[params_per_run[col].map('{:02.2f}'.format) for col in params_per_run.columns]])
    # Format if specified
    if style:
        ROI_detailed_count = ROI_detailed_count.T.style.apply(
            highlight_incomplete, axis=1).format('{:.0f}')
    return ROI_detailed_count


def get_detailed_responder_counts(data, normalize=False):
    counts = (data[Label.ROI_RESP_TYPE]
        .groupby([Label.DATASET, Label.ROI])
        .first()
        .groupby(Label.DATASET)
        .value_counts()
        .unstack()
        .fillna(0.)
        .astype(int)
    )
    counts.loc['TOTAL'] = counts.sum()
    totals = counts.sum(axis=1)
    if normalize:
        counts = counts.div(totals, axis=0)
        counts['count'] = totals
    else:
        counts['total'] = totals
    return counts


def get_plot_data(timeseries, stats, fidx, keys=None):
    '''
    Get ready-to-plot dataframe by merging timeseries and stats dataframes
    and adding time information.

    :param timeseries: timeseries dataframe
    :param stats: stats dataframe
    :param keys: list of stats keys to add to timeseries
    :return: merged dataframe 
    '''
    # If no keys are specified, use default ones
    if keys is None:
        keys = Label.MERGE_UPON_PLT
    # Otherwise, make sure that all keys are present in stats
    else:
        keys = as_iterable(keys)
        for k in keys:
            if k not in stats.columns:
                raise ValueError(f'"{k}" not in stats dataframe')
    # Reduce stats dataframe to relevant keys
    stats = stats[keys]

    # Log process
    nstats = len(stats.columns.values)
    statstr = f'{nstats}-column stats' if nstats > 5 else stats.columns.values
    logger.info(f'adding {statstr} information to timeseries...')

    # Merge timeseries and stats dataframes
    plt_data = timeseries.copy()
    expand_and_add(stats, plt_data)

    # Add time information
    add_time_to_table(plt_data, fidx=fidx)

    # Return
    return plt_data


def eta_squared(anova_table):
    '''
    Compute eta-squared (η²) from ANOVA results table.

    :param anova_table: dataFrame containing the ANOVA results.
    :return: series with factor names as keys and eta-squared values as values.
    '''
    # Compute η² for each factor
    e2 = anova_table['sum_sq'] / anova_table['sum_sq'].sum()
    # Add Residual=NaN row for compatibility with ANOVA table 
    e2['Residual'] = np.nan    
    # Return
    return e2


def omega_squared(anova_table):
    '''
    Compute omega-squared (ω²) from ANOVA results table (from Kroes & Finley, 2023).

    :param anova_table: dataFrame containing the ANOVA results.
    :return: series with factor names as keys and omega-squared values as values.
    '''
    # Compute ω² for each factor
    MS_error = anova_table.loc['Residual', 'mean_sq']
    SS_total = anova_table['sum_sq'] + (anova_table['df'] * MS_error)
    w2 = (anova_table['sum_sq'] - (anova_table['df'] * MS_error)) / (SS_total + MS_error)
    # Add Residual=NaN row for compatibility with ANOVA table 
    w2['Residual'] = np.nan
    # Return
    return w2


def parse_factor(key, categorical):
    '''
    Parse factor name and type from key and categorical flag

    :param key: factor key
    :param categorical: whether the factor is categorical
    :return: parsed factor name
    '''
    if is_iterable(key):
        if not is_iterable(categorical):
            raise ValueError('categorical must be a a tuple of booleans')
        if len(key) != len(categorical):
            raise ValueError('key and categorical must have the same length')
        return [parse_factor(k, c) for k, c in zip(key, categorical)]
    if categorical:
        return f'C({key})'
    return key


def anova_formula(ykey, xkey, categorical=True, interaction=False):
    '''
    Generate a formula string for ANOVA analysis

    :param ykey: dependent variable key
    :param xkey: independent variable key
    :param categorical: whether the independent variable is categorical
    :param interaction: whether to include interaction term in the model
    :return: formula string
    '''
    # Make sure xkey and categorical have the same length
    if len(categorical) != len(xkey):
        raise ValueError('xkey and categorical must have the same length')
    # Apply "categorical" tag to specified xkeys
    xkeys = parse_factor(xkey, categorical)
    # Link xkeys with "+" or "*" operator depending on interaction flag
    opstr = ' * ' if interaction else ' + '
    xstr = opstr.join(xkeys)
    # Construct and return formula
    return f'{ykey} ~ {xstr}'


def anova(data, ykey, xkey, categorical=True, typ=1, interaction=False, full_output=False, gby=None, verbose=True):
    '''
    Wrapper around the statsmodels ANOVA functions to perform a 1 or 2-way
    ANOVA to assess whether a dependent variable is dependent
    on two given independent variables (i.e. group, factor).

    :param data: pandas dataframe
    :param xkey: name of column(s) (or index dimension(s)) containing the independent variable(s)
    :param ykey: name of column containing the dependent variable
    :param categorical: scalar or 2-tuple of booleans indicating whether the independent variables are categorical (default: True)
    :param typ: type of ANOVA to perform (default: 2)
    :param interaction: whether to include interaction term in the model
    :param gby: grouping variables
    :param full_output: whether to return full ANOVA table or just the p-values
    :param verbose: whether to print out results
    :return: p-values for dependency of y on factor(s) and their interaction, or full ANOVA table
    '''
    # Cast xkey and categorical to lists if not already
    xkey = as_iterable(xkey)
    # Check that number of independent variables is <= 2
    if len(xkey) > 2:
        raise ValueError('ANOVA currently supports maximum 2 independent variables')
    # If categorical is a scalar, apply it to all independent variables
    if not is_iterable(categorical):
        categorical = (categorical,) * len(xkey)
    # Otherwise, check that xkey and categorical have the same length
    elif len(xkey) != len(categorical):
        raise ValueError('xkey and categorical must have the same length')
    # Check that categorical is a tuple of booleans
    if not all(isinstance(c, bool) for c in categorical):
        raise ValueError('categorical must be a scalar or a tuple of booleans')

    # Log process, if requested
    if verbose:
        formula = anova_formula(
            ykey, xkey, categorical=categorical, interaction=interaction)
        s = f'performing "{formula}" type {typ} ANOVA'
        if gby is not None:
            s = f'{s} across {gby}'
        logger.info(s)
    
    # If gby is specified, apply 2-way ANOVA to each group
    if gby is not None:
        out = {}
        for glabel, gdata in tqdm(data.groupby(gby)):
            out[glabel] = anova(
                gdata, ykey, xkey, 
                categorical=categorical, typ=typ, interaction=interaction, 
                full_output=full_output, verbose=False)
        return pd.concat(
            out, 
            axis=0,
            names=gby,
            keys=out.keys(),
        )

    # Define placeholders for dependent and independent variables to ensure compatibility
    # with statsmodels formula API
    xplaceholders = [f'x{i}' for i in range(len(xkey))]
    yplaceholder = 'y'
    col_mapper = {xk: xp for xk, xp in zip(xkey, xplaceholders)}
    col_mapper[ykey] = yplaceholder

    # Extract and rename columns of interest
    data = data.reset_index()[[*xkey, ykey]].rename(columns=col_mapper)

    # Construct placeholder formula
    placeholder_formula = anova_formula(
        yplaceholder, xplaceholders, categorical=categorical, interaction=interaction)

    # Construct OLS model with data
    model = ols(placeholder_formula, data=data).fit()

    # Extract results table for appropriate ANOVA type
    anova_table = sm.stats.anova_lm(model, typ=typ)
    anova_table.index.name = 'factor'
    
    # Construct factors mapper 
    factor_mapper = dict(zip(
        parse_factor(xkey, categorical), parse_factor(xplaceholders, categorical)))
    if interaction:
        factor_mapper[':'.join(factor_mapper.keys())] = ':'.join(factor_mapper.values())

    # Rename factor rows
    anova_table = anova_table.rename(index={v: k for k, v in factor_mapper.items()})

    # If full output requested, add effect size columns
    if full_output:
        anova_table['η²'] = eta_squared(anova_table)
        if 'mean_sq' in anova_table.columns:
            anova_table['ω²'] = omega_squared(anova_table)
    
    # Rename some table columns for compatibility with other statistical tests
    anova_table = anova_table.rename(columns={
        'sum_sq': 'SS',
        'PR(>F)': 'p-value'
    })
    
    # Return
    if full_output:
        return anova_table
    else:
        pval = anova_table['p-value'].drop('Residual')
        if len(pval) == 1:
            pval = pval.iloc[0]
        return pval


def sum_of_square_devs(x):
    return ((x - x.mean())**2).sum()


def get_crossdataset_average(data, xkey, ykey=None, hue=None, weighted=True, errprop='intra',
                             add_global_avg=False):
    '''
    Average data output variable(s) across datasets for each value of an (or a combination of) input variable(s).
    
    :param data: multi-dataset dataframe
    :param xkey: name(s) of input variable(s) whose values determine aggregation groups
    :param ykey (optional): name of output variable(s) to average. If not provided, all output variables will be considered.
    :param hue: additional aggregation groups
    :param weighted: whether to compute a weighted-average based on the number of ROIs per dataset, or not
    :param errprop: whether to compute standard errors between datasets or to propagate it from each dataset
    :return: aggregated dataframe with mean and propagated sem columns for each considered output variable 
    '''
    if hue is not None and add_global_avg:
        out_by_hue = get_crossdataset_average(
            data, xkey, ykey=ykey, hue=hue, weighted=weighted, errprop=errprop, add_global_avg=False)
        out_avg = get_crossdataset_average(
            data, xkey, ykey=ykey, hue=None, weighted=weighted, errprop=errprop, add_global_avg=False)
        outlevels = out_avg.index.names
        out_avg[hue] = 'all'
        out_avg = out_avg.set_index(hue, append=True).reorder_levels([hue, *outlevels])
        return pd.concat([out_by_hue, out_avg], axis=0)

    # Format input
    xkey = as_iterable(xkey)

    # Log process
    desc = 'computing'
    if weighted:
        desc = f'{desc} ROI-weighted'
    ss = 'dataframe' if (ykey is None or len(as_iterable(ykey)) > 1) else f'"{ykey}" series'
    xkey_str = ' & '.join(xkey)
    logger.info(
        f'{desc} average of ({describe_dataframe_index(data)}) {ss} across {xkey_str}...')

    # Gather samples collection for counts
    countgby = xkey + [Label.DATASET]
    if weighted:
        countgby.append(Label.ROI)
    samples = data.groupby(countgby).first()
    
    # Compute number of samples per group
    nsamples = (samples
        .groupby(xkey + [Label.DATASET])
        .count().iloc[:, 0]
        .rename('counts')
    )

    # Compute associated weights per dataset, for each input value
    ntot = nsamples.groupby(xkey).sum()
    weightsperdataset = nsamples / ntot

    # Derive grouping categories (besides dataset): (hue,) and input value(s)
    gby = []
    if hue is not None:
        gby.append(hue)
    gby = gby + xkey

    # Groupby by dataset and grouping categories
    groups = data.groupby([Label.DATASET] + gby)

    # Identify columns that display intra-group variation and not
    maxnvalspercat = (
        groups.first()  # Take first row for each group
        .groupby(gby).nunique()  # Count number of unique values across datasets for each group
        .max(axis=0)  # Take group with max count, for each column
    )
    constkeys = maxnvalspercat[maxnvalspercat == 1].index.values
    varkeys = maxnvalspercat[maxnvalspercat > 1].index.values
    
    # Restrict varying columns to float types only
    float_columns = data.select_dtypes(include=['float64']).columns.values
    varkeys = list(set(varkeys).intersection(set(float_columns)))
    
    # If output key not specified, assign all varying columns
    if ykey is None:
        ykey = varkeys
    ykey = as_iterable(ykey)
    
    # Initialize weighted average dataframe with constant columns
    wdata = (groups[constkeys]  # Select constant columns
        .first()  # Get first value of each group
        .groupby(gby).first()  # Remove dataset dimension 
    )
    
    # Add counts column
    if hue is not None:
        # If hue provided, add counts per hue
        countsperhue = samples.groupby(hue).count().iloc[:, 0].rename('counts')
        wdata['count'] = wdata.index.get_level_values(hue).map(countsperhue)
    else:
        # Otherwise, add constant count
        wdata['count'] = len(samples)
    
    # For each output key
    for yk in ykey:
        # Compute means and standard errors (across ROIs) for each group
        means = groups[yk].mean()
        sems = groups[yk].sem()

        # Compute weighted mean across datasets
        mean = (
            (weightsperdataset * means)  # Muliply means by dataset weights
            .groupby(gby).sum()  # Sum across datasets
            .rename('mean')
        )

        # If error propagation is required
        if errprop is not None:
            # If global error must be propagated from SEs in each dataset
            if errprop == 'intra':     
                sem = np.sqrt(
                    (weightsperdataset * sems**2)  # Muliply squared standard errors by dataset weights
                    .groupby(gby).sum()  # Sum across datasets
                    .rename('sem')
                )  # Take square root of sum (propagated SE = weighted RMS of SEs)
            elif errprop == 'inter':
                # Compute standard error between hues for each input
                sem = (means
                    .groupby(gby).sem()  # Compute SE between means of each dataset 
                    .rename('sem')
                )
            else:
                raise ValueError(f'unknown error propagation mode: "{errprop}"')

            # Concatenate outputs, and add prefix
            ykey_wdata = pd.concat([mean, sem], axis=1)
            ykey_wdata = ykey_wdata.add_prefix(f'{yk} - ')
        
        # Otherwise, just add mean
        else:
            ykey_wdata = mean.rename(yk).to_frame()

        # Add outputs to weighted average dataframe
        wdata = pd.concat([wdata, ykey_wdata], axis=1)
    
    # Sort output dataframe by xkey value
    wdata = wdata.sort_values(xkey)

    # If xkey not in original index, move it out of output index 
    for k in xkey:
        if k not in data.index.names:
            wdata = wdata.reset_index(k)
    
    # Return weighted average data
    return wdata


def get_propagg_keys(y):
    ''' 
    Get propagated average and standard error keys for an input key
    
    :param y: input key
    :return: propagated average and standard error keys
    '''
    return f'{y} - mean', f'{y} - sem'


def interpolate_2d_map(df, xkey, ykey, outkey, dx=None, dy=None, method='linear'):
    '''
    Interpolate 2D map of sparse output metrics along X and Y dimensions
    
    :param df: input dataframe
    :param xkey: name of x-coordinates column
    :param ykey: name of y-coordinates column
    :param outkey: name of output metrics column
    :param dx: step size between interpolated coordinates in x-range (mm)
    :param dy: step size between interpolated coordinates in y-range (mm)
    :param method: type of interpolation (default = "linear")
    :return: 3-tuple with:
        - x-range vector
        - y-range vector
        - 2D XY grid of interpolated values
    '''
    # Extract XY points
    xp, yp = df[xkey].values, df[ykey].values
    points = np.vstack((xp, yp)).T
    # Generate range x and y vectors
    if dx is None:
        dx = np.diff(np.sort(np.unique(xp))).mean()
    else:
        if np.mod(np.ptp(xp) / dx, 1) != 0:
            raise ValueError(
                f'invalid x step size ({dx}): should be an integer divider of x range ({np.ptp(xp)})')
    if dy is None:
        dy = np.diff(np.sort(np.unique(yp))).mean()
    else:
        if np.mod(np.ptp(yp) / dy, 1) != 0:
            raise ValueError(
                f'invalid y step size ({dy}): should be an integer divider of y range ({np.ptp(yp)})')
    xrange = np.arange(xp.min(), xp.max() + dx, dx)
    yrange = np.arange(yp.min(), yp.max() + dy, dy)
    # Generate associated interpolation meshgrid
    X, Y = np.meshgrid(xrange, yrange, indexing='ij')
    xi = np.vstack((X.ravel(), Y.ravel())).T
    # Interpolate data & reshape into XY array
    interp_values = griddata(points, df[outkey].values, xi, method=method)
    interp_map = interp_values.reshape(xrange.size, yrange.size)
    # Return outputs
    return xrange, yrange, interp_map


def align_at(s, iframe):
    ''' 
    Align all traces of a series at a specific index (or index slice average)

    :param s: input multi-index series
    :param iframe: frame index (or index slice) at which to align traces
    :return: aligned series
    '''
    if isinstance(s, pd.DataFrame):
        return s.apply(lambda x: align_at(x, iframe))
    if isinstance(iframe, slice):
        fstr = f'average of frames {iframe.start} - {iframe.stop - 1}'
    else:
        fstr = f'frame {iframe}'
    logger.info(f'aligning {s.name} traces at {fstr}...')
    s_iframe = s.loc[slice_last_dim(s.index, iframe)]
    if Label.FRAME in s_iframe.index.names:
        levels = list(s_iframe.index.names)[:-1]
        s_iframe = s_iframe.groupby(levels).mean()
    return s - s_iframe


def get_cumulative_frame_index(mux):
    ''' Get cumulative frame index across trials for trial-frame multi-index '''
    itrial = mux.get_level_values(Label.TRIAL)
    iframe = mux.get_level_values(Label.FRAME)
    nframes_per_trial = iframe.max() + 1
    return (itrial * nframes_per_trial) + iframe


def get_quantile_index(s, **kwargs):
    return np.abs(s - s.median(**kwargs)).idxmin()


def offset_per_dataset(s, rel_offset=.5):
    ''' 
    Offset values to clearly separate datasets
    for visualization purposes.
    
    :param s: multi-index experiment series
    :param rel_offset: relative offset (in units of standard deviations) to apply to each dataset
    :return: dataframe with column offset dataset
    '''
    # Determine absolute offset of each dataset
    offset_factor = s.std() * rel_offset
    datasets = s.index.unique(Label.DATASET)
    offsets = pd.Series(
        data=-np.arange(len(datasets)) * offset_factor,
        index=datasets)
    # Apply offsets and return    
    def offset_func(ss):
        idx = ss.index.unique(Label.DATASET)[0]
        offset = offsets.loc[idx]
        return ss + offset
    return s.groupby(Label.DATASET).transform(offset_func)


def exclude_outliers(data, ykey, k=10):
    '''
    Exclude data points falling outside of median +/- k * stdev variation range

    :param stats: experiment statistics dataframe
    :param timeseries: experiment timeseries dataframe
    :param ykey: name of statistics variable of interest
    :param k: standard deviation multiplication factor determining range boundaries 
    :return: data subset of samples with ykey falling within median +/- k * stdev
    '''
    if k is None:
        return data
    y = data[ykey]
    ntot = len(data)
    mu, sig = y.median(), y.std()
    bounds = (mu - sig * k, mu + sig * k)
    iswithin = np.logical_and(y > bounds[0], y < bounds[1])
    nexc = ntot - iswithin.sum()
    bounds_str = ', '.join([f'{x:.2f}' for x in bounds])
    logger.info(
        f'excluded {nexc}/{ntot} ({nexc/ntot * 1e2:.1f} %) samples falling outside [{bounds_str}] interval')
    return data[iswithin]


def tmean(x):
    ''' 
    Estimate mean by fitting t-distribution to sample distribution
    
    :param x: input distribution
    :return: estimated mean
    '''
    return tstats.fit(x)[-2]


def get_power_spectrum(y, fs, method='welch', scaling='spectrum', remove_dc=True, 
                       normalize=False, add_db=True, add_suffix=False, **kwargs):
    '''
    Compute signal power spectrum and return it as a dataframe
    
    :param y: input signal
    :param fs: sampling frequency
    :param method: method to use for power spectrum estimation
    :param scaling: whether to return raw power spectrum ("spectrum") of power spectral density ("density")
    :param remove_dc: whether to remove DC component from signal before computing power spectrum
    :param normalize: whether to normalize power spectrum to its maximal value
    :param add_db: whether to add a column with power spectrum in dB
    :param add_suffix: whether to add variable suffix to the output power spectrum column 
    :param kwargs: additional arguments to spectrum estimation function
    :return: dataframe with frequency and power spectrum columns
    '''
    # If input is a dataframe, 
    if isinstance(y, pd.DataFrame):
        # Apply function to each column, and concatenate results
        out = pd.concat([
            get_power_spectrum(
                y[k], fs, method=method, scaling=scaling, remove_dc=remove_dc,
                normalize=normalize, add_db=add_db, add_suffix=True, **kwargs)
            for k in y], 
            axis=1)
        # Remove duplicate frequency columns and return
        return out.loc[:,~out.columns.duplicated()]

    # Determine number of samples
    nsamples = len(y)

    # Determine power spectrum output column name, and convert to numpy array if necessary
    spname = Label.PSPECTRUM
    if scaling == 'density':
        spname = f'{spname} density'
    if isinstance(y, pd.Series):
        if add_suffix and y.name is not None:
            spname = f'{y.name} {spname}'
        y = y.values

    # Mean-rectify signal to remove DC spectrum component, if requested
    if remove_dc:
        y -= y.mean()
    
    # Compute power spectrum with appropriate method
    if method == 'fft':
        # standard FFT method
        freqs = np.fft.rfftfreq(nsamples, d=1 / fs)
        yfft = np.fft.rfft(y)
        Pxx_spec = np.abs(yfft)**2
        if scaling == 'density':
            Pxx_spec /= nsamples
    elif method == 'stft':
        # short-time Fourier transform method
        freqs, _, Zxx = stft(y, fs=fs, **kwargs)
        Pxx_spec = np.mean(np.abs(Zxx)**2, axis=1)
        if scaling == 'density':
            Pxx_spec /= nsamples
    elif method == 'welch':
        # Welch's method
        freqs, Pxx_spec = welch(y, fs=fs, scaling=scaling, **kwargs)
    elif method == 'periodogram':
        # standard periodogram method
        freqs, Pxx_spec = periodogram(y, fs=fs, scaling=scaling, **kwargs)
    else:
        # Determine PSD kwargs for Spectrum package methods
        PSD_kwargs = dict(
            sampling=fs,
            scale_by_freq=False,
            **kwargs)

        if method == 'pma':
            # MA model
            pobj = spectrum.pma(y, 64, 128, **PSD_kwargs)
        elif method == 'pyule':
            # Yule Walker method
            pobj = spectrum.pyule(y, 7, **PSD_kwargs) 
        elif method == 'pburg':
            # Burg method
            pobj = spectrum.pburg(y, 7, **PSD_kwargs)
        elif method == 'pcovar':
            # covar method
            pobj = spectrum.pcovar(y, 7, **PSD_kwargs)
        elif method == 'pmodcovar':
            # mod covar method
            pobj = spectrum.pmodcovar(y, 7, **PSD_kwargs)
        elif method == 'pcorrelogram':
            # correlogram method
            pobj = spectrum.pcorrelogram(y, lag=60, **PSD_kwargs)
        elif method == 'pminvar':
            # minvar method
            pobj = spectrum.pminvar(y, 7, **PSD_kwargs)
        elif method == 'pmusic':
            # MUSIC method
            pobj = spectrum.pmusic(y, 10, NSIG=4, **PSD_kwargs)
        elif method == 'pev':
            # Eigenvalues method
            pobj = spectrum.pev(y, 10, 4, **PSD_kwargs)
        elif method == 'mtaper':
            # Multi-taper method
            pobj = spectrum.MultiTapering(y, NW=4.5, **PSD_kwargs)()
        else:
            # Unknown method
            raise ValueError(f'unknown spectrum estimation method "{method}"')

        # Extract frequency and power spectrum density from object  
        freqs, Pxx_spec = np.array(pobj.frequencies()), pobj.psd

        # Scale power spectrum if requested
        if scaling == 'spectrum':
            Pxx_spec *= nsamples
    
    # Normalize power spectrum if requested
    if normalize:
        Pxx_spec /= Pxx_spec.max()
    
    # Assemble as two-column dataframe
    df = pd.DataFrame({
        Label.FREQ: freqs,
        spname: Pxx_spec
    })

    # Convert to dB if requested
    if add_db:
        df[f'{spname} (dB)'] = 10 * np.log10(df[spname])
    
    # Set index name
    df.index.name = 'freq index'

    # Return
    return df


def get_offsets_by(s, by, y=None, rel_gap=.2, ascending=True, match_idx=False, verbose=True):
    ''' 
    Compute offsets to enable data separation between categories
    
    :param s: multi-indexed pandas Series
    :param by: name of separation variable in multi-index
    :param y: name of variable(s) to compute offsets for
    :param rel_gap: relative offset gap (w.r.t. mean variation range)
    :param ascending: whether offset should be ascending or descending
    :param match_idx: whether to expand offsets to match original index size
    :return: Series of offsets per category
    '''
    # Save original index names
    org_idx_names = s.index.names

    # Cast offset variable as iterable
    by = as_iterable(by)

    # Append grouping variable(s) to index (if not already there)
    for b in by:
        if b not in s.index.names:
            if isinstance(s, pd.DataFrame) and b in s.columns:
                s = s.set_index(b, append=True)
            else:
                raise ValueError(f'grouping variable "{b}" not found in index')
    
    # If input is dataframe, restrict to column(s) of interest and add axis to operations
    kwargs = {}
    if isinstance(s, pd.DataFrame) and y is not None:
        s = s[as_iterable(y)]
        kwargs['axis'] = 0

    # Log process
    if verbose:
        logger.info(f'computing offsets by {", ".join(by)}')

    # Compute data variation range for each category
    yranges = s.groupby(by).apply(np.ptp, **kwargs)

    # Compute associated gap from mean variation range, and add to ranges
    ygap = rel_gap * yranges.mean(**kwargs)
    yranges += ygap
    
    # Compute offset as cumulative sum of ranges + gap
    yoffsets = yranges.cumsum(**kwargs)
    
    # If descending offset, adjust sign
    if not ascending:
        yoffsets = -yoffsets
    
    # If specified, expand offsets series to match original index size
    if match_idx:
        extra_mux_levels = list(filter(lambda x: x not in as_iterable(by), s.index.names))
        if len(extra_mux_levels) > 0:
            yoffsets = free_expand(yoffsets, s, verbose=verbose)
    
    # Remove grouping variable that are not in original index from offsets index
    for b in by:
        # If variable not in index, remove it from offsets index
        if b not in org_idx_names:
            yoffsets = yoffsets.droplevel(by)

    # Return offsets
    return yoffsets


def offset_by(s, by, **kwargs):
    ''' 
    Offset series according to some index level
    
    :param s: pandas Series
    :param by: offseting categorical variable 
    :return: offseted series
    '''
    # Compute and add vertical offsets to y column
    return s + get_offsets_by(s, by, match_idx=True, **kwargs)


def get_responders_counts(data, xkey, units=None, normalize=False):
    '''
    Count the number of responder cells per condition
    
    :param data: statistics dataframe
    :param xkey: input variable
    :param units: extra grouping variables
    :param normalize: whether to normalize counts per group
    :return: dataframe of responder counts (or proportion) per group
    '''
    # Restrict data to input parameter dependency range
    data = get_xdep_data(data, xkey)
    # Add extra grouping variables, if any
    groupby = [xkey]
    if units is not None:
        if isinstance(units, list):
            groupby = groupby + units
        else:
            groupby.append(units)
    # Count number of responses of each type, for each grouping variables combination
    resp_counts = (data
        .groupby(groupby)[Label.RESP_TYPE]
        .value_counts()
        .unstack()
        .fillna(0.)
        .astype(int)
    )
    # Add total count column
    resp_counts['total'] = resp_counts.sum(axis=1)
    # If normalization specified
    if normalize:
        # Convert to proportions
        resp_props = resp_counts.div(resp_counts['total'], axis=0)
        resp_props['count'] = resp_counts['total']
        del resp_props['total']
        # Compute weights per input level
        resp_props['weight'] = (
            resp_props['count']
            .groupby(xkey)
            .transform(lambda s: s / s.sum())
        )
        # Return proportions
        return resp_props
    else:
        # Otherwise, return counts
        return resp_counts


def apply_test(data, groupby, testfunc, pthr=0.05):
    ''' Apply statistical test '''
    testres = data.groupby(groupby).agg(testfunc)
    testres = pd.DataFrame(
        testres.tolist(), columns=['stat', 'pval'], index=testres.index)
    testres['H0'] = testres['pval'] >= pthr
    return testres


def get_rtype_fractions_per_ROI(data, return_nconds=False):
    ''' 
    Get the fraction of response type over all relevant conditions, per ROI
    
    :param data: multi-index (ROI, run) stats dataframe
    :param return_nconds (default=False): whether to return the number of conditions used for classification
    :return: ROI stats dataframe 
    '''
    # Determine grouping variable(s) based on input index dimensions
    if Label.DATASET in data.index.names:
        gby = [Label.DATASET, Label.ROI]
    else:
        gby = Label.ROI
    
    # Save original ROIs list
    org_ROIs = data.groupby(gby).first().index.unique()

    # Filter data to only conditions with ISPTA values above certain threshold
    classification_data = data.loc[data[Label.ISPTA] > ISPTA_THR, :]

    # Compute number of conditions used for classification
    nconds = len(classification_data.index.unique(Label.RUN))

    # Compute response type fractions
    logger.info(f'computing fraction of response occurence per ROI over {nconds} "strong ISPTA" conditions...')
    roistats = (
        classification_data[Label.RESP_TYPE]
        .groupby(gby)
        .value_counts(normalize=True)
        .unstack()
        .fillna(0.)
    )

    # Extract ROIs list after filtering and conditioning
    filt_ROIs = roistats.index.unique()

    # Add "zero" fractions for ROIs that were filtered out by ISPTA criterion
    missing_ROIs = list(set(org_ROIs) - set(filt_ROIs))
    if len(missing_ROIs) > 0:
        logger.info(
            f'adding blank (0.) proportions for ROIs filtered out by ISPTA criterion {missing_ROIs}...')
        for ROI in missing_ROIs:
            roistats.loc[ROI, :] = 0.
    
    # Return output(s)
    if return_nconds:
        return roistats, nconds
    else:
        return roistats


def mylinregress(x, y, robust=False, intercept=True, return_model=False):
    '''
    Perform robust or standard linear regression between 2 1D arrays

    :param x: independent variable
    :param y: dependent variable
    :param robust: whether to perform robust linear regression
    :param intercept: whether to fit with or without intercept
    :param return_model: whether to return the model object 
        in addition to fit output (default = False)
    :return: fit output as a pandas Series, and optionally the model object
    '''
    # If intercept requested, add constant to input vector
    if intercept:
        x = sm.add_constant(x)
    
    # Construct OLS or RLM linear regression model, depending on "robust" flag
    if robust:
        model = sm.RLM(y, x)
    else:
        model = sm.OLS(y, x)

    # Fit model
    fit = model.fit()

    # Create fit output series
    fit_output = pd.Series(dtype=np.float64)

    # Extract fit parameters (slope and intercept)
    slopeidx = 0
    if intercept:
        fit_output['intercept'] = fit.params[0]
        slopeidx = 1
    else:
        fit_output['intercept'] = 0.
    fit_output['slope'] = fit.params[slopeidx]

    # Extract associated p-value for the slope
    fit_output['pval'] = fit.pvalues[slopeidx]

    # If OLM, extract R-squared value
    if not robust:
        fit_output['r2'] = fit.rsquared
    # Otherwise, compute R-squared value manually
    else:
        fit_output['r2'] = rsquared(y, fit.predict(x))

    # If specified, return fit output and model object
    if return_model:
        return fit_output, fit
    # Otherwise, return fit output
    else:
        return fit_output


def apply_linregress(df, xkey=Label.TRIAL, ykey=None, **kwargs):
    ''' 
    Apply linear regression between two column series

    :param df: input pandas Dataframe / Series object
    :param xkey: name of column / index dimension to use as input vector
    :param ykey: name of column to use as output vector (optional for series)
    :param robust: whether to use robust regression
    :return: pandas Series with regression output metrics 
    '''
    # Extract input vector
    if xkey in df.index.names:
        x = df.index.get_level_values(xkey)
    else:
        if isinstance(df, pd.Series):
            raise ValueError('xkey must be an index dimension for Series inputs')
        x = df[xkey].values
    
    # Extract output vector
    if isinstance(df, pd.Series):
        y = df.values
    else:
        if ykey is None:
            raise ValueError('ykey must be specified for DataFrame inputs')
        y = df[ykey].values
    
    return mylinregress(x, y, **kwargs)


def assess_significance(data, pthr, pval_key='pval', sign_key=None):
    '''
    Categorize responses by comparing p-values to a significance threshold, 
    and adding a potential "sign" measure to the output 
    '''
    sig = data[pval_key] < pthr
    if sign_key is not None:
        sig = (sig * np.sign(data[sign_key])).astype(int)
    return sig


def classify_ROIs(data, directional=False, return_nconds=False):
    ''' 
    Classify ROIs based on fraction of each response type across experiment
    
    :param data: trial-aggragated stats dataframe
    :param directional: whether to use uni-directional (i.e., weak vs. positive) classification 
        of tertiary (weak, positive, negative) classification
    :param return_nconds: whether to return the number of conditions used for classification
    :return: ROI classification stats dataframe
    '''
    # Compute fraction of response occurence in "strong" ISPTA conditions, for each ROI
    roistats, nconds = get_rtype_fractions_per_ROI(data, return_nconds=True)

    # Classify ROIs based on proportion of conditions in each response type
    logger.info('classiying ROIs as a function of their response occurence fractions...')

    # Add missing type columns filled with zeros 
    if 'weak' not in roistats.columns:
        roistats['weak'] = 0.
    if 'positive' not in roistats.columns:
        logger.warning('no positive responses found')
        roistats['positive'] = 0.
    if not directional and 'negative' not in roistats.columns:
        logger.warning('no negative responses found')
        roistats['negative'] = 0.

    # Extract non-weak response type with highest occurence frequency, for each ROI
    nonweakresps = (roistats
        .drop('weak', axis=1)
        .agg(['idxmax', 'max'], axis=1)
    )

    # Assess whether these occurence frequencies are above defined threshold
    isbignonweakfrac = nonweakresps['max'] >= PROP_CONDS_THR

    # Classify ROIs based on their response fractions
    roistats[Label.ROI_RESP_TYPE] = 'weak'
    roistats.loc[isbignonweakfrac, Label.ROI_RESP_TYPE] = nonweakresps.loc[isbignonweakfrac, 'idxmax']

    # Return output(s)
    if return_nconds:
        return roistats, nconds
    else:
        return roistats


def get_varying_params(data, add_indirect=False):
    '''
    Extract varying stimulation parameters from multi-index stats dataframe

    :param data: multi-index stats dataframe
    :param add_indirect: whether to add indirect parameters (e.g., ISPPA, ISPTA) to the list of varying parameters
    :return: list of varying stimulation parameters
    '''
    # Extract candidate parameters
    candidate_params = DIRECT_STIM_PARAMS.copy()
    if add_indirect:
        candidate_params = candidate_params + INDIRECT_STIM_PARAMS.copy()

    # Restrict to those that are present in the dataset
    candidate_params = [k for k in candidate_params if k in data.columns]

    # Extract parameters that vary across the dataset
    nvals_per_col = data[candidate_params].nunique()
    varying_params = nvals_per_col[nvals_per_col > 1].index.values.tolist()

    # Return list of varying parameters that are present in the dataset
    return varying_params


def get_params_by_run(data, extra_dims=None):
    ''' 
    Get parameters by run
    
    :param data: multi-index stats dataframe
    :param extra_dims (optional): extra index dimensions to conserve in output
    :return: dataframe with parameters by run (and potential extra dimensions)
    '''
    # Check that run is in data index
    if Label.RUN not in data.index.names:
        raise ValueError(f'"{Label.RUN}" not found in index dimensions')
    gby = [Label.RUN]

    # Check validity of extra dimensions if any
    if extra_dims is not None:
        if isinstance(extra_dims, str):
            extra_dims = [extra_dims]
        for d in extra_dims:
            if d not in data.index.names:
                raise ValueError(f'"{d}" not found in index dimensions')
        # Add extra dimensions to groupby list, in same order as in original index
        gby = gby + extra_dims
        gby = list(filter(lambda x: x in gby, data.index.names))

    # Extract varying parameters as input keys (besides run and extra dimensions)
    inputkeys = get_varying_params(data, add_indirect=True)
    
    # Extract first value of each parameter for each group
    first_params_by_run = data[inputkeys].groupby(gby).first()

    # Return
    return first_params_by_run


def get_unified_condition_key(data):
    '''
    Get a single string representation of all the keys in a dataframe.

    :param data: a pandas DataFrame object representing the info table
    :return: a single string representation of all the keys in the dataframe
    '''
    repr = []
    for k in data.columns:
        try:
            name, _ = parse_label(k)
        except ValueError:
            name = k
        repr.append(name)
    return ', '.join(repr)


def get_unified_condition_value(s, sep=', '):
    ''' 
    Get a single string representation of all the values in a series.
    
    :param s: a pandas Series object representing a row of the info table
    :return: a single string representation of all the values in the series
    '''
    repr = []
    for k, v in s.items():
        try:
            _, unit = parse_label(k)
        except ValueError:
            unit = ''
        repr.append(f'{v}{unit}')
    return sep.join(repr)


def get_unified_condition_values(data, **kwargs):
    '''
    Get a single string representation of all the values in a dataframe.
    :param data: a pandas DataFrame object representing the info table
    :return: a single string representation of all the values in the dataframe
    '''
    return data.apply(lambda df: get_unified_condition_value(df, **kwargs), axis=1)


def find_in_dataframe(df, key):
    ''' Find a column in a dataframe, be it in index or as a data column '''
    if key in df.index.names:
        return df.index.get_level_values(key)
    else:
        return df[key]


def free_expand(s, ref_df, verbose=True):
    '''
    Expand series (or dataframe) to a higher-dimensional dataframe, i.e. assign to each
    reference row the input value whose index matches the reference row's values along
    the input index dimensions (found in either the reference index or its columns).

    :param s: input pandas Series or DataFrame object, with unique index
    :param ref_df: reference dataframe to match index dimensions to
    :param verbose: whether to log process
    :return: expanded pandas Series (or DataFrame) object, with same index (and row order) as
        reference dataframe. Reference rows with null keys are assigned NaN values.
    '''
    if verbose:
        # Log process
        s_desc = describe_dataframe_index(s)
        if isinstance(s, pd.Series):
            s_desc = f'({s_desc}) "{s.name}" series'
        elif isinstance(s, pd.DataFrame):
            s_desc = f'({s_desc}) input dataframe'
        ref_desc = f'({describe_dataframe_index(ref_df)}) reference dataframe'
        logger.info(f'expanding {s_desc} to match {ref_desc}')

    # Check input index uniqueness
    if not s.index.is_unique:
        raise ValueError('cannot expand input with duplicate index entries')

    # Extract key of each reference row along input index dimensions (in input level order),
    # from reference index levels or data columns
    gby = list(s.index.names)
    if all(k in ref_df.index.names for k in gby):
        refkeys = ref_df.index.droplevel([k for k in ref_df.index.names if k not in gby])
        if isinstance(refkeys, pd.MultiIndex) and list(refkeys.names) != gby:
            refkeys = refkeys.reorder_levels(gby)
    else:
        arrays = [np.asarray(find_in_dataframe(ref_df, k)) for k in gby]
        if len(gby) > 1:
            refkeys = pd.MultiIndex.from_arrays(arrays, names=gby)
        else:
            refkeys = pd.Index(arrays[0], name=gby[0])

    # Find position of each reference key in input index (vectorized hash lookup)
    ipos = s.index.get_indexer(refkeys)

    # Identify reference rows with null keys (expanded as NaN), and raise error for other unmatched keys
    if isinstance(refkeys, pd.MultiIndex):
        isnull = np.any([np.asarray(c) == -1 for c in refkeys.codes], axis=0)
    else:
        isnull = np.asarray(refkeys.isna())
    ismissing = ipos == -1
    if (ismissing & ~isnull).any():
        missing = refkeys[ismissing & ~isnull].unique()
        raise KeyError(f'{len(missing)} reference key(s) not found in input index, e.g. {list(missing[:3])}')

    # Take input values at matched positions, assign NaN to null keys, and set reference index
    out = s.iloc[np.where(ismissing, 0, ipos)]
    if ismissing.any():
        out = out.copy()
        out.iloc[ismissing] = np.nan
    out.index = ref_df.index
    return out


def free_expand_and_add(smalldf, largedf, prefix=None):
    '''
    Expand dataframe to match a higher-dimensional dataframe (see free_expand), and add its
    columns to that dataframe.

    :param smalldf: dataframe to expand
    :param largedf: reference dataframe, to which expanded columns are added (in place)
    :param prefix (optional): prefix to add to expanded column names
    :return: reference dataframe with added columns
    '''
    exp_smalldf = free_expand(smalldf, largedf)
    if prefix is not None:
        exp_smalldf = exp_smalldf.add_prefix(prefix)
    # Assign by position (expanded data shares the reference row order)
    for k in exp_smalldf:
        largedf[k] = exp_smalldf[k].values
    return largedf


def get_popavg_data(data, ykey=None):
    '''
    Compute population-average data
    
    :param data: multi-index stats dataframe
    :param ykey (optional): output column to average
    :return: population average stats dataframe
    '''
    # Extract grouping variables and group data accordingly
    gby = list(data.index.names)
    iroi = gby.index(Label.ROI)
    del gby[iroi]
    gby_str = '(' + ', '.join(gby) + ')'
    ykey_str = ykey + ' ' if ykey is not None else ''
    logger.info(f'computing {ykey_str}population average data across {gby_str}...')
    groups = data.groupby(gby)

    # Identify columns that vary across ROIs or not
    maxnvalspercat = groups.nunique().max(axis=0)
    constkeys = maxnvalspercat[maxnvalspercat == 1].index.values
    varkeys = maxnvalspercat[maxnvalspercat > 1].index.values

    # Remove object-typed columns from variable columns, if any
    objcols = data.dtypes[data.dtypes == object].index.values
    objvarkeys = list(set(varkeys).intersection(set(objcols)))
    if len(objvarkeys) > 0:
        logger.warning(f'ignoring object-typed columns {objvarkeys} in population average data')    
        varkeys = [k for k in varkeys if k not in objcols]

    if ykey is not None:
        varkeys = list(set(varkeys).intersection(as_iterable(ykey)))

    # Compute population-average dataframe 
    return pd.concat([
        groups[constkeys].first(),  # constant columns: first value of each group 
        groups[varkeys].mean()  # variable columns: mean of each group
    ], axis=1)


def compare_halves(df, ykey, testfunc, **testkwargs):
    ''' Compare distributions of specific variable between trials in both sequence halves '''
    # Extract trial sequences for both halves
    y1 = df[df['half'] == 1][ykey]
    y2 = df[df['half'] != 1][ykey]
    # Compare their distributions
    stat, pval = testfunc(y1, y2, nan_policy='raise', **testkwargs)
    # Average both distributions, and compute difference of means
    y1, y2 = y1.mean(), y2.mean()
    ydiff = y2 - y1
    # Return mmeans, differences, test stat, and p-value 
    return pd.Series(dict(zip(
        ['half1', 'half2', 'diff', 'stat', 'pval'], 
        [y1, y2, ydiff, stat, pval]
    )))


def extract_hilbert(s):
    '''
    Extract signal envelope mangnitude and instantaneous phase from a signal

    :param s: pandas series containing the signal
    :return: pandas dataframe containing the signal envelope and phase
    '''
    # Compute hilbert transform
    h = hilbert(s)
    
    # Return phase and envelope as dataframe
    return pd.DataFrame({
        Label.ENV: np.abs(h), 
        Label.PHASE: np.angle(h)
    }, index=s.index)


def remove_frames(df, fslice):
    '''
    Remove a range of frames from a dataframe
    
    :param df: input dataframe
    :param fslice: slice object specifying frames to remove
    :return: dataframe with frames removed
    '''
    # Identify frames falling inside defined frame slice
    is_in_slice = is_within(df.index.get_level_values(Label.FRAME), bounds(fslice))
    # Create copy of input data to avoid modifying it directly
    dfout = df.copy()
    # Remove identified frames
    dfout = dfout[~is_in_slice]
    # Return dataframe with frames removed
    return dfout


def circ_corrcl(alpha, x):
    '''
    Compute correlation between a circular and a linear variable

    Adapted from circ_corrcl function of CircStat package matlab toolbox:
    *Berens, P. (2009). CircStat: A MATLAB Toolbox for Circular Statistics. 
    J. Stat. Soft. 31. 10.18637/jss.v031.i10.*

    :param alpha: circular variable
    :param x: linear variable
    :return: circular-linear correlation coefficient, and associated p-value
    '''
    # Check that input dimensions match
    if len(alpha) != len(x):
        raise ValueError(f'Input dimensions ({len(alpha)}, {len(x)}) do not match')
    
    # Extract number of samples
    n = len(alpha)

    # If input is a pandas series, extract values and log process
    if isinstance(alpha, pd.Series) and isinstance(x, pd.Series):
        logger.info(f'computing circular-linear correlation between {alpha.name} and {x.name} (n = {n})')
        alpha, x = alpha.values, x.values

    # Compute circular-linear correlation coefficient
    rcx = np.corrcoef(np.cos(alpha), x)[0, 1]
    rsx = np.corrcoef(np.sin(alpha), x)[0, 1]
    rcs = np.corrcoef(np.cos(alpha), np.sin(alpha))[0, 1]
    rho = np.sqrt((rcx**2 + rsx**2 - 2 * rcx * rsx * rcs) / (1 - rcs**2))

    # Compute associated p-value from chi-square CDF with 2 degrees of freedom
    pval = 1 - chi2(2).cdf(n * rho**2)

    # Return correlation coefficient and p-value
    return rho, pval


def circ_mean(alpha):
    ''' Circular mean '''
    # Project circular data onto unit circle
    p = np.exp(1j * alpha)
    # Return angle of mean resultant vector
    return np.angle(p.mean())


def circ_corrcc(alpha, beta):
    '''
    Compute correlation between two circular variables

    Adapted from circ_corrcc function of CircStat package matlab toolbox:
    *Berens, P. (2009). CircStat: A MATLAB Toolbox for Circular Statistics.
    J. Stat. Soft. 31. 10.18637/jss.v031.i10.*

    :param alpha: first circular variable
    :param beta: second circular variable
    :return: circular-circular correlation coefficient, and associated p-value
    '''
    # Check that input dimensions match
    if len(alpha) != len(beta):
        raise ValueError(f'Input dimensions ({len(alpha)}, {len(beta)}) do not match')
    
    # Extract number of samples
    n = len(alpha)

    # If input is a pandas series, extract values and log process
    if isinstance(alpha, pd.Series) and isinstance(beta, pd.Series):
        logger.info(f'computing circular-circular correlation between {alpha.name} and {beta.name} (n = {n})')
        alpha, beta = alpha.values, beta.values

    # Compute angular mean of each variable
    mu_alpha = circ_mean(alpha)
    mu_beta = circ_mean(beta)

    # Compute relative angles
    alphar = alpha - mu_alpha
    betar = beta - mu_beta

    # Compute circular-circular correlation coefficient
    num = np.sum(np.sin(alphar)) * np.sum(np.sin(betar))
    den = np.sqrt(np.sum(np.sin(alphar)**2) * np.sum(np.sin(betar)**2))
    rho = num / den

    # Compute associated t-statistic
    l20 = np.mean(np.sin(alphar)**2)
    l02 = np.mean(np.sin(betar)**2)
    l22 = np.mean((np.sin(alphar)**2) * (np.sin(betar)**2))
    f = n * l20 * l02 / l22
    ts = np.sqrt(f) * rho
    
    # Compute associated p-value
    pval = 2 * (1 - norm.cdf(np.abs(ts)))

    # Return correlation coefficient and p-value
    return rho, pval


def pandas_circ_corrcl(data, ckey, lkey):
    '''
    Compute circular-linear correlation between a circular and a linear variable
    in a pandas dataframe

    :param data: input dataframe
    :param ckey: circular variable key
    :param lkey: linear variable key
    :return: 2-item series with circular-linear correlation coefficient, and associated p-value
    '''
    # Extract circular and linear variables
    c = data[ckey]
    l = data[lkey]
    
    # Compute circular-linear correlation
    rho, pval = circ_corrcl(c, l)

    # Return correlation coefficient and p-value as series
    return pd.Series(dict(zip(['rho', 'pval'], [rho, pval])))


def circ_rtest(alpha):
    '''
    Compute Rayleigh test for non-uniformity of circular data

    Adapted from circ_rtest function of CircStat package matlab toolbox:
    *Berens, P. (2009). CircStat: A MATLAB Toolbox for Circular Statistics.
    J. Stat. Soft. 31. 10.18637/jss.v031.i10.*

    :param alpha: circular variable
    :return: mean resultant vector, Rayleigh test statistic, and associated p-value
    '''
    # Extract number of samples 
    n = len(alpha)
    # Project circular data onto unit circle
    p = np.exp(1j * alpha)
    # Compute mean resultant vector
    r = np.abs(p.mean())
    # Compute Rayleigh's R
    R = n * r
    # Compute Rayleigh's z
    z = R**2 / n
    # Compute associated p-value
    pval = np.exp(np.sqrt(1 + 4 * n + 4 * (n**2 - R**2)) - (1 + 2 * n))
    # Return Rayleigh test statistic and p-value
    return r, z, pval


def get_frames_indexes(iref, irelstart=-2, irelend=12, every=1):
    '''
    Get indexes of frames relative to stimulus onset
    
    :param iref: reference index of stimulus onset
    :param irelstart: relative index of first frame w.r.t. stimulus onset (default = -2)
    :param irelend: relative index of last frame w.r.t. stimulus onset (default = 12)
    :param every: frame sampling rate (default = 1, i.e. every frame)
    :return: array of frame indexes
    '''
    return (np.arange(irelend - irelstart + 1) + irelstart + iref)[::every]


def phase_clustering(phi, aggby):
    ''' 
    Compute phase clustering of data along specified dimension. 

    :param phi: multi-indexed pandas Series with angular phase data
    :param aggby: dimension along which to aggregate data to compute phase clustering
    :return: pandas Series with phase clustering values
    '''
    # Compute phase projection onto unit circle
    logger.info(f'projecting {phi.name} onto unit circle')
    xy = complex_exponential(phi)

    # Check that aggregation dimension is valid
    dims = list(phi.index.names)
    if aggby not in dims:
        raise ValueError(f'{aggby} is not a dimension of {phi.name}')

    # Derive suffix from aggregating dimension
    k = aggby[0].upper()
    suffix = f'I{k}PC'

    # Derive groupby dimensions from aggregation dimension
    gby = [d for d in dims if d != aggby]

    # Group data and compute resultant mean vector amplitude in each group
    logger.info(f'computing inter-{aggby} {phi.name} clustering')
    return (xy
        .groupby(gby)
        .mean()
        .abs()
        .rename(f'{phi.name} {suffix}')
    )


def shuffle(y, keep_index=True, key=None, gby=None, verbose=True):
    '''
    Shuffle input
    
    :param y: input (pandas Series/DataFrame object or iterable)
    :param keep_index: whether to keep original index (only for pandas inputs)
    :param key: name of specific column for which to shuffle data (optional, only for DataFrame inputs)
    :param gby: name of grouping dimension(s) inside which to shuffle data (optional)
    :param verbose: verbosity flag
    :return: input with shuffled values
    '''
    # If column key specified
    if key is not None:
        # If not a DataFrame input, raise error
        if not isinstance(y, pd.DataFrame):
            raise ValueError('key can only be specified for DataFrame inputs')
        # If key not found in columns, raise error
        if key not in y.columns:
            raise ValueError(f'"{key}" not found in input DataFrame columns')
        # Copy dataframe, 
        yout = y.copy()
        # If gby specified, add gby columns to index to enable grouping
        extraidx = []
        if gby is not None:
            for gb in as_iterable(gby):
                if gb not in yout.index.names:
                    yout = yout.set_index(gb, append=True)
                    extraidx.append(gb)
        # Shuffle specified column and keeping overall index
        yout[key] = shuffle(yout[key], keep_index=True, gby=gby)
        # Reset added index dimensions as columns
        for gb in extraidx:
            yout = yout.reset_index(gb)
        # Return
        return yout
    
    # Assess whether input is a pandas object (Series or DataFrame)
    is_pandas_input = isinstance(y, (pd.Series, pd.DataFrame))

    # In case it is not
    if not is_pandas_input:
        # If not an iterable, raise error
        if not is_iterable(y):
            raise ValueError('input must be a pandas Series/DataFrame object or an iterable')
        # Otherwise, convert to Series
        y = pd.Series(y)

    # Log process if required 
    if verbose:
        s = f'shuffling {y.name} data'
        if gby is not None:
            s += f' within {gby} groups'
        logger.info(s)

    # If specified, shuffle data along specified dimension
    if gby is not None:
        groups = y.groupby(gby)
        with tqdm(total=len(groups)) as pbar:
            yout = groups.apply(pbar_update(lambda x: x.sample(frac=1).droplevel(gby), pbar))

    # Otherwise, shuffle data along its entire length
    else:
        yout = y.sample(frac=1)

    # If specified, keep original index
    if keep_index:
        yout.index = y.index

    # If input was not pandas object, convert back to numpy array
    if not is_pandas_input:
        yout = yout.values

    # Return
    return yout


def cyclic_shift(y, key=None, n=None, keep_index=True, gby=None, verbose=True):
    '''
    Cyclically shift a pandas Series by n positions.

    :param s: pandas Series
    :param key: name of specific column for which to shift data (optional, only for DataFrame inputs)
    :param n: number of positions to shift (default: random)
    :param keep_index: whether to keep original index (default: True)
    :param gby: dimension along which to group data before shifting
    :param verbose: verbosity flag
    :return: shifted pandas Series
    '''
    # Assess whether input is a pandas series (Series or DataFrame)
    is_pandas_input = isinstance(y, (pd.Series, pd.DataFrame))

    # Extract key if pandas input
    if is_pandas_input:
        # If dataframe input, make sure column of interest is present
        if isinstance(y, pd.DataFrame):
            if key is None:
                raise ValueError('key must be specified for DataFrame inputs')
            if key not in y.columns:
                raise ValueError(f'"{key}" not found in input DataFrame columns')
        # Otherwise, extract name of series
        else:
            key = y.name
    # Otherwise, set key to empty string
    else:
        key = ''

    # Log process if required 
    if verbose:
        s = f'performing cyclic shift of {key} data'
        if gby is not None:
            s += f' within {gby} groups'
        logger.info(s)

    # If specified, shuffle data along specified dimension
    if gby is not None:
        if not is_pandas_input:
            raise ValueError('groupby option only available for pandas Series/DataFrame inputs')
        groups = y.groupby(gby)
        with tqdm(total=len(groups)) as pbar:
            yout = groups.apply(pbar_update(
                lambda x: cyclic_shift(
                    x, key=key, n=n, keep_index=keep_index, verbose=False).droplevel(gby), 
                    pbar))
        return yout

    # In case it is not
    if not is_pandas_input:
        # If not an iterable, raise error
        if not is_iterable(y):
            raise ValueError('input must be a pandas Series/DataFrame object or an iterable')
        # Otherwise, convert to Series
        y = pd.Series(y)
    
    # If dataframe input, extract column of interest
    if isinstance(y, pd.DataFrame):
        y = y[key]

    # Randomly select shift value if not provided
    if n is None:
        n = np.random.randint(len(y))

    # Check that shift value is within bounds
    if n > len(y):
        raise ValueError(f'required shift ({n}) > input length ({len(y)})')

    # Perform cyclic shift
    sout = y.reindex(index=np.roll(y.index, n))

    # Keep original index if requested
    if keep_index:
        sout.index = y.index
    
    # If input was not pandas object, convert back to numpy array
    if not is_pandas_input:
        yout = yout.values

    # Return
    return sout


def get_correlation_matrix(s, by, sort=True, shuffle=False, remove_diag=False, remove_utri=False):
    '''
    Compute correlation matrix of data grouped by `by` dimension.

    :param s: multi-indexed pandas Series with data to correlate
    :param by: dimension along which to measure pairwise correlations
    :param sort: whether to sort correlation matrix by mean correlation
    :param shuffle: whether to shuffle data before computing correlation matrix
    :param remove_diag: whether to remove diagonal elements from correlation matrix
    :param remove_utri: whether to remove upper triangular elements from correlation matrix
    :return: pandas dataframe with correlation matrix
    '''
    # Check that correlation dimension is present in index
    if by not in s.index.names:
        raise ValueError(f'"{by}" dimension not found in index of input Series') 
    logger.info(f'computing {"shuffled " if shuffle else ""}{s.name} pairwise correlations between ROIs')
    # Unstack data along correlation dimension
    df = s.unstack(by)
    # Shuffle data, if specified
    if shuffle:
        df = df.apply(lambda x: x.sample(frac=1).to_numpy())
    # Compute pairwise correlation matrix
    corrs = df.corr()
    # Remove diagonal elements, if specified
    if remove_diag:
        np.fill_diagonal(corrs.values, np.nan)
    # Sort correlation matrix by mean correlation, if specified 
    if sort:
        isort = corrs.mean().sort_values(ascending=False).index
        corrs = corrs[isort].reindex(isort)
    # Remove upper triangular elements, if specified
    if remove_utri:
        corrs.values[np.triu_indices(len(corrs))] = np.nan
    # Return correlation matrix
    return corrs


def cross_correlate(s1, s2, max_lag=None, plot=False):
    '''
    Extract the cross-correlation between two 1-dimensional signals
    
    :param s1: first input signal (pandas Series or 1D array)
    :param s2: second input signal (pandas Series or 1D array)
    :param max_lag (optional): maximum lag allow (in samples)
    :param plot (optional): whether to plot correlation output (default = False) 
    :return:
        - 1D array containing discrete linear cross-correlation of s1 with s2
        - 1D array of the corresponding index lags between s1 and s2 
        - optimal index lag yielding the highest correlation between s1 and s2
    '''
    # Compute cross-correlation
    corr = correlate(s1, s2) / s1.size

    # Compute associated lags
    lags = correlation_lags(len(s1), len(s2))

    # If required, bound lag interval of interest 
    if max_lag is not None:
        mask = np.logical_and(lags >= -max_lag, lags <= max_lag)
        corr, lags = corr[mask], lags[mask]

    # Compute optimal lag
    imax = np.argmax(corr) 
    opt_lag = lags[imax]

    # If required, plot correlation vector
    if plot:
        _, ax = plt.subplots(figsize=(6, 3))
        sns.despine(ax=ax)
        ax.set_xlabel('lag')
        ax.set_ylabel('correlation')
        ax.plot(lags, corr, c='C0')
        ax.scatter(opt_lag, corr[imax], c='C1')

    # Return
    return corr, lags, opt_lag


def optimal_cross_correlation_lag(*args):
    return cross_correlate(*args)[2]


def compute_pairwise_metric(data, by, evalfunc, include_self=True):
    ''' 
    Compute pairwise metric between each "by" pair in multi-indexed data.

    :param data: multi-indexed pandas Series with data to correlate
    :param by: index dimension along which to measure pairwise correlations
    :param evalfunc: function to apply to each pairwise combination of data
    :param include_self: whether to include self-pairs in pairwise metric evaluation
    :return: 2D pandas dataframe with pairwise metric evaluations
    '''
    # Unstack series along evaluation dimension
    table = data.unstack(by)
    # Compute pairs of indices to evaluate
    idxs = table.columns
    pairs = list(combinations(idxs, 2))
    # Add self-pairs, if specified
    if include_self:
        pairs += [(i, i) for i in idxs]
    # Initialize square output dataframe
    out_table = pd.DataFrame(columns=idxs, index=idxs)
    # Compute metric for each pair of indices, and fill output dataframe
    logger.info(f'evaluating pairwise {evalfunc.__name__} across {len(idxs)} {by}...')
    for i1, i2 in tqdm(pairs):
        out = evalfunc(table[i1], table[i2])
        out_table.loc[i1, i2] = out
        if i1 != i2:
            out_table.loc[i2, i1] = -out
    # Return
    return out_table


def compute_fit(xdata, ydata, kind, r2_crit=0.2):
    '''
    Fit a function to an X-Y profile

    :param xdata: x data range
    :param ydata: y data range
    :param kind: string identifying the type of fit to perform
    :param r2_crit: fit R2 threshold to consider fit reliable (default = 0.5)
    :return: 4-tuple with
        - optimal fit parameters
        - covariance matrix of fit parameters
        - fit goodness (reported as r-squared coefficient)
        - fit function
    '''
    # If fit == "best", choose from every possible fit
    if kind == 'best':
        kind = list(fit_functions_dict.keys()) + ['poly1', 'poly2', 'poly3']

    # If multiple fit types specified, perform fit for each and return best one
    if is_iterable(kind):
        best_popt, best_pcov, best_r2, best_objfunc = None, None, 0, None 
        for k in kind:
            try:
                popt, pcov, r2, objfunc = compute_fit(xdata, ydata, k, r2_crit=r2_crit)
                if r2 > best_r2:
                    best_popt, best_pcov, best_r2, best_objfunc = popt, pcov, r2, objfunc
            except ValueError as e:
                logger.warning(f'cannot fit {k} function: {e}')
        if best_objfunc is None:
            raise ValueError('failed to fit any of the specified functions')
        logger.info(f'best fit type: {best_objfunc.__name__} (R2 = {best_r2:.2f})')
        return best_popt, best_pcov, best_r2, best_objfunc

    # If "poly" mode specified, perform polynomial fit
    if kind.startswith('poly'):
        # Get polynomial order
        order = int(kind[4])
        # Extract fit name 
        fitname = kind
        # Perform polynomial fit
        logger.info(f'fitting order {order} polynomial to data')
        popt, pcov = np.polyfit(xdata, ydata, order, full=False, cov=True)
        # Generate function to return polynomial value for a given x
        def objfunc(x, *popt):
            return np.poly1d(popt)(x)
        objfunc.__name__ = f'poly{order}'

    # Otherwise, get fit functions from dictionary and perform classic fit
    else:
        fitobjs = get_fit_functions(kind)
        if len(fitobjs) == 3:
            objfunc, initfunc, boundsfunc = fitobjs
        else:
            objfunc, initfunc = fitobjs
            boundsfunc = None
        # Extract fit name
        fitname = objfunc.__name__
        # Call fit initialization function, if provided
        if initfunc is not None:
            logger.debug(f'estimating initial fit parameters for {fitname} function')
            p0 = initfunc(xdata, ydata)
            p0str = '[' + ', '.join([f'{p:.2g}' for p in p0]) + ']'
        else:
            p0, p0str = None, None
        
        # Call fit bounds function, if provided
        if boundsfunc is not None:
            logger.debug(f'estimating fit bounds for {fitname} function')
            bounds = boundsfunc(xdata, ydata)
        else:
            bounds = (-np.inf, np.inf)
        # Perform fit
        logger.info(f'computing fit with {fitname} function: p0 = {p0str}')
        try:
            popt, pcov = curve_fit(objfunc, xdata, ydata, p0, maxfev=100000, bounds=bounds)
        except RuntimeError as e:
            raise ValueError(e)
        
    # If fitting did not converge, log warning and return 
    if np.any(np.isinf(pcov)):
        raise ValueError('convergence error during fitting')
    
    # Compute output value with fit predictor
    yfit = objfunc(xdata, *popt)

    # Compute error between fit prediction and data
    r2 = rsquared(ydata, yfit)
    popt_str = '[' + ', '.join([f'{p:.2g}' for p in popt]) + ']'
    logger.info(f'fitting results: popt = {popt_str}, R2 = {r2:.2f}')

    # If fit is not good enough, log warning and return
    if r2 < r2_crit:
        raise ValueError(f'unreliable fit (R2 = {r2:.2f} < {r2_crit:.2f})')

    # Return
    return popt, pcov, r2, objfunc


def compute_fit_uncertainty(xvec, popt, pcov, objfunc, ci=.95, nsims=1000): 
    '''
    Compute uncertainty of fit parameters over an input range

    :param xvec: input range vector
    :param popt: optimal fit parameters
    :param pcov: covariance matrix of fit parameters
    :param objfunc: fit function
    :param ci: fit confidence interval (default = 0.95)
    :param nsims: number of Monte-Carlo simulations to perform to estimate
        fit confidence interval (default = 1000)
    :return: 2-tuple with lower and upper bounds of fit confidence interval
    '''
    # Compute standard error of fit parameters from covariance matrix
    perr = np.sqrt(np.diag(pcov))
    perr_str = '[' + ', '.join([f'{p:.2g}' for p in perr]) + ']'
    logger.info(f'fit parameter standard errors: {perr_str}')
    
    # Compute relative parameter errors w.r.t. optimal values
    rel_perr = np.abs(perr / popt)

    # If max relative error is too large, raise error
    max_rel_perr = np.max(rel_perr)
    if max_rel_perr > 5:
        raise ValueError(
            f'maximal fit parameter uncertainity ({max_rel_perr:.2g}) too large to estimate fit uncertainty')
        
    # Perform Monte Carlo simulation to estimate fit output distribution
    logger.info(f'computing fit uncertainty with {nsims} Monte Carlo simulations')
    yfits = np.full((nsims, xvec.size), np.nan)
    for isim in range(nsims):
        # Sample parameters from their respective confidence intervals
        sampled_params = np.random.normal(popt, perr)
        # Calculate the model output for the sampled parameters
        yfits[isim, :] = objfunc(xvec, *sampled_params)

    # If any invalid values in output samples, log warning and return 
    if np.any(np.isnan(yfits)) or np.any(np.isinf(yfits)):
        raise ValueError('invalid values in fit predictions from sampled parameters')

    # Calculate the confidence interval for the output
    alpha = 1 - ci
    yfit_lb = np.quantile(yfits, alpha / 2, axis=0)
    yfit_ub = np.quantile(yfits, 1 - alpha / 2, axis=0)
    
    # Otherwise, set confidence interval to None
    return yfit_lb, yfit_ub


def compute_predictor(*args, **kwargs):
    ''' 
    Wrapper around compute_fit to return a predictor function, i.e. the fit function
    called with optimal fit parameters
    '''
    popt, pcov, r2, objfunc = compute_fit(*args, **kwargs)
    xdata = kwargs.get('xdata', args[0] if len(args) > 0 else None)
    return get_fit_predictor(objfunc, popt, xref=xdata)


def get_fit_table(Pfit='poly2', exclude=None):
    ''' 
    Generate 2D table of fit functions across cell lines and input parameters
    
    :param pfit: fit for pressure dependencies (default = 'scaled_power')
    :param exclude: lines to exclude from fit table (default = None)
    :return: pandas dataframe with fit functions
    '''
    # Determine non-pressure fit for each line
    fits_per_line = {
        'line3': 'corrected_sigmoid',
        'theo_line3': 'corrected_sigmoid',
        'sarah_line3': 'corrected_sigmoid',
        'sst': 'corrected_sigmoid_decay',
        'pv':  'threshold_linear',  # 'sigmoid',
        'cre_sst': 'corrected_sigmoid',
        'cre_ndnf': 'corrected_sigmoid',
        'cre_all': 'corrected_sigmoid',
    }

    # Create empty 2D dataFframe
    fit_table = pd.DataFrame(
        columns=pd.Index(list(fits_per_line.keys()), name=Label.LINE),
        index=pd.Index([
            Label.P, 
            Label.DC, 
            Label.PSPTA, 
            Label.PSPTRMS, 
            Label.ISPTA, 
            Label.ISPTRMS
        ], name='parameter')
    )

    # Set fit for pressure dependency for all lines
    fit_table.loc[Label.P, :] = Pfit

    # Set line-specific fit for all other parameters
    for line, fit in fits_per_line.items():
        fit_table.loc[fit_table.index.drop(Label.P), line] = fit

    # Set excluded lines to None
    if exclude is not None:
        for line in as_iterable(exclude):
            fit_table.loc[:, line] = None

    # Return dataframe
    return fit_table


def classify_ternary(stats, key, rel_sigma_thr=2, plot=False):
    '''
    Classify a specific stat into "negative", "weak", and "positive" subsets 
    based on stat distribution.
    
    :param stats: stats dataframe
    :param key: key of stat column
    :param rel_sigma_thr: threshold for stat distribution relative to its central value
    :return: subsets Series with same index as in original stats dataframe 
    '''
    # Create copy of stats dataframe to avoid modifying it directly
    stats = stats.copy()

    # Fit gaussian to stat distribution
    logger.info(f'fitting Gaussian to {key} distribution...')
    *_, x0, sigma = gauss_histogram_fit(stats[key])[-1]

    # Determine classification boundaries from Gaussian parameters
    ybounds = [x0 - rel_sigma_thr * sigma, x0 + rel_sigma_thr * sigma]
    ybounds_str = ', '.join([f'{y:.2f}' for y in ybounds])
    logger.info(f'{key} bounds: ({ybounds_str}) (i.e. more than {rel_sigma_thr} sigma away from distribution center)')
    
    # Classify stat distribution into states
    logger.info(f'classifying {key} values')
    state_key = f'{key} state'
    stats[state_key] = 'weak'
    stats.loc[stats[key] < ybounds[0], state_key] = 'negative'
    stats.loc[stats[key] > ybounds[1], state_key] = 'positive'

    # If requested, plot histogram distribution of conditions, per state value
    if plot:
        fig, ax = plt.subplots()
        sns.despine(ax=ax)
        sns.histplot(
            data=stats,
            x=key, 
            ax=ax, 
            hue=state_key, 
            palette=Palette.RTYPE
        )
        for y in ybounds:
            ax.axvline(y, ls='--', c='k')
    
    # Return state series
    return stats[state_key]


def compute_vca(data, groupkey=None, **fit_kwargs):
    '''
    Perform a variance components analysis for a specific column

    :param data: multi-indexed pandas Series
    :param groupkey: key of grouping variable (optional). 
        If not specified, the first index dimension is used.
    :param fit_kwargs: additional keyword arguments to pass to fit function
    :return: statsmodels.MixedLMResults 
    '''
    # Extract index dimensions
    dimnames = list(data.index.names)
    logger.info(f'performing variance component analysis of {data.name} across {dimnames}...')
    
    # Rename series and add index dimensions to dataframe
    data = data.rename('y').reset_index()

    # Set all index dimensions as categorical
    for dim in dimnames:
        data[dim] = data[dim].astype('category')

    # Split index dimensions into grouping variable and categorical variables 
    if groupkey is not None:
        if groupkey not in dimnames:
            raise ValueError(f'"{groupkey}" not found in index dimensions')
        groupvar = groupkey
        catvars = [k for k in dimnames if k != groupkey]
    else:
        groupvar, *catvars = dimnames

    # Define main formula to fit "grand mean" model (to estimate 
    # components without any predictors)
    formula = 'y ~ 1'

    # Define variance structure of the model (i.e. random effects) with
    # random intercept at highest grouping level, to allow for variance
    # in baseline values across groups
    re_formula = '1'

    # Define variance components formula
    vc_formula = {k: f'0 + C({k})' for k in catvars}

    # Log model details
    logdetails = [
        f'main formula: {formula}',
        f'grouping variable: {groupvar}',
        f'random effects formula: {re_formula}',
        f'variance components formula: {vc_formula}',
    ]
    logdetails = [f'    - {d}' for d in logdetails]

    # Set up model
    logger.info('initializing mixed linear model with:\n' + '\n'.join(logdetails))
    model = sm.MixedLM.from_formula(
        formula, 
        re_formula=re_formula,
        vc_formula=vc_formula,
        groups=groupvar,
        data=data
    )

    # Compute VCA results
    logger.info('fitting mixed linear model...')
    res = model.fit(
        **fit_kwargs
    )

    # Return
    logger.info(f'VCA results:\n{res.summary().as_text()}')
    return res


def compute_crossROIs_correlations(data, key=None, remove_diag=True, remove_utri=True, 
                                   serialize=False, by=None):
    ''' 
    Compute pairwise correlation across ROIs for a specific statistics.
    
    :param data: multi-indexed pandas dataframe/series with data to correlate
    :param key: key of statistics to correlate (for dataframe inputs)
    :param remove_diag: whether to remove diagonal elements from correlation matrix
    :param remove_utri: whether to remove upper triangular elements from correlation matrix
    :param serialize: whether to serialize correlation matrix to 1D array
    :param by: dimension along which to measure pairwise correlations
    :return: 2D pandas dataframe with pairwise correlation matrix
    '''
    # If grouping dimension specified, compute pairwise correlations within each group
    if by is not None: 
        # groups = data.groupby(by)
        # with tqdm(total=len(groups)) as pbar:
        #     out = groups.apply(pbar_update(
        #         lambda x: compute_crossROIs_correlations(
        #             x, key=key, remove_diag=remove_diag, remove_utri=remove_utri, serialize=serialize), pbar))
        # return out.rename('R')
        return (data
            .groupby(by)
            .apply(lambda x: compute_crossROIs_correlations(
                x, key=key, remove_diag=remove_diag, remove_utri=remove_utri, serialize=True))
            .rename('R')
        )
    
    # For dataframe inputs, extract column of interest
    if isinstance(data, pd.DataFrame):
        if key is None:
            raise ValueError('key must be specified for DataFrame inputs')
        if key not in data.columns:
            raise ValueError(f'"{key}" not found in input DataFrame columns')
        data = data[key]

    # Gather non-ROI index dimensions
    extra_dims = [d for d in data.index.names if d != Label.ROI]
    
    # Unstack series into (ROI x samples) matrix
    M = data.unstack(level=extra_dims).T
    
    # Compute pairwise correlation matrix
    C = M.corr()

    # If specified, remove diagonal elements
    if remove_diag:
        np.fill_diagonal(C.values, np.nan)
    
    # If specified, remove upper triangular elements
    if remove_utri:
        C.values[np.triu_indices(len(C), k=1)] = np.nan
    
    # If specified, serialize correlation matrix to 1D array
    if serialize:
        C = C.stack().dropna().sort_index().rename('R')
        C.index.names = ['ROI1', 'ROI2']
        C.name = 'R'

    # Return 
    return C


def extract_run_index(table, P=P_REF, DC=DC_REF):
    '''
    Extract run index for a given P, DC condition

    :param table: run-indexed pandas dataframe with experiment parameters
    :param P: pressure condition (default = P_PREF) 
    :param DC: duty cycle condition (default = DC_REF)
    :return: run index for specified P, DC condition
    '''
    # Extract parameters by run from info table
    pbyrun = get_params_by_run(table)
    
    # Identify target condition in info table
    if Label.P in pbyrun.columns and Label.DC in pbyrun.columns:
        iscond = (pbyrun[Label.P] == P) & (pbyrun[Label.DC] == DC) 
        # If no run found for target condition, raise error
        if iscond.sum() == 0:
            raise ValueError(f'no run found for P = {P}, DC = {DC}')
        return pbyrun[iscond].index[0]

    # Otherwise, if ISPTA column present, identify target condition 
    # in info table as the one with the highest ISPTA value
    elif Label.ISPTA in pbyrun.columns:
        logger.info(f'extracting run index based on highest ISPTA value')
        return pbyrun[Label.ISPTA].idxmax()
    else:
        raise ValueError(f'no valid condition columns found in info table')
    

def compute_covariance_matrix(y):
    '''
    Compute covariance matrix of data grouped by "by" dimension.

    :param y: 2D (features x samples) input provided as pandas series
    :return: pandas dataframe with covariance matrix
    '''
    # Squeeze index levels with only one value
    y = squeeze_multiindex(y)
    # Unstack series along sample dimension
    Y = y.unstack().T
    # Return covariance matrix
    return Y.cov()


def shuffle_columns(data):
    ''' Shuffle values within each column of a 2D array '''
    # Create empty copy of input data
    shuffled_data = np.empty_like(data)
    # Shuffle values within each column
    for col_idx in range(data.shape[1]):
        col_values = data[:, col_idx]
        np.random.shuffle(col_values)
        shuffled_data[:, col_idx] = col_values
    # Return shuffled array
    return shuffled_data


def fit_PCA(y, n_components=None, mean_correct=True, norm=True, shuffle=False, verbose=True, gby=None, **kwargs):
    '''
    Fit Principal Component tensor to a 2D pandas series.

    :param y: 2D (features x samples) input provided as pandas series
    :param n_components: number of components in the PC tensor 
    :param mean_correct: bool, whether to mean-subtract each feature before decomposition
    :param norm: bool, whether to normalize each feature before decomposition
    :param shuffle: whether to shuffle 
    :param verbose: verbosity flag
    :param gby: dimension along which to group data before fitting
    :param kwargs: additional keyword arguments to pass to PCA model
    :return: PCA model object
    '''
    # Create tensor descriptor if log requested
    if verbose:
        if n_components is not None:
            tensor_prefix = f'{n_components}-component'
            if n_components > 1:
                tensor_prefix += 's'
            tensor_prefix = f'{tensor_prefix} '
        else:
            tensor_prefix = ''
        tensor_str = f'{tensor_prefix}PC tensor'

    # If grouping dimension specified, fit PCA within each group
    if gby is not None:
        # Log if requested
        if verbose:
            fkey, skey = excluded(y, gby)
            input_str = f'({fkey} x {skey}) {y.name} input'
            if shuffle:
                input_str = f'shuffled {input_str}'
            logger.info(f'fitting {tensor_str} to {input_str} across {gby}')

        groups = y.groupby(gby)
        with tqdm(total=len(groups)) as pbar:
            out = groups.apply(pbar_update(
                lambda x: fit_PCA(
                    x, n_components=n_components, mean_correct=mean_correct, norm=norm, shuffle=shuffle, verbose=False), pbar))
        return out.rename('PCA')
    
    # Squeeze index levels with only one value
    y = squeeze_multiindex(y)

    # Check input validity
    if not isinstance(y, pd.Series) or len(y.index.names) != 2:
        raise ValueError('input must be a 2D series')
    
    # Extract feature and sample keys 
    fkey, skey = y.index.names

    # Convert series to (samples x features) array, and extract dimensions
    X = mux_series_to_array(y).T
    ns, nf = X.shape

    # Log if requested
    if verbose:
        input_str = f'({nf} {fkey}s x {ns} {skey}s) {y.name} input'
        if shuffle:
            input_str = f'shuffled {input_str}'
        logger.info(f'fitting {tensor_str} to {input_str}')
    
    # If required, shuffle columns
    if shuffle:
        X = shuffle_columns(X)

    # Standardize input
    scaler = StandardScaler(with_mean=mean_correct, with_std=norm)
    X = scaler.fit_transform(X)

    # Fit PCA model to the data
    pca = PCA(n_components=n_components, **kwargs)
    pca.fit(X)

    # Return PCA object
    return pca


def extract_PC_loadings(pca, fkey, verbose=True):
    '''
    Extract PC loadings matrix as a 2D pandas series

    :param pca: PCA model object
    :param fkey: feature key
    :param verbose: verbosity flag
    :return: 2D pandas series with (PC, features) PC loadings
    '''
    # Log if requested
    if verbose:
        logger.info(f'extracting PC loadings from PCA results')

    # If input is a series, apply function to each element
    if isinstance(pca, pd.Series):
        df = pca.apply(
            lambda x: extract_PC_loadings(x, fkey, verbose=False))
        return df.stack()
    
    # Extract (PC, features) loadings matrix from PCA model
    W = pca.components_

    # Cast as 2D series
    name = 'loading'
    s = array_to_dataframe(W, name, dim_names=['PC', fkey])[name]
    
    # Set PC index values to start from 1 instead of 0
    W = s.unstack()
    W.index = W.index + 1
    s = W.stack().rename(name)

    # Return
    return s


def extract_explained_variance(pca, cumulative=False, verbose=True):
    ''' 
    Extract fraction of variance explained by each PC from a fitted PC tensor
    
    :param pca: PCA model object
    :param cumulative: bool, whether to compute cumulative explained variance
    :return: 1D pandas series with explained variance for each PC
    '''
    # Log if requested
    if verbose:
        logger.info(f'extracting explained variance from PCA results')

    # If input is a series, apply function to each element
    if isinstance(pca, pd.Series):
        df = pca.apply(
            lambda x: extract_explained_variance(x, cumulative=cumulative, verbose=False))
        return df.stack().rename('explained variance')
        
    # Extract explained variance from PCA object
    expvar = pd.Series(
        pca.explained_variance_ratio_,
        name='explained variance'
    )
    expvar.index = expvar.index + 1
    expvar.index.name = 'PC'

    # Compute cumulative variance if requested
    if cumulative:
        expvar = expvar.cumsum()
        expvar.name = f'cumulative {expvar.name}'
        expvar.index.name = '# PCs'
    
    # Return
    return expvar


def transform_PCA(y, pca, mean_correct=True, norm=True, verbose=True):
    '''
    Transform input 2D pandas series using a fitted PCA model.

    :param y: 2D (features x samples) input provided as pandas series
    :param pca: PCA model object
    :param mean_correct: bool, whether to mean-subtract each feature before transformation
    :param norm: bool, whether to normalize each feature before transformation
    :param verbose: verbosity flag
    :return: transformed 2D pandas series
    '''
    # Squeeze index levels with only one value
    y = squeeze_multiindex(y)

    # Check input validity
    if not isinstance(y, pd.Series) or len(y.index.names) != 2:
        raise ValueError('input must be a 2D series')

    # Extract feature and sample keys 
    fkey, skey = y.index.names

    # Convert series to (samples x features) array, and extract dimensions
    X = mux_series_to_array(y).T
    ns, nf = X.shape

    # Log if requested
    if verbose:
        logger.info(f'transforming ({nf} {fkey}s x {ns} {skey}) {y.name} input')

    # Standardize input
    scaler = StandardScaler(with_mean=mean_correct, with_std=norm)
    X = scaler.fit_transform(X)

    # Transform input using PCA model
    Xout = pca.transform(X)

    # Return transformed data as 2D series
    return array_to_dataframe(Xout.T, y.name, dim_names=['PC', skey])


def bimodality_coefficient(data):
    ''' Compute bimodality coefficient of data '''
    # Compute mean and standard deviation of the data
    mu = np.mean(data)
    sigma = np.std(data)
    
    # Compute probability densities for each data point using a normal distribution
    pdf_values = norm.pdf(data, loc=mu, scale=sigma)
    
    # Compute the mean of the probability densities
    pdf_mean = np.mean(pdf_values)
    
    # Compute the variance of the probability densities
    pdf_variance = np.var(pdf_values)
    
    # Compute the Bimodality Coefficient
    bc = pdf_variance / (pdf_mean**2)
    
    return bc


def compute_trajectory_angles(trajectory):
    ''' 
    Compute angles between point-to-point vectors in a trajectory.

    :param trajectory: numpy array of shape (npoints, ndims) representing the trajectory
    :return: vector of angles (in radians) between point-to-point vectors
    '''
    npoints, ndims = trajectory.shape
    logger.info(f'computing tangent vectors along {npoints} points {ndims}D trajectory')
    # Compute tangent vectors along trajectory
    tangents = np.diff(trajectory, axis=0)  # (npoints - 1, ndims)
    # Compute dot products between tangent vectors
    dotprods = np.array([np.dot(A, B) for A, B in zip(tangents[:-1], tangents[1:])])
    # Compute norms products of tangent vectors
    norms = np.linalg.norm(tangents, axis=1)
    normprods = norms[:-1] * norms[1:]
    # Compute angles between tangent vectors
    return np.arccos(dotprods / normprods)


def autoreg_predict(y, wbounds, order=None, surrogate=False):
    '''
    Use auto-regression model to predict post-stim data from pre-stim data  

    :param y: 1D trial and frame indexed timeseries
    :param wbounds: bounding indexes of prediction window
    :param order: auto-regresion model order. If None, infered from the starting
        index of the prediction window
    :param surrogate: whether to use surrogate signal to fit AR model
    ''' 
    # Parse order if needed
    if order is None:
        order = wbounds[0]

    # If surrogate signal requested, generate surrogate signal as training signal
    if surrogate:
        ytrain = generate_surrogate(y)
    else:
        ytrain = y.copy()
    
    # Fit AR model to training signal and extract fitted model parameters
    ar_model = sm.tsa.AutoReg(ytrain.values, order)
    ar_params = ar_model.fit().params

    # Generate new model to predict values on input signal using 
    # AR parameters fitted on training signal 
    ar_model = sm.tsa.AutoReg(y.values, order)

    # Predict post-stim values from pre-stim values
    ypred = y.copy()
    extradims = [k for k in y.index.names if k not in (Label.FRAME, Label.FRAMEROW)]
    iref = 0
    for _, yseg in ypred.groupby(extradims):
        ibounds = iref + wbounds
        ypred.iloc[ibounds[0]:ibounds[1] + 1] = ar_model.predict(
            ar_params,
            start=ibounds[0], 
            end=ibounds[1],
            dynamic=True,
        )
        iref += yseg.size 
    
    # Return predicted signal
    return ypred


def get_quantile_intervals(nbins):
    '''
    Return quantile intervals for a given number of bins
    '''
    return pd.IntervalIndex.from_breaks(np.linspace(0, 1, nbins + 1).round(2), closed='right')


def bin_by_quantile_intervals(data, ykey, nbins=10, bin_unit=None, gby=None, add_aggregate=True, binagg_func='median', add_to_data=False):
    '''
    Bin specific variable into quantile intervals

    :param data: pandas dataframe with data to bin
    :param ykey: key of variable to bin
    :param nbins: number of quantile intervals to use
    :param bin_unit: labelling unit of output quantile intervals. One of:
        - "data": data units
        - "quantile": quantile units
        - "desc": qualitative descriptors (only valid for nbins <= 3)
    :param gby: grouping key inside which to perform binning
    :param add_aggregate: whether to add another series with aggregate value in each quantile interval
    :param binagg_func: function to use for aggregation in each quantile interval
    :return: pandas series with binned data
    '''
    # Check number of bins validity
    if nbins < 2:
        raise ValueError('number of bins must be at least 2')
    
    # If bin unit not specified, infer from number of bins
    if bin_unit is None:
        bin_unit = 'desc' if nbins <= 3 else 'quantile'

    # Generate binning labels based on bin unit
    if bin_unit == 'data':
        binlabels = None
        bin_key = f'{ykey} bin'
    elif bin_unit == 'quantile':
        binlabels = get_quantile_intervals(nbins)
        bin_key = f'{ykey} qbin'
    elif bin_unit == 'desc':
        bin_key = f'{ykey} qcat'
        if nbins == 2:
            binlabels = ['low', 'high']
        elif nbins == 3:
            binlabels = ['low', 'medium', 'high']
        else:
            raise ValueError('cannot use qualitative descriptors for more than 3 bins')
    else:
        raise ValueError(f'invalid bin unit: {bin_unit}')
    
    # Work on data copy if new columns must not be added
    if not add_to_data:
        data = data.copy()
    
    # Define binning function
    def fbin(s):
        y = pd.qcut(s, nbins, precision=2)
        if binlabels is not None:
            ycat = pd.Categorical(y)
            mapper = dict(zip(ycat.categories, binlabels))
            return y.map(mapper)
        else:
            return y
    
    # Bin pre-stim data into quantile intervals, per dose level
    suffix = ''
    if gby is not None:
        suffix = f', per {gby}'
    logger.info(f'binning {ykey} data into {nbins} quantile intervals{suffix}')
    if gby is not None:
        data[bin_key] = (data
            .groupby(gby)
            [ykey]
            .apply(fbin)
            .droplevel(0)
        )
    else:
        data[bin_key] = fbin(data[ykey])

    # If requested, compute average value in each quantile interval
    if add_aggregate:
        binagg_key = f'{bin_key} agg'
        gby = bin_key if gby is None else [*as_iterable(gby), bin_key]
        avgbybin = (data
            .groupby(gby)
            [ykey]
            .agg(binagg_func)
        )
        data[binagg_key] = (data
            .groupby(gby)
            [ykey]
            .transform(lambda s: avgbybin.loc[s.name])
        )
        return data[[bin_key, binagg_key]]

    else:
        return data[bin_key]


def get_stimulus_dFF_template(onset, BD, PRF, DC, fps, lpf):
    '''
    Construct template of stimulus-evoked dFF signal
    
    :param onset: stimulus onset time (s)
    :param BD: burst duration (s)
    :param PRF: Pulse repetition frequency (Hz)
    :param DC: duty cycle (%)
    :param fps: frames per second
    :param lpf: lines per frames 
    :return: stimulus-evoked dFF template vector sampled at the line sampling frequency
    '''
    # Get pulse onset and offset times
    tpulses = get_onoff_times(BD, PRF, DC, onset=onset)
    # Construct time vector sampling the entire frame at line sampling frequency
    tvec = np.arange(0, 1 / fps, 1 / (lpf * fps))
    # Extract stimulus envelope
    y = get_stim_envelope(tvec, tpulses)
    # Offset values by 1 sample to account for stimulus-dFF causality 
    y = np.hstack(([0], y[:-1]))
    # Invert sign
    return -y


def match_to_template(y, yt, max_shift, rel_stretch_range=0.05, n=101, plot=False, verbose=False, **kwargs):
    '''
    Match signal with template by finding optimal shift and stretch factor.

    :param y: signal vector
    :param yt: original template vector
    :param max_shift: maximum shift allowd in number of samples
    :param rel_stretch_range: relative exploration range for stretch factor
    :param n: number of tested stretch factors within exploration interval
        (must be odd to include "no-stretch" condition)
    :return: dictionary with:
        - original cross-correlation score 
        - post-matching correlation score
        - shift of matching transformation
        - relative stretch of matching transformation
    '''
    if n % 2 == 0:
        raise ValueError('number of tested stretch factors must be odd')
    
    # Log process
    msg = f'matching {y.size}-samples template and signal over (+/-{max_shift} samples shift x +/-{rel_stretch_range * 1e2:.0f}% stretch) 2D space'
    if verbose: 
        logger.info(msg)
    else:
        logger.debug(msg)
    
    # Z-score template and signal
    y, yt = zscore(y, nan_policy='omit'), zscore(yt, nan_policy='omit')

    # Generate vector of candidate shifts and relative stretch factors
    shifts = np.arange(-max_shift, max_shift + 1)
    rel_stretches = np.linspace(-rel_stretch_range, rel_stretch_range, n)

    # Initialize cross-correlation matrix and optimal shift vector
    C, opt_shifts = np.zeros((n, shifts.size)), np.zeros(n, dtype=int)
    
    # Sweep through candidate stretch factors
    for i, rel_stretch in enumerate(rel_stretches):
        # Stretch/shrink signal
        yr = stretch_signal(y, rel_stretch + 1)

        # Cross-correlate template with resampled signal
        c, svec, opt_shifts[i] = cross_correlate(yt, yr[~np.isnan(yr)], max_lag=max_shift, **kwargs)
        assert all(svec == shifts), 'mismatch in shifts vector'

        # Assign cross-correlation vector to cross-correlation matrix
        C[i] = c

    # Extract (rel_stretch, shift) combination yielding max correlation
    istretch, ishift = np.unravel_index(np.argmax(C), C.shape)
    if istretch in (0, n - 1):
        logger.warning(f'optimal match obtained at relative stretch factor boundary ({rel_stretches[istretch] * 1e2:.1f}%)')
    if ishift in (0, shifts.size - 1):
        logger.warning(f'optimal match obtained at shift boundary ({shifts[ishift]})')
    opt_rel_stretch = rel_stretches[istretch]
    opt_shift = opt_shifts[istretch]
    copt = C[istretch, ishift]

    # If process yields worse cross-correlation than originally, raise error
    c0 = C[C.shape[0] // 2, C.shape[1] // 2]
    if copt < c0:
        raise ValueError(f'cross-correlation decreased during optimization (original = {c0:.2f}, final = {copt:.2f})')

    # If requested, plot cross-correlation matrix
    if plot:
        fig, ax = plt.subplots(figsize=(5, 4))
        sm = ax.pcolormesh(shifts, rel_stretches * 1e2, C)
        ax.set_ylabel('stretch factor (%)')
        ax.set_xlabel('shift (indexes)')
        ax.scatter(opt_shifts, rel_stretches * 1e2, c='w', s=10)
        ax.scatter(opt_shift, opt_rel_stretch * 1e2, c='r', s=10, zorder=90)
        ax.axhline(0., c='k', ls='--')
        ax.axvline(0, c='k', ls='--')
        cbar_ax = fig.colorbar(sm)
        cbar_ax.set_label('cross-correlation')

    # Return matching transformation parameters and metrics
    return {
        'org. corr': c0,
        'opt. corr': copt, 
        'shift (samples)': opt_shift,
        'rel. stretch (%)': opt_rel_stretch * 1e2,
    }


def extract_matching_parameters(y, onset, dur, PRF, DC, fps, lpf, max_shift=MAX_TEMPLATE_MATCHING_SHIFT, **kwargs):
    '''
    Run template-matching algorithm and extract parameters (stretch and shift) required
    to align signal with a stimulus template

    :param y: 1D numpy array/pandas series containing stimulus frame signal
    :param onset: stimulus onset (s)
    :param dur: stimulus duration (s)
    :param PRF: stimulus PRF (Hz)
    :param DC: duty cycle (%)
    :param fps: frame sampling frequency (frames per second)
    :param lpf: number of scanned lines per frame
    :param max_shift: maximum shift allowed (in s)
    :return: dictionary of matching transformation parameters and metrics
    '''
    # Compute sampling frequency
    fs = fps * lpf

    # Construct naive stimulus template
    yt = get_stimulus_dFF_template(onset, dur, PRF, DC, fps, lpf)

    # Convert max shift from time to samples
    max_shift = int(np.floor(max_shift * fs))

    # Match signal with template and extract matching parameters 
    mparams = match_to_template(y, yt, max_shift, **kwargs)

    # Add timing/frequency parameters 
    mparams['effective fs (Hz)'] = fs / (1 + mparams['rel. stretch (%)'] * 1e-2)  # Hz
    mparams['offset (ms)'] = mparams['shift (samples)'] / mparams['effective fs (Hz)']

    # Return
    return mparams


def rect_pulse_template(n, istart, npulse, A, y0, smooth_sigma):
    '''
    Return template vector describing single rectangular pulse
    
    :param n: vector size
    :param istart: index of pulse onset
    :param npulse: number of indexes in rectangular pulse
    :param A: amplitude (can be negative)
    :param y0: vertical baseline offset
    :param smooth_sigma: gaussian filter window for edge smoothing (0 means no smoothing)
    :return: template vector
    '''
    istart = int(np.round(istart))
    npulse = int(np.round(npulse))
    # Check input validity
    bounds = (0, n - 1)
    if not is_within(istart, bounds):
        raise ValueError(f'start index should be within [0 - {n - 1}]')
    if npulse < 0:
        raise ValueError(f'number of pulse indexes should be >=0')
    # Create empty vector
    v = np.zeros(n, dtype=float)
    # Assign pulse interval to A
    v[istart:istart + npulse] = A
    # If requested, apply gaussian smoothing
    if smooth_sigma > 0:
        v = gaussian_filter1d(v, sigma=smooth_sigma, mode='constant')
    # Add baseline offset and return
    return v + y0


def _fit_pulse_template_from_params(y, fs, PD, ionset=None):
    '''
    Fit template to pulse-evoked dFF dip signal

    :param y: input dFF signal
    :param fs: signal sampling frequency (Hz)
    :param PD: pulse duration (s)
    :param ionset (optional): index of pulse onset in signal, used as fallback initial guess for template
        starting index when the default guess (~1 ms after window start) falls outside the first third
        of the window (i.e. for short pulse repetition intervals).
    :return: fitted template parameters
    '''
    # Create template generation function
    def make_template(x, *args):
        return rect_pulse_template(x.size, *args)

    # Extract peak-to-peak and max signal value in window
    yptp, ymax, ystd = np.ptp(y), y.max(), y.std()

    # Initial guess for starting index (~1 ms after window start, or pulse onset index
    # if outside of first third of window), and its upper bound (first third of window,
    # extended to include initial guess if needed).
    # Note: since template is discretized, starting index barely moves from its initial guess
    # during optimization.
    istart0 = int(np.round(1e-3 * fs))
    if istart0 > y.size // 3 and ionset is not None:
        istart0 = ionset
    istart0 = int(np.clip(istart0, 0, y.size - 1))
    istart_max = max(y.size // 3, istart0 + 1)

    # Initial guess
    p0_dict = {
        'istart': istart0,  # starting index
        'npulse': min(int(np.round(PD * fs)) + 1, y.size),  # number of pulse indexes: ~PD at sampling frequency
        'A': -yptp,  # dip amplitude: negative peak-to-peak amplitude in window
        'y0': ymax,  # baseline: max value in window
        'smooth_sigma': 5e-5 * fs  # smoothing factor: ~0.05 ms at sampling frequency
    }

    # Search bounds
    pbounds_dict = {
        'istart': (0, istart_max),  # starting index: first third of window
        'npulse': (0, y.size),  # number of indexes in pulse: up entire window size
        'A': (-np.inf, np.inf), 
        'y0': (-np.inf, np.inf),
        # 'A': (-2 * yptp, 2 * yptp),  # amplitude: +/- 2x peak-to-peak amplitude in window
        # 'y0': (ymax - 5 * ystd, ymax + 5 * ystd),  # baseline: +/- 5x std around max value in window
        'smooth_sigma': np.array([1e-5, 5e-4]) * fs,  # smoothing factor: between 0.01 and 0.5 ms at sampling frequency 
    }
    pbounds = (
        [p[0] for p in pbounds_dict.values()],
        [p[1] for p in pbounds_dict.values()]
    )

    # Apply curve fitting to extract optimal template parameters
    popt, _ = curve_fit(
        make_template,
        np.arange(y.size),
        y,
        p0=list(p0_dict.values()),
        bounds=pbounds,
    )

    # Format as dictionary
    popt_dict = {
        'istart': int(np.round(popt[0])),
        'npulse': int(np.round(popt[1])),
        'A': popt[2],
        'y0': popt[3],
        'smooth_sigma': popt[4]
    }

    # Return fitted parameters
    return popt_dict


def fit_pulse_template(df, ykey, PRF=None):
    '''
    Fit template to pulse-evoked dip signal provided as part of dataframe

    :param df: pulse-relative time (ms) indexed dataframe containing signal and (optionally) DC and PRF columns
    :param ykey: name of signal column
    :param PRF (optional): pulse repetition frequency (Hz). If None, extracted from PRF column of
        dataframe if present, otherwise set to reference PRF.
    :return: pandas Series with fitted parameters
    '''
    # Extract DC and PRF from dataframe, and compute pulse duration
    try:
        DC = get_singleton(df, Label.DC) * 1e-2  # (-)
    except KeyError:
        DC = 0.5
    if PRF is None:
        try:
            PRF = get_singleton(df, Label.PRF)  # Hz
        except KeyError:
            PRF = PRF_REF
    PD = DC / PRF  # s

    # Extract sampling frequency from dataframe index
    t = df.index.values  # ms
    fs = 1 / (t[1] - t[0]) * 1e3  # Hz

    # Extract signal and remove NaN values
    y = df[ykey].dropna()
    if df.loc[y.index[0]:y.index[-1], ykey].isna().any():
        logger.warning(
            f'{ykey} signal contains NaN values within its valid range -> template fit may be distorted')

    # Extract index of pulse onset (i.e. closest to zero pulse-relative time) in valid signal
    ionset = int(np.argmin(np.abs(y.index.values)))

    # Fit template to signal, and return fitted parameters
    popt = _fit_pulse_template_from_params(y.values, fs, PD, ionset=ionset)

    # Return as series
    return pd.Series(popt)



def _bspline_basis(x, df, degree=3):
    '''
    Cubic B-spline basis on x in [0, 1].
    '''
    return np.asarray(
        dmatrix(
            f'bs(x, df={df}, degree={degree}, include_intercept=True) - 1',
            {'x': np.asarray(x)},
            return_type='dataframe',
        )
    )


def _fourier_basis(phase, nharmonics):
    '''
    Zero-mean periodic Fourier basis.
    '''
    phase = np.asarray(phase)
    columns = []

    for harmonic in range(1, nharmonics + 1):
        angle = 2 * np.pi * harmonic * phase
        columns.append(np.sin(angle))
        columns.append(np.cos(angle))

    return np.column_stack(columns)


def _ridge_fit(X, y, ridge=1e-6, penalize_intercept=False):
    '''
    Ridge regression with optional unpenalized first column.
    '''
    n_parameters = X.shape[1]
    penalty = np.eye(n_parameters) * ridge

    if not penalize_intercept:
        penalty[0, 0] = 0.0

    lhs = X.T @ X + penalty
    rhs = X.T @ y

    return np.linalg.solve(lhs, rhs)


def fit_raster_artifact(y, yb, fidx, npre=3, nharmonics=5, time_df=20, ridge=1e-5, amplitude_mode='trend'):
    '''
    Fit and subtract amplitude-modulated raster artifact using raster-phase and amplitude-dependent regression model. 

    :param y: pandas.Series MultiIndexed Series with index levels: (frame_index, row_index).
    :param yb: pandas.Series MultiIndexed Series with index levels: (frame_index, row_index).
    :param fidx: FrameIndex object containing the reference frame index.
    :param npre: number of pre-stimulus frame to use to estimate the raster phase template.
    :param nharmonics: number of Fourier harmonics used for the raster-phase template.
    :param time_df: degrees of freedom of the smooth time basis controlling the slowly varying artifact amplitude.
    :param ridge : ridge regularization strength.
    :param amplitude_mode: str
        "trend"  -> artifact amplitude = alpha + beta * phys_trend
        "smooth" -> artifact amplitude is a smooth function of time
    :return: estimated raster artifact Series
    '''
    if not y.index.equals(yb.index):
        raise ValueError('y and yb must have identical MultiIndex values.')

    # Extract arrays of detailed frame and row values
    iframe = y.index.get_level_values(Label.FRAME).to_numpy()
    irow = y.index.get_level_values(get_subframe_key(y.index)).to_numpy()  # intra-frame sample (segment or row) index
    nrows = irow.max() + 1
    nframes = len(y.index.unique(level=Label.FRAME))

    # Check that the input forms a complete frame-by-row array
    if len(y) != nframes * nrows:
        raise ValueError('Input does not form a complete frame-by-row array.')
    
    # Compute residual signal after removing the supplied baseline
    y_residual = y - yb

    # Construct normalized time vector
    cumidx = iframe * nrows + irow
    tnorm = (cumidx - cumidx.min()) / (cumidx.max() - cumidx.min())

    # Construct scan phase vector
    phase = irow / nrows

    # Construct mask for pre-stimulus frames
    prestim_frames = np.arange(fidx.iref - npre, fidx.iref)
    is_prestim = np.isin(iframe, prestim_frames)

    if is_prestim.sum() < max(4 * nharmonics, 20):
        raise ValueError('too few pre-stimulus samples for template estimation')

    # Construct periodic Fourier basis for the raster phase
    Q_phase = _fourier_basis(phase, nharmonics)

    # Estimate pre-stimulus raster template.
    beta_template = np.linalg.lstsq(
        Q_phase[is_prestim],
        y_residual[is_prestim],
        rcond=None,
    )[0]
    phase_template = Q_phase @ beta_template
    phase_template -= phase_template.mean()

    # Normalize the pre-stimulus raster template
    template_rms = np.sqrt(np.mean(phase_template**2))
    if template_rms == 0:
        raise ValueError('pre-stimulus raster template has zero variance.')
    phase_template /= template_rms

    # Normalize the external physiological trend 
    yb_centered = yb - yb[is_prestim].median()
    h_scale = yb_centered[is_prestim].abs().quantile(0.75)
    if not np.isfinite(h_scale) or h_scale == 0:
        h_scale = yb_centered.std()
    if not np.isfinite(h_scale) or h_scale == 0:
        h_scale = 1.0
    yb_scaled = yb_centered / h_scale

    # Build artifact model
    if amplitude_mode == 'trend':
        # a(t) = alpha + beta * yb(t)
        X_artifact = np.column_stack([
            phase_template,
            phase_template * yb_scaled,
        ])

    elif amplitude_mode == 'smooth':
        # a(t) = smooth spline in continuous time
        B_time = _bspline_basis(tnorm, time_df, degree=3)
        X_artifact = B_time * phase_template[:, None]

    else:
        raise ValueError("amplitude_mode must be 'trend' or 'smooth'.")

    # Include an intercept because dF/F may not be exactly centered.
    X = np.column_stack([
        np.ones(len(y)),
        X_artifact,
    ])

    # Solve the ridge regression normal equations to estimate the artifact coefficients.
    beta = _ridge_fit(X, y, ridge=ridge, penalize_intercept=False)

    # Compute the estimated artifact as the product of the design matrix and the fitted coefficients.
    artifact = X_artifact @ beta[1:]

    # Return the estimated artifact as a pandas Series
    return pd.Series(
        artifact,
        index=y.index,
        name=f'{y.name} predicted scan artifact',
    )


# ---------------------------------------------------------------------------------------
# Dose metric alignment analysis
# ---------------------------------------------------------------------------------------
# Rationale: with a two-sweep design (P sweep at fixed DC, DC sweep at fixed P), a dose metric 
# of the form P^a * DC^b is only identifiable up to monotonic transforms, i.e. only the ratio 
# n = a / b is constrained by the data. Candidate metrics therefore map onto an "equivalent 
# exponent" n of the normalized dose (P / Pref)^n * DC (see DOSE_EXPONENTS in constants), and 
# metrics sharing the same n (e.g. I_SPTA and P_SPTRMS) cannot be discriminated by this design.
# The functions below estimate n and test candidate metrics, mainly via the signed bias between 
# P sweep responses and DC sweep predictions (compute_dose_bias), with uncertainty estimated by 
# resampling datasets (bootstrap_dose_alignment).

def get_perdataset_stats(data, ykeys, hue=Label.ROI_RESP_TYPE, add_global=True, params=None):
    '''
    Compute per-dataset, per-run ROI-average statistics of output variables, i.e. the
    intermediate step of the ROI-weighted cross-dataset average computed by
    get_crossdataset_average. Saving these enables dataset-level resampling downstream.

    :param data: multi-indexed (dataset, ROI, run) trial-aggregated stats dataframe
    :param ykeys: output variable(s)
    :param hue: categorical column by which to split ROIs (default: responder type)
    :param add_global: whether to add an "all" category pooling all ROIs
    :param params: run-level parameter columns to carry over (default: P and DC)
    :return: (hue, dataset, run)-indexed dataframe with run parameters, ROI count, and mean 
        and SEM (across ROIs) of each output variable
    '''
    # Cast ykeys to iterable if needed, and set default params if not provided
    ykeys = as_iterable(ykeys)
    if params is None:
        params = [Label.P, Label.DC]

    # Define aggregation function to compute per-dataset, per-run stats on input dataframe
    def agg(df):
        # Group dataframe by dataset and run
        gby = df.groupby([Label.DATASET, Label.RUN])
        # Select first values of input params for each group
        out = gby[list(params)].first()
        # Add ROI count for each group
        out[Label.ROI_COUNT] = (df
            .reset_index(Label.ROI)
            .groupby([Label.DATASET, Label.RUN])[Label.ROI]
            .nunique()
        )
        # Add mean and SEM of each output variable for each group
        for yk in ykeys:
            mu_key, sem_key = get_propagg_keys(yk)
            out[mu_key] = gby[yk].mean()
            out[sem_key] = gby[yk].sem()
        # Return
        return out

    # Compute per-dataset stats for each hue category and optionally for all ROIs
    parts = {}
    if hue is not None:
        for k, gdata in data.groupby(hue):
            parts[k] = agg(gdata)
    if hue is None or add_global:
        parts['all'] = agg(data)
    
    # Concatenate as dataframe and return
    return pd.concat(parts, names=[hue if hue is not None else 'group'])


def get_mouse_id(dataset, with_date=True):
    '''
    Extract mouse identifier from dataset ID (date_mouse_region...)

    :param dataset: dataset ID
    :param with_date: whether to include the date in the identifier. Use True when mouse 
        labels are only unique within a date (e.g. "mouse1"), and False when they are 
        unique animal IDs reused across imaging sessions (e.g. "TR1684")
    :return: mouse identifier
    '''
    # Split by "_"
    tokens = dataset.split('_')
    # Return extracted mouse ID (or mouseID_date) 
    return '_'.join(tokens[:2]) if with_date else tokens[1]


def get_dataset_arrays(pdstats, ykey):
    '''
    Reshape per-dataset stats of a single line and ROI category into (dataset x run) arrays

    :param pdstats: (dataset, run)-indexed per-dataset stats dataframe
    :param ykey: output variable
    :return: dictionary with run-level P and DC vectors, (ndatasets x nruns) arrays of 
        ROI-average means and ROI counts, dataset and run labels
    '''
    # Get key of ROI-average mean column for output variable
    mu_key, _ = get_propagg_keys(ykey)
    # Check that each run index corresponds to the same (P, DC) condition in all datasets
    nuniq = pdstats[[Label.P, Label.DC]].groupby(Label.RUN).nunique()
    if (nuniq > 1).any().any():
        raise ValueError('inconsistent (P, DC) parameters across datasets for identical run index')
    # Reshape ROI-average means into (dataset x run) array (NaN where a run is missing)
    M = pdstats[mu_key].unstack(Label.RUN)
    # Reshape ROI counts into matching array, with zero counts for missing runs
    C = pdstats[Label.ROI_COUNT].unstack(Label.RUN).reindex_like(M)
    C = C.where(M.notna(), 0.).fillna(0.)
    # Extract (P, DC) parameters of each run, in column order
    params = pdstats[[Label.P, Label.DC]].groupby(Label.RUN).first().loc[M.columns]
    # Return as dictionary of numpy arrays and labels
    return dict(
        P=params[Label.P].values.astype(float), 
        DC=params[Label.DC].values.astype(float),
        M=M.values.astype(float), 
        C=C.values.astype(float),
        datasets=M.index.values, 
        runs=M.columns.values
    )


def aggregate_dataset_arrays(M, C, idx=None):
    '''
    Compute ROI-weighted cross-dataset mean and inter-dataset SEM for each run
    (same estimator as get_crossdataset_average with weighted=True and errprop='inter')

    :param M: (ndatasets x nruns) array of per-dataset ROI-average values
    :param C: (ndatasets x nruns) array of per-dataset ROI counts
    :param idx (optional): dataset indexes to aggregate (may contain repeats, for resampling)
    :return: 2-tuple with mean and SEM vectors
    '''
    # Select datasets to aggregate, if specified (repeated indexes count multiple times)
    if idx is not None:
        M, C = M[idx], C[idx]
    # Identify valid (non-missing) entries, and use ROI counts as weights for those
    valid = ~np.isnan(M)
    W = np.where(valid, C, 0.)
    # Compute ROI-weighted mean across datasets for each run
    mu = np.sum(W * np.nan_to_num(M), axis=0) / W.sum(axis=0)
    # Compute inter-dataset SEM for each run (unweighted, over valid datasets)
    sem = np.nanstd(M, axis=0, ddof=1) / np.sqrt(valid.sum(axis=0))
    # Return
    return mu, sem


def get_sweep_indexes(P, DC, p_ref=P_REF, dc_ref=DC_REF):
    '''
    Get run indexes of DC and P sweeps

    :param P: run-level pressure vector (MPa)
    :param DC: run-level duty cycle vector (%)
    :return: 3-tuple with:
        - DC sweep indexes (P = Pref, plus P = 0 run used as DC = 0 anchor), sorted by DC
        - P sweep indexes (DC = DCref), sorted by P
        - boolean mask of P sweep points shared with the DC sweep (P = 0 and P = Pref)
    '''
    # Identify P = 0 run (no stimulus), used as zero-dose anchor of the DC sweep
    i0 = np.where(P == 0)[0]
    # Identify DC sweep runs (P = Pref), sorted by DC, and prepend zero-dose anchor
    iDC = np.where(np.isclose(P, p_ref))[0]
    iDC = np.r_[i0, iDC[np.argsort(DC[iDC])]]
    # Identify P sweep runs (DC = DCref), sorted by P
    iP = np.where(np.isclose(DC, dc_ref))[0]
    iP = iP[np.argsort(P[iP])]
    # Flag P sweep runs that also belong to the DC sweep (P = 0 and (Pref, DCref))
    shared = np.isin(iP, iDC)
    # Return
    return iDC, iP, shared


def get_dose_coordinates(P, DC, metric=None, n=None):
    '''
    Project (P, DC) conditions onto a dose axis, either for a given metric 
    or for a normalized dose (P / Pref)^n * DC (in fraction)

    :param P: pressure (MPa)
    :param DC: duty cycle (%)
    :param metric: dose metric key
    :param n: equivalent exponent (used if metric is None)
    :return: dose vector
    '''
    # Cast inputs to float arrays
    P, DC = np.asarray(P, dtype=float), np.asarray(DC, dtype=float)
    # If no metric is given, return normalized dose (P / Pref)^n * DC (with DC in fraction)
    if metric is None:
        return (P / P_REF) ** n * DC * 1e-2
    # Otherwise, return dose metric in physical units
    return np.asarray(get_dose_metric(P, DC, metric), dtype=float)


def make_dose_predictor(x, y, kind, fit=None):
    '''
    Construct a predictor of the output variable along a dose axis, from reference data

    :param x: reference dose vector
    :param y: reference output vector
    :param kind: predictor type: "fit" (fit function specified by the fit argument), 
        any key of the fit functions dictionary (e.g. "hill_decay"), or a non-parametric
        interpolant ("pchip" or "linear", with constant extrapolation)
    :param fit: fit function key (used if kind == "fit")
    :return: predictor function
    '''
    from scipy.interpolate import PchipInterpolator
    # Sort reference data by dose
    order = np.argsort(x)
    x, y = np.asarray(x)[order], np.asarray(y)[order]
    # Non-parametric predictors: interpolate between reference points, and clip query doses 
    # to the reference range (i.e. constant extrapolation beyond the range)
    if kind in DOSE_NONPARAM_PREDICTORS:
        if kind == 'pchip':
            interp = PchipInterpolator(x, y, extrapolate=False)
        else:
            interp = interp1d(x, y, kind='linear')
        return lambda xx: interp(np.clip(xx, x[0], x[-1]))
    # Parametric predictors: resolve fit function ("fit" = line-specific function from fit table)
    fitkind = fit if kind == 'fit' else kind
    if fitkind is None:
        raise ValueError('fit function must be provided for "fit" predictor')
    # Fit function to reference data, and return predictor with fit parameters frozen 
    # (including the offset of "corrected" fit functions, evaluated on reference doses)
    popt, _, _, objfunc = compute_fit(x, y, fitkind)
    return get_fit_predictor(objfunc, popt, xref=x)


def compute_alignment_errors(y, ypred, s, shared, yrange):
    '''
    Compute alignment errors between data and predictions

    :param y: data vector
    :param ypred: predicted vector
    :param s: data SEM vector
    :param shared: boolean mask of points excluded for the "sem_noshared" error
    :param yrange: range of reference output, used to normalize the "rmse_rel" error
    :return: dictionary of errors:
        - sem: mean SEM-normalized absolute error (as in plot_response_alignment)
        - sem_noshared: same, excluding points shared with the reference sweep
        - rmse_rel: root mean squared error normalized by reference output range
    '''
    # Compute residuals, and absolute SEM-normalized residuals
    r = y - ypred
    z = np.abs(r / s)
    # Return dictionary of error definitions
    return {
        'sem': np.mean(z),
        'sem_noshared': np.mean(z[~shared]),
        'rmse_rel': np.sqrt(np.mean(r**2)) / yrange,
    }


def _floor_sem(s, rel=DOSE_SEM_FLOOR_REL):
    ''' Floor SEM vector to a fraction of its median, to avoid exploding weights '''
    s = np.asarray(s, dtype=float)
    # Compute floor value as fraction of median SEM
    floor = rel * np.nanmedian(s)
    # Replace SEMs below floor (or non-finite) by floor value
    return np.where(np.isfinite(s) & (s > floor), s, floor)


def fit_joint_dose_model(P, DC, y, s, model=DOSE_JOINT_MODEL, n=None, n_bounds=DOSE_JOINT_N_BOUNDS, 
                         n0s=DOSE_JOINT_N0S, kquantiles=DOSE_JOINT_K_QUANTILES):
    '''
    Fit a single dose-response function y = f((P / Pref)^n * DC) jointly to all conditions 
    (i.e. both sweeps), weighted by SEMs, either at fixed n or with n as a free parameter.

    :param P, DC, y, s: condition-level pressure, duty cycle, mean and SEM vectors
    :param model: fit function key (default: Hill function with exponential decay)
    :param n: fixed equivalent exponent (if None, n is fitted)
    :param n_bounds: bounds on n (if fitted)
    :param n0s: initial guesses for n (multi-start, if fitted)
    :param kquantiles: dose quantiles used as initial guesses of half-activation dose (multi-start)
    :return: dictionary with n, chi2, number of points, number of parameters, and parameters
    '''
    # Get model function, and functions providing initial guesses and bounds of its parameters
    objfunc, initfunc, boundsfunc = get_fit_functions(model)
    # Floor SEMs to avoid exploding weights for near-zero SEMs
    s = _floor_sem(s)
    # Initialize best fit (lowest chi2) across starting points
    best = dict(n=np.nan, chi2=np.inf, npts=len(y), popt=None, nparams=np.nan)
    # Starting values of n: fixed value, or multiple initial guesses if n is fitted
    starts = [n] if n is not None else list(n0s)
    for n0 in starts:
        # Project conditions onto normalized dose axis for that starting value of n, and get 
        # initial guesses and bounds of model parameters on that axis
        x0 = get_dose_coordinates(P, DC, n=n0)
        p0 = list(initfunc(x0, y))
        lb, ub = boundsfunc(x0, y)
        lb, ub = list(lb), list(ub)
        # Multi-start over half-activation dose (3rd model parameter, K)
        for qK in kquantiles:
            p0[2] = np.quantile(x0[x0 > 0], qK)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    if n is not None:
                        # Fixed n: fit model parameters on fixed dose axis (SEM-weighted)
                        popt, _ = curve_fit(
                            objfunc, x0, y, p0, sigma=s, bounds=(lb, ub), maxfev=20000)
                        ypred = objfunc(x0, *popt)
                        nfit = n
                    else:
                        # Free n: wrap model so that n (last parameter) defines the dose axis, 
                        # and fit all parameters jointly (SEM-weighted)
                        f = lambda PD, *p: objfunc(
                            get_dose_coordinates(PD[0], PD[1], n=p[-1]), *p[:-1])
                        popt, _ = curve_fit(
                            f, np.vstack((P, DC)), y, p0 + [n0], sigma=s, 
                            bounds=(lb + [n_bounds[0]], ub + [n_bounds[1]]), maxfev=20000)
                        ypred = f(np.vstack((P, DC)), *popt)
                        nfit = popt[-1]
            except (RuntimeError, ValueError):
                # Skip starting points for which the fit fails
                continue
            # Compute chi2 of fit, and keep fit if it improves over previous starting points
            chi2 = np.sum(((y - ypred) / s) ** 2)
            if chi2 < best['chi2']:
                best = dict(n=nfit, chi2=chi2, npts=len(y), popt=popt, nparams=len(popt))
    # Return best fit
    return best


def profile_dose_exponent(P, DC, y, s, ngrid=None, model=DOSE_JOINT_MODEL):
    '''
    Compute chi2 profile of joint dose model fit across a grid of fixed equivalent exponents

    :return: chi2 series indexed by n
    '''
    if ngrid is None:
        ngrid = DOSE_NGRID
    # Fit joint model at each fixed value of n, and collect chi2 values
    chi2 = [fit_joint_dose_model(P, DC, y, s, model=model, n=n)['chi2'] for n in ngrid]
    return pd.Series(chi2, index=pd.Index(ngrid, name='n'), name='chi2')


def get_isoresponse_exponents(P, DC, y, iDC, iP, p_ref=P_REF, dc_ref=DC_REF):
    '''
    Model-free estimate of the equivalent exponent n: for each intermediate P sweep point,
    find the duty cycle yielding the same response on the (rising part of the) DC sweep,
    and solve DC_eq = DCref * (P / Pref)^n for n.

    :return: series of n estimates indexed by pressure (NaN if response out of DC sweep range)
    '''
    # Extract DC sweep responses and duty cycles (P = 0 run serves as DC = 0 anchor)
    DCeff = np.where(P == 0, 0., DC)
    yd, dcd = y[iDC], DCeff[iDC]
    # Restrict DC sweep to its rising part (up to its maximum), and enforce monotonicity
    # so that it can be inverted (response -> duty cycle)
    k = np.argmax(yd) + 1
    yd, dcd = np.maximum.accumulate(yd[:k]), dcd[:k]
    isinc = np.r_[True, np.diff(yd) > 0]
    yd, dcd = yd[isinc], dcd[isinc]
    out = {}
    # For each intermediate P sweep point (0 < P < Pref)
    for i in iP:
        if not (0 < P[i] < p_ref):
            continue
        # Skip if response falls outside the range of the (rising) DC sweep
        if len(yd) < 2 or y[i] <= yd[0] or y[i] >= yd[-1]:
            out[P[i]] = np.nan
            continue
        # Find duty cycle yielding the same response on the DC sweep, by linear interpolation
        dceq = np.interp(y[i], yd, dcd)
        # Solve DCeq = DCref * (P / Pref)^n for n
        out[P[i]] = np.log(dceq / dc_ref) / np.log(P[i] / p_ref) if dceq > 0 else np.nan
    return pd.Series(out, name='n', dtype=float)


def compute_dose_bias(P, DC, mu, se, iDC, iP, fit=None, kinds=DOSE_PREDICTORS, ngrid=None,
                      pmin=DOSE_BIAS_PMIN, nmetrics=None, p_ref=P_REF):
    '''
    Compute signed alignment bias between P sweep data and DC sweep predictions, as a
    function of the equivalent dose exponent n.

    Rationale: an incorrect exponent shifts all P sweep points (P < Pref) in the same direction
    along the dose axis (too far right for n too small, too far left for n too large), yielding
    a systematic, sign-consistent misalignment rather than added scatter. The mean signed
    SEM-normalized residual separates this bias from noise (for a correct exponent, it is
    centered on zero, whereas the mean absolute residual is of order 1 under pure noise).

    Since DC sweep doses (P = Pref) do not depend on n, a single DC predictor is constructed
    per predictor kind and evaluated at the n-dependent P sweep doses. While P sweep points
    remain on the rising portion of the DC curve, the bias increases monotonically with n,
    and its zero crossing provides a sign-preserving estimate of n.

    :param P, DC, mu, se: run-level pressure, duty cycle, mean and SEM vectors
    :param iDC, iP: DC and P sweep indexes (output of get_sweep_indexes)
    :param fit: line-specific fit function key used for "fit" predictor
    :param kinds: predictor kinds
    :param ngrid: grid of equivalent exponents
    :param pmin: minimal pressure of P sweep points included in the "supra" (supra-threshold) subset
    :param nmetrics: dictionary of metric: exponent for which to report biases
    :return: dictionary of results with (quantity, method, item) keys:
        - ("bias", "<kind>|<subset>", metric): signed bias at each metric's exponent
        - ("bias_n", "<kind>|<subset>", "n=<n>"): signed bias profile over n grid
        - ("n_hat", "bias0 <kind>|<subset>", ""): exponent at which bias crosses zero
          (NaN if no crossing within grid)
        with subsets "supra" (pmin <= P < Pref) and "noshared" (0 < P < Pref), and with 
        "_unw" variants of each subset in which residuals are not SEM-normalized but normalized 
        by the range of the DC sweep response (i.e. fraction of response range)
    '''
    if ngrid is None:
        ngrid = DOSE_NGRID
    if nmetrics is None:
        nmetrics = {}
    # Extract P sweep conditions, responses and (floored) SEMs
    Pp, DCp, yp, sp = P[iP], DC[iP], mu[iP], _floor_sem(se)[iP]
    # Define P sweep subsets on which bias is computed (excluding points shared with DC sweep)
    masks = {
        'supra': (Pp >= pmin - 1e-6) & (Pp < p_ref - 1e-6),
        'noshared': (Pp > 0) & (Pp < p_ref - 1e-6),
    }
    # Residual normalization: by SEM, or by DC response range (no SEM normalization)
    yrange = np.ptp(mu[iDC])
    norms = {'': sp, '_unw': np.full_like(sp, yrange if yrange > 0 else np.nan)}
    # DC sweep doses (n-independent, P = 0 anchor mapped to zero dose)
    xDC = np.where(P[iDC] == 0, 0., DC[iDC] * 1e-2)
    out = {}
    # For each predictor kind
    for kind in kinds:
        # Construct DC sweep predictor once (DC sweep doses do not depend on n)
        try:
            pred = make_dose_predictor(xDC, mu[iDC], kind, fit=fit)
        except (ValueError, RuntimeError, TypeError):
            pred = None
        # Define function computing mean normalized residual of P sweep subset at a given n
        def get_bias(n, mask, norm):
            if pred is None or not mask.any():
                return np.nan
            # Project P sweep points onto normalized dose axis for that n
            x = get_dose_coordinates(Pp[mask], DCp[mask], n=n)
            # Mean of normalized residuals (data - DC sweep prediction)
            return np.mean((yp[mask] - pred(x)) / norm[mask])
        # For each combination of P sweep subset and residual normalization
        for (subset, mask), (suffix, norm) in product(masks.items(), norms.items()):
            mkey = f'{kind}|{subset}{suffix}'
            # Bias at the exponent of each candidate metric
            for m, n in nmetrics.items():
                out[('bias', mkey, m)] = get_bias(n, mask, norm)
            # Bias profile across the grid of exponents
            prof = np.array([get_bias(n, mask, norm) for n in ngrid])
            for n, b in zip(ngrid, prof):
                out[('bias_n', mkey, f'n={n:g}')] = b
            # Zero crossing (first sign change from negative to positive), linearly interpolated
            n0 = np.nan
            ok = np.isfinite(prof)
            ng, pr = ngrid[ok], prof[ok]
            icross = np.where((pr[:-1] < 0) & (pr[1:] >= 0))[0]
            if icross.size > 0:
                i = icross[0]
                n0 = ng[i] - pr[i] * (ng[i + 1] - ng[i]) / (pr[i + 1] - pr[i])
            out[('n_hat', f'bias0 {mkey}', '')] = n0
    # Return
    return out


def analyze_dose_alignment(P, DC, mu, se, fit=None, metrics=DOSE_METRICS, kinds=DOSE_PREDICTORS, 
                           model=DOSE_JOINT_MODEL, ngrid=None, p_ref=P_REF, dc_ref=DC_REF, bias_pmin=DOSE_BIAS_PMIN,
                           joint=True):
    '''
    Run the full set of dose alignment analyses on a single set of condition-level 
    (mean, SEM) data.

    :param P, DC, mu, se: run-level pressure, duty cycle, mean and SEM vectors
    :param fit: line-specific fit function key used for "fit" predictor
    :param metrics: candidate dose metrics
    :param kinds: predictor kinds for DC sweep -> P sweep alignment
    :param model: function used for joint dose model fit
    :param ngrid: grid of equivalent exponents for non-parametric alignment scans
    :param bias_pmin: minimal pressure of P sweep points used for supra-threshold signed bias
    :param joint: whether to run joint model fits (computationally dominant step; 
        if False, joint fit outputs are set to NaN)
    :return: series indexed by (quantity, method, item), with:
        - ("delta", "<predictor>|<error>", metric): alignment errors per metric
        - ("n_hat", "joint <model>", ""): equivalent exponent from joint fit (free n)
        - ("dchi2", "joint <model>", "n=<n>"): chi2 increase at fixed n of each metric
        - ("redchi2", "joint <model>", ""): reduced chi2 of joint fit (free n)
        - ("n_hat", "argmin <predictor>", ""): n minimizing SEM-normalized alignment error 
          with non-parametric predictors
        - ("n_hat", "iso P=<P>", ""): model-free iso-response exponents
        - ("bias", "<predictor>|<subset>", metric): signed alignment bias per metric 
          (see compute_dose_bias)
        - ("bias_n", "<predictor>|<subset>", "n=<n>"): signed bias profile across exponents
        - ("n_hat", "bias0 <predictor>|<subset>", ""): exponent at which signed bias vanishes
    '''
    if ngrid is None:
        ngrid = DOSE_NGRID
    # Drop conditions without valid data (e.g. resamples containing no dataset with that run)
    valid = np.isfinite(mu)
    if not valid.all():
        P, DC, mu, se = P[valid], DC[valid], mu[valid], se[valid]
    # Get DC and P sweep indexes, and flags of P sweep points shared with DC sweep
    iDC, iP, shared = get_sweep_indexes(P, DC, p_ref=p_ref, dc_ref=dc_ref)
    # Get (floored) SEMs of P sweep points, and range of DC sweep response
    se_P = _floor_sem(se)[iP]
    yrange = np.ptp(mu[iDC])
    out = {}

    # Alignment errors of DC sweep predictor evaluated on P sweep, per metric and predictor
    for metric in metrics:
        # Project all conditions onto metric's dose axis
        x = get_dose_coordinates(P, DC, metric=metric)
        for kind in kinds:
            # Construct predictor from DC sweep, and evaluate it at P sweep doses
            try:
                pred = make_dose_predictor(x[iDC], mu[iDC], kind, fit=fit)
                errs = compute_alignment_errors(mu[iP], pred(x[iP]), se_P, shared, yrange)
            except (ValueError, RuntimeError, TypeError):
                errs = {k: np.nan for k in DOSE_ERRORS}
            for errkey, val in errs.items():
                out[('delta', f'{kind}|{errkey}', metric)] = val

    # Joint fit with free exponent, and chi2 penalty at each metric's exponent
    # (computationally dominant step: can be skipped, in which case outputs are set to NaN)
    jkey = f'joint {model}'
    nrefs = sorted(set(DOSE_EXPONENTS[m] for m in metrics))
    if joint:
        # Fit model to all conditions of both sweeps, with free n
        ifit = np.unique(np.r_[iDC, iP])
        free = fit_joint_dose_model(P[ifit], DC[ifit], mu[ifit], se[ifit], model=model)
        out[('n_hat', jkey, '')] = free['n']
        dof = free['npts'] - free['nparams']
        out[('redchi2', jkey, '')] = free['chi2'] / dof if dof > 0 else np.nan
        # Refit at each metric's exponent, and compute chi2 increase w.r.t. free fit
        for n in nrefs:
            fixed = fit_joint_dose_model(P[ifit], DC[ifit], mu[ifit], se[ifit], model=model, n=n)
            out[('dchi2', jkey, f'n={n:g}')] = fixed['chi2'] - free['chi2']
    else:
        out[('n_hat', jkey, '')] = np.nan
        out[('redchi2', jkey, '')] = np.nan
        for n in nrefs:
            out[('dchi2', jkey, f'n={n:g}')] = np.nan

    # Exponent minimizing alignment error with non-parametric predictors
    # (scan of unsigned SEM-normalized error over the grid of exponents)
    for kind in DOSE_NONPARAM_PREDICTORS:
        errs = []
        for n in ngrid:
            x = get_dose_coordinates(P, DC, n=n)
            try:
                pred = make_dose_predictor(x[iDC], mu[iDC], kind)
                errs.append(compute_alignment_errors(mu[iP], pred(x[iP]), se_P, shared, yrange)['sem'])
            except ValueError:
                errs.append(np.nan)
        out[('n_hat', f'argmin {kind}', '')] = ngrid[np.nanargmin(errs)] if np.any(np.isfinite(errs)) else np.nan

    # Model-free iso-response exponents
    for Pval, n in get_isoresponse_exponents(P, DC, mu, iDC, iP, p_ref=p_ref, dc_ref=dc_ref).items():
        out[('n_hat', f'iso P={Pval:g}', '')] = n

    # Signed alignment bias profiles, metric biases and zero-crossing exponents
    out.update(compute_dose_bias(
        P, DC, mu, se, iDC, iP, fit=fit, kinds=kinds, ngrid=ngrid, pmin=bias_pmin,
        nmetrics={m: DOSE_EXPONENTS[m] for m in metrics}))

    # Assemble results into (quantity, method, item)-indexed series, and return
    s = pd.Series(out, dtype=float)
    s.index.names = ['quantity', 'method', 'item']
    return s


def _analyze_dose_alignment_quiet(*args, **kwargs):
    ''' Run analyze_dose_alignment with logging and warnings silenced '''
    # Store current logging level and raise it to ERROR
    level = logger.level
    logger.setLevel(logging.ERROR)
    # Run analysis with warnings silenced, and restore logging level afterwards
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return analyze_dose_alignment(*args, **kwargs)
    finally:
        logger.setLevel(level)


def bootstrap_dose_alignment(pdstats, ykey, nboot=DOSE_NBOOT, resample='dataset', loo=True, 
                             seed=0, n_jobs=1, joint_boot=True, **kwargs):
    '''
    Assess robustness of dose alignment analyses by resampling datasets (or mice) with 
    replacement, recomputing the ROI-weighted cross-dataset average and re-running all 
    analyses on each draw. Resampling whole datasets preserves the correlation between 
    conditions recorded in the same field of view, and therefore keeps metric comparisons paired.

    :param pdstats: (dataset, run)-indexed per-dataset stats of a single line & ROI category
    :param ykey: output variable
    :param nboot: number of bootstrap draws
    :param resample: resampling unit: "dataset" or "mouse" (cluster bootstrap)
    :param loo: whether to also run leave-one-unit-out analyses
    :param seed: random seed
    :param n_jobs: number of parallel jobs (joblib)
    :param joint_boot: whether to run joint model fits on bootstrap draws (if False, joint fits 
        are only run on observed and leave-one-out samples, which speeds up computations ~10-fold)
    :param kwargs: additional arguments passed to analyze_dose_alignment
    :return: dataframe of analysis results, indexed by (sample type, sample ID), with 
        sample type in ("observed", "boot", "loo")
    '''
    # Reshape per-dataset stats into (dataset x run) arrays
    arr = get_dataset_arrays(pdstats, ykey)
    P, DC, M, C = arr['P'], arr['DC'], arr['M'], arr['C']
    datasets = arr['datasets']
    # Define resampling unit of each dataset (dataset itself, or mouse)
    if resample == 'dataset':
        units = datasets
    elif resample == 'mouse':
        units = np.array([get_mouse_id(d) for d in datasets])
    else:
        raise ValueError(f'invalid resampling unit: "{resample}"')
    # Map each unique unit to the indexes of its datasets
    uunits = np.unique(units)
    unit_idxs = {u: np.where(units == u)[0] for u in uunits}

    # Construct dataset index sets for each sample: observed (all datasets), bootstrap draws 
    # (units sampled with replacement) and leave-one-out (all units but one)
    rng = np.random.default_rng(seed)
    samples = {('observed', 0): None}
    for b in range(nboot):
        draw = rng.choice(uunits, size=uunits.size, replace=True)
        samples[('boot', b)] = np.concatenate([unit_idxs[u] for u in draw])
    if loo:
        for u in uunits:
            samples[('loo', u)] = np.where(units != u)[0]
    
    logger.info(
        f'running dose alignment analyses on {len(samples)} samples '
        f'({nboot} {resample}-level bootstrap draws{", leave-one-out" if loo else ""}) '
        f'from {len(datasets)} datasets ({uunits.size} {resample} units)...')

    # Define function running all analyses on a given sample
    def run(key, idx):
        # Aggregate selected datasets into condition-level mean and SEM
        with warnings.catch_warnings():
            # (conditions present in a single resampled dataset have undefined SEM)
            warnings.simplefilter('ignore', RuntimeWarning)
            mu, se = aggregate_dataset_arrays(M, C, idx=idx)
        # Run analyses (skipping joint fits on bootstrap draws if joint_boot is False)
        joint = joint_boot or key[0] != 'boot'
        return _analyze_dose_alignment_quiet(P, DC, mu, se, joint=joint, **kwargs)

    # Run analyses on all samples, serially or in parallel
    if n_jobs == 1:
        results = [run(key, idx) for key, idx in tqdm(samples.items())]
    else:
        from joblib import Parallel, delayed
        results = Parallel(n_jobs=n_jobs)(delayed(run)(key, idx) for key, idx in samples.items())
    
    # Assemble results into (sample type, sample ID)-indexed dataframe, and return
    res = pd.concat(results, axis=1, keys=list(samples.keys())).T
    res.index.names = ['sample', 'sample ID']
    return res


def get_metric_win_rates(res, sample='boot'):
    '''
    Compute the fraction of samples in which each metric yields the lowest alignment error,
    for each (predictor, error) method

    :param res: dose alignment results dataframe (output of bootstrap_dose_alignment)
    :return: (method x metric) dataframe of win rates
    '''
    # Extract alignment errors of selected sample type
    delta = res.loc[sample, 'delta']
    rates = {}
    # For each (predictor, error) method
    for method in delta.columns.unique('method'):
        # Keep samples with valid errors for all metrics
        d = delta[method].dropna(how='any')
        if len(d) == 0:
            continue
        # Identify metric with lowest error in each sample, and compute frequency of each metric
        winners = d.idxmin(axis=1)
        rates[method] = winners.value_counts(normalize=True).reindex(d.columns, fill_value=0.)
    rates = pd.DataFrame(rates).T
    rates.index.name = 'method'
    rates.columns.name = 'metric'
    return rates


def get_metric_contrasts(res, ref=Label.ISPTA):
    '''
    Compute paired alignment error differences (delta_metric - delta_ref) for each 
    sample, method and alternative metric (positive values favor the reference metric)

    :return: dataframe of contrasts with (method, metric) columns
    '''
    delta = res['delta']
    out = {}
    # For each method and alternative metric, compute error difference w.r.t. reference metric
    for method in delta.columns.unique('method'):
        d = delta[method]
        for m in d.columns:
            if m != ref:
                out[(method, m)] = d[m] - d[ref]
    out = pd.DataFrame(out)
    out.columns.names = ['method', 'metric']
    return out


def summarize_dose_bootstrap(res, ci=DOSE_CI):
    '''
    Summarize dose alignment bootstrap results: observed value, bootstrap median and 
    percentile confidence interval, and leave-one-out range, for each quantity

    :return: summary dataframe
    '''
    # Tail probability on each side of the confidence interval
    alpha = (1 - ci) / 2
    # Extract observed values and bootstrap samples
    obs = res.loc['observed'].iloc[0]
    boot = res.loc['boot']
    # Compute observed value, bootstrap median, percentile CI and fraction of valid draws
    summary = pd.DataFrame({
        'observed': obs,
        'boot median': boot.median(),
        f'CI{ci * 100:.0f} lb': boot.quantile(alpha),
        f'CI{ci * 100:.0f} ub': boot.quantile(1 - alpha),
        'boot valid frac': boot.notna().mean(),
    })
    # Add leave-one-out range, if available
    if 'loo' in res.index.unique('sample'):
        loo = res.loc['loo']
        summary['LOO min'] = loo.min()
        summary['LOO max'] = loo.max()
    return summary


# ---------------------------------------------------------------------------------------
# Matched-dose design analysis (conditions pairs with matched I_SPTA but different P & DC)
# ---------------------------------------------------------------------------------------
# Rationale: two conditions with the same I_SPTA (P^2 * DC) but different (P, DC) combinations
# have different doses under any metric with equivalent exponent n != 2. Writing the dose as
# D = P^n * DC = I_SPTA * P^(n - 2) (up to constants), a response model locally linear in log D:
#     y = a + b * log2(I_SPTA) + c * log2(P),   with c = b * (n - 2)
# yields n = 2 + c / b. A null pressure effect at matched I_SPTA (c = 0) therefore implies n = 2,
# irrespective of the shape of the dose-response function.

def get_matched_dose_frame(df, ykey, units=None, level_decimals=0, extra=None):
    '''
    Assemble a tidy per-run frame for matched-dose analyses

    :param df: (dataset, run)-indexed per-dataset stats (output of get_perdataset_stats), 
        with P, DC, PRF, I_SPTA and run ID columns
    :param ykey: output variable
    :param units (optional): mapping of dataset to resampling unit (e.g. mouse ID)
    :param level_decimals: decimals used to round I_SPTA into matched dose levels
    :param extra (optional): dictionary of additional columns to carry over, as 
        {name in output frame (must be a valid formula term): column key in input}
    :return: dataframe with response, log-transformed dose parameters and grouping columns
    '''
    # Get key of ROI-average mean column, and dataset of each run
    mu_key, _ = get_propagg_keys(ykey)
    datasets = df.index.get_level_values(Label.DATASET)
    # Assemble frame with response, log-transformed dose parameters (used as model predictors),
    # raw parameters, matched dose level (rounded I_SPTA), run ID, and grouping columns 
    # (dataset as random-effect group, and resampling unit)
    out = pd.DataFrame({
        'y': df[mu_key].values,
        'log2I': np.log2(df[Label.ISPTA].values),
        'log2P': np.log2(df[Label.P].values),
        'log10PRF': np.log10(df[Label.PRF].values),
        'PRF': df[Label.PRF].values,
        'DC': df[Label.DC].values,
        'P': df[Label.P].values,
        'level': df[Label.ISPTA].round(level_decimals).values,
        'runid': df[Label.RUNID].values,
        'group': datasets,
        'unit': datasets if units is None else datasets.map(units),
    })
    # Add extra columns, if any
    if extra is not None:
        for name, key in extra.items():
            out[name] = df[key].values
    # Drop runs without response, and return
    return out.dropna(subset=['y']).reset_index(drop=True)


def get_matched_dose_pairs(d):
    '''
    Extract complete matched-dose pairs (same dataset, PRF and dose level, different DC)

    :param d: tidy matched-dose frame (output of get_matched_dose_frame)
    :return: (dataset, PRF, level)-indexed dataframe with responses of low-DC and high-DC
        conditions, their difference (low DC - high DC), and the log2 pressure ratio
    '''
    # Pivot responses and log pressures so that each row is a (dataset, PRF, level) pair,
    # with one column per duty cycle
    piv = d.pivot_table(index=['group', 'PRF', 'level'], columns='DC', values=['y', 'log2P'])
    # Check that each pair contains exactly two duty cycles
    dcs = sorted(piv['y'].columns)
    if len(dcs) != 2:
        raise ValueError(f'expected 2 duty cycles per matched-dose pair, found {dcs}')
    lo, hi = dcs
    # Extract responses of low-DC (high P) and high-DC (low P) conditions, and log2 pressure 
    # ratio, keeping only complete pairs
    pairs = pd.DataFrame({
        'y_lowDC': piv[('y', lo)],
        'y_highDC': piv[('y', hi)],
        'dlog2P': piv[('log2P', lo)] - piv[('log2P', hi)],
    }).dropna()
    # Compute response difference within each pair (low DC - high DC)
    pairs['diff'] = pairs['y_lowDC'] - pairs['y_highDC']
    pairs.index.names = [Label.DATASET, Label.PRF, 'level']
    pairs.attrs['DCs'] = (lo, hi)
    return pairs


def fit_matched_dose_model(d, covariates=MATCHED_DOSE_COVARIATES, lrt=False):
    '''
    Fit mixed models (random intercept per dataset) to matched-dose data, and derive:
        - n: equivalent dose exponent (n = 2 + c / b)
        - b: response change per doubling of I_SPTA
        - c: response change per doubling of P at fixed I_SPTA
        - PRF slope: response change per decade of PRF
        - PRF equiv. factor: I_SPTA fold-change producing the same effect as the 
          PRF change spanned by the data
    and optionally a likelihood ratio test of categorical PRF effects (main + interaction
    with dose level).

    :param d: tidy matched-dose frame (output of get_matched_dose_frame)
    :param covariates: additional covariates (default: run ID, i.e. position in experiment)
    :param lrt: whether to run the PRF likelihood ratio test
    :return: series of estimates
    '''
    import statsmodels.formula.api as smf
    # Formula string for additional covariates
    cov = ''.join(f' + {c}' for c in covariates)
    # Fit mixed model with I_SPTA, pressure and PRF slopes (random intercept per dataset)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = smf.mixedlm(f'y ~ log2I + log2P + log10PRF{cov}', d, groups=d['group']).fit(reml=False)
    # Extract I_SPTA (b), pressure at fixed I_SPTA (c) and PRF (s) slopes
    b, c, s = m.params['log2I'], m.params['log2P'], m.params['log10PRF']
    # Number of PRF decades spanned by the data
    prf_decades = np.log10(d['PRF'].max() / d['PRF'].min())
    # Derive dose exponent (n = 2 + c / b) and PRF effect expressed as equivalent I_SPTA 
    # fold-change (I_SPTA factor producing the same response change as the full PRF range)
    out = {
        'n': 2 + c / b,
        'b (per I_SPTA doubling)': b,
        'c (per P doubling | I_SPTA)': c,
        'c p-value': m.pvalues['log2P'],
        'PRF slope (per decade)': s,
        'PRF slope SE': m.bse['log10PRF'],
        'PRF slope p-value': m.pvalues['log10PRF'],
        'PRF equiv. I_SPTA factor': 2 ** (s * prf_decades / b),
    }
    # Add covariate coefficients and p-values
    for cv in covariates:
        out[f'{cv} coef'] = m.params[cv]
        out[f'{cv} p-value'] = m.pvalues[cv]
    # Optionally, test categorical PRF effects (main + interaction with dose level) by 
    # likelihood ratio between models with and without PRF terms
    if lrt:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            full = smf.mixedlm(f'y ~ C(level) * C(PRF) + C(DC){cov}', d, groups=d['group']).fit(reml=False)
            null = smf.mixedlm(f'y ~ C(level) + C(DC){cov}', d, groups=d['group']).fit(reml=False)
        stat = 2 * (full.llf - null.llf)
        dof = len(full.fe_params) - len(null.fe_params)
        out.update({'PRF LRT chi2': stat, 'PRF LRT df': dof, 'PRF LRT p-value': chi2.sf(stat, dof)})
    return pd.Series(out)


def fit_matched_dose_model_by_level(d, covariates=MATCHED_DOSE_COVARIATES, lrt=False):
    '''
    Fit matched-dose mixed models (random intercept per dataset) with level-specific pressure 
    and PRF slopes, to test whether the dose exponent and PRF dependence differ between 
    matched I_SPTA levels. Derives, for each level L:
        - c [L]: response change per doubling of P at fixed I_SPTA
        - n [L]: equivalent dose exponent (2 + c [L] / b, with b the I_SPTA slope of the 
          common-slope model, since b is poorly identified once pressure slopes are level-specific)
        - PRF slope [L]: response change per decade of PRF (and its p-value)
        - PRF equiv. I_SPTA factor [L]: I_SPTA fold-change producing the same effect as 
          the PRF change spanned by the data
    and p-values of level differences in pressure and PRF slopes (Wald tests of interaction 
    terms vs. the lowest level). If lrt is True, also runs a likelihood ratio test of 
    categorical PRF effects within each level.

    :param d: tidy matched-dose frame (output of get_matched_dose_frame)
    :param covariates: additional covariates (default: run ID, i.e. position in experiment)
    :param lrt: whether to run per-level PRF likelihood ratio tests
    :return: series of estimates
    '''
    import statsmodels.formula.api as smf
    # Formula string for additional covariates
    cov = ''.join(f' + {c}' for c in covariates)
    # Add level indicator columns (is0, is1, ...), used to build level-specific slopes
    levels = np.sort(d['level'].unique())
    d = d.copy()
    for i, lvl in enumerate(levels):
        d[f'is{i}'] = (d['level'] == lvl).astype(float)
    # Cell-means parameterization: level-specific pressure and PRF slopes
    pterms = ' + '.join(f'is{i}:log2P + is{i}:log10PRF' for i in range(len(levels)))
    # Reference parameterization: common slopes + level differences (w.r.t. lowest level)
    iterms = ''.join(f' + is{i}:log2P + is{i}:log10PRF' for i in range(1, len(levels)))
    # Fit common-slope model (for I_SPTA slope), cell-means model (for level-specific slopes),
    # and reference model (for tests of level differences)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m0 = smf.mixedlm(f'y ~ log2I + log2P + log10PRF{cov}', d, groups=d['group']).fit(reml=False)
        m = smf.mixedlm(f'y ~ log2I + {pterms}{cov}', d, groups=d['group']).fit(reml=False)
        mi = smf.mixedlm(f'y ~ log2I + log2P + log10PRF{iterms}{cov}', d, groups=d['group']).fit(reml=False)
    # I_SPTA slope from common-slope model, and number of PRF decades spanned by the data
    b = m0.params['log2I']
    prf_decades = np.log10(d['PRF'].max() / d['PRF'].min())
    out = {'b (per I_SPTA doubling)': b}
    # Derive level-specific pressure slope, dose exponent, PRF slope and PRF effect
    for i, lvl in enumerate(levels):
        key = f'{lvl:g} W/cm2'
        c, s = m.params[f'is{i}:log2P'], m.params[f'is{i}:log10PRF']
        out[f'n [{key}]'] = 2 + c / b
        out[f'c [{key}]'] = c
        out[f'PRF slope [{key}]'] = s
        out[f'PRF slope p-value [{key}]'] = m.pvalues[f'is{i}:log10PRF']
        out[f'PRF equiv. I_SPTA factor [{key}]'] = 2 ** (s * prf_decades / b)
    # Extract p-values of level differences in pressure and PRF slopes (interaction terms)
    for i in range(1, len(levels)):
        key = f'{levels[i]:g} vs {levels[0]:g} W/cm2'
        out[f'c difference p-value [{key}]'] = mi.pvalues[f'is{i}:log2P']
        out[f'PRF slope difference p-value [{key}]'] = mi.pvalues[f'is{i}:log10PRF']
    # Optionally, test categorical PRF effects within each level by likelihood ratio
    if lrt:
        for lvl in levels:
            dl = d[d['level'] == lvl]
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                full = smf.mixedlm(f'y ~ C(PRF) + log2P{cov}', dl, groups=dl['group']).fit(reml=False)
                null = smf.mixedlm(f'y ~ log2P{cov}', dl, groups=dl['group']).fit(reml=False)
            stat = 2 * (full.llf - null.llf)
            dof = len(full.fe_params) - len(null.fe_params)
            out[f'PRF LRT p-value [{lvl:g} W/cm2]'] = chi2.sf(stat, dof)
    return pd.Series(out)


def bootstrap_matched_dose_model(d, nboot=DOSE_NBOOT, loo=True, seed=0, exclude_prfs=None, 
                                 covariates=MATCHED_DOSE_COVARIATES, fitfunc=None):
    '''
    Bootstrap matched-dose model estimates by resampling units (column "unit" of the frame, 
    e.g. datasets or mice) with replacement. Resampled copies of a unit are relabeled so 
    that they count as distinct groups in the mixed model.

    :param d: tidy matched-dose frame (output of get_matched_dose_frame)
    :param nboot: number of bootstrap draws
    :param loo: whether to also run leave-one-unit-out fits
    :param exclude_prfs (optional): PRF values to exclude
    :param fitfunc (optional): model fitting function with signature (d, covariates, lrt) 
        returning a series of estimates (default: fit_matched_dose_model)
    :return: dataframe of estimates, indexed by (sample type, sample ID), with sample type 
        in ("observed", "boot", "loo")
    '''
    # Default fit function
    if fitfunc is None:
        fitfunc = fit_matched_dose_model
    # Exclude specified PRFs, if any
    if exclude_prfs is not None:
        d = d[~d['PRF'].isin(as_iterable(exclude_prfs))].reset_index(drop=True)
    # Split frame by resampling unit
    uunits = d['unit'].unique()
    byunit = {u: d[d['unit'] == u] for u in uunits}
    rng = np.random.default_rng(seed)
    logger.info(
        f'fitting matched-dose model on {nboot} bootstrap draws over {uunits.size} units'
        f'{" + leave-one-out" if loo else ""}...')
    # Fit model on observed data (with likelihood ratio tests)
    results = {('observed', 0): fitfunc(d, covariates=covariates, lrt=True)}
    # Fit model on bootstrap draws: sample units with replacement, and relabel resampled 
    # copies as distinct random-effect groups
    for ib in tqdm(range(nboot)):
        draw = rng.choice(uunits, uunits.size, replace=True)
        db = pd.concat([
            byunit[u].assign(group=byunit[u]['group'].astype(str) + f'_{i}') 
            for i, u in enumerate(draw)], ignore_index=True)
        try:
            results[('boot', ib)] = fitfunc(db, covariates=covariates)
        except (ValueError, np.linalg.LinAlgError):
            # Skip draws for which the fit fails
            pass
    # Fit model on leave-one-unit-out samples
    if loo:
        for u in uunits:
            results[('loo', u)] = fitfunc(d[d['unit'] != u], covariates=covariates)
    # Assemble results into (sample type, sample ID)-indexed dataframe, and return
    res = pd.DataFrame(results).T
    res.index.names = ['sample', 'sample ID']
    return res
