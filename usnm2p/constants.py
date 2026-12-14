# -*- coding: utf-8 -*-
# @Author: Theo Lemaire
# @Date:   2021-10-13 11:13:26
# @Last Modified by:   Theo Lemaire
# @Last Modified time: 2026-12-12 22:44:07

''' Collection of constants used throughout the code base. '''

from string import ascii_lowercase
import numpy as np
import pandas as pd
import seaborn as sns

# Conda environment name
ENV_NAME = 'usnm2p'

###################################### LABELS ######################################

class Label:

    UNKNOWN = '???'  # unknown key

    # Greek letters
    ALPHA = '\u03B1'
    BETA = '\u03B2'
    PI = '\u03C0'
    TAU = '\u03C4'

    # Stimulation
    P = 'P (MPa)'
    DC = 'DC (%)'
    ISPPA = 'I_SPPA (W/cm2)'  # spatial peak, pulse average acoustic intensity
    ISPTA = 'I_SPTA (W/cm2)'  # spatial peak, temporal average acoustic intensity
    PSPTA = 'P_SPTA (MPa)'   # spatial peak, temporal average pressure
    PSPPRMS = 'P_SPPRMS (MPa)'  # spatial peak, pulse RMS pressure
    PSPTRMS = 'P_SPTRMS (MPa)'  # spatial peak, temporal RMS pressure 
    ISPPRMS = 'I_SPPRMS (W/cm2)'  # spatial peak, pulse RMS intensity
    ISPTRMS = 'I_SPTRMS (W/cm2)'  # spatial peak, temporal RMS intensity
    PRF = 'PRF (Hz)'
    DUR = 'duration (s)'
    DUR_MS = 'duration (ms)'
    TSTIM = 'tstim (s)'

    # Acquisition
    FPS = 'fps'  # frame per second
    LPF = 'lpf'  # lines per frame
    BIDIRSCAN = 'is_bidir_scanning'
    TDWELL = 'dwell_time'  # dwell time
    TLINE = 'line_period'  # line period
    TFRAME = 'frame_period'  # frame period (s)
    NPIXPERSEG = 'npix_per_seg'  # number of pixels per segment
    NPERTRIAL = 'trial_length'
    NTRIALS = 'ntrials'
    SUFFIX = 'suffix'
    OFFSET = 'offset (mm)'
    TRIG = 'trigger'
    DELAY = 'delay'

    # Dataset
    LINE = 'line'
    MOUSE = 'mouse'
    DATE = 'date'
    DATASET = 'dataset'
    LAYER = 'layer'    
    SPECIMEN = 'specimen'
    LOCATION = 'location'
    CONDITION = 'condition'

    # Frequency analysis
    FREQ = 'frequency (Hz)'
    FREQ_MHZ = 'frequency (MHz)'
    PSPECTRUM = 'Power spectrum'
    PSPECTRUM_DB = 'Power spectrum (dB)'

    # Data indexes
    REC = 'recording'
    RUN = 'run'
    RUNID = 'run ID'
    TRIAL = 'trial'
    CH = 'channel'
    CYCLE = 'cycle'
    PULSE = 'pulse'
    FRAME = 'frame'
    COL = 'col'
    ROW = 'row'
    SEGMENT = 'segment'  # group of consecutive pixels along the scan path (in acquisition order)
    SAMPLE = 'sample'
    FRAMEROW = 'frame row'
    STIMFRAME = 'stimulus frame'
    ROI = 'ROI'
    ISTART = 'istart'
    ITI = 'iti'  # inter-trial interval

    # Time signals
    TIMESTAMP = 'timestamp'
    TIME = 'time (s)'
    TIME_MIN = 'time (min)'
    ELAPSED_TIME = 'elapsed time (s)'
    REL_TIME = 'relative time (s)'
    PULSERELTIME = 'time w.r.t pulse onset (ms)'
    HOURS = 'hours'
    TRIALPHASE = 'trial phase (rad)'
    PHASE = 'phase (rad)'
    ANGLE = 'angle (rad)'  # i.e. unwrapped phase
    ITPC = 'ITPC'  # inter-trial phase coherence

    # Fluorescence signals
    ENV = 'envelope'
    F_ROI = 'F_ROI (a.u.)'
    MAX_F_ROI = f'max {F_ROI}'
    F_NEU = 'F_neu (a.u.)'
    F = 'F (a.u.)'
    F0 = 'F0 (a.u.)'
    F_DETRENDED = 'F_detrended (a.u.)'
    F0_DETRENDED = 'F0 detrended (a.u.)'
    DF = '\u0394F'
    DFF = '\u0394F/F0'
    ZSCORE = f'Z({DFF})'
    REL_DFF = f'{DFF} - {DFF}_stim'
    REL_ZSCORE = f'{ZSCORE} - {ZSCORE}_stim'
    EVENT_RATE = 'event rate (Hz)'

    # Temperature signals
    TEMP = 'T (°C)'
    REL_TEMP = f'Δ{TEMP}'
    MAX_REL_TEMP = f'max {REL_TEMP}'

    # Spatial coordinates
    X_MM = 'x (mm)'
    Y_MM = 'y (mm)'
    Z_MM = 'z (mm)'

    # Displacement & velocities
    X_PX = 'x (pixels)'
    Y_PX = 'y (pixels)'
    DISTANCE_PX = 'd (pixels)'
    DISTANCE_UM = 'd (um)'
    SPEED_UM_FRAME = 'v (um/frame)'
    SPEED_UM_S = 'v (um/s)'

    # Statistics
    PEAK_DISP_VEL = 'peak displacement velocity (um/s)'
    AVG_DISP_VEL = 'average displacement velocity (um/s)'
    DISCARDED = 'discarded'
    MOTION = 'motion'
    OUTLIER = 'outlier'
    EVENT = 'event'

    # Trial activity & related measures
    PRESTIM_ACTIVITY = 'pre-stim cell activity?'
    PCT_PREACTIVE_CELLS = '% pre-stim active cells'
    PRESTIM_POP_ACTIVITY = 'pre-stim population activity?'
    PRESTIM_INHIBITION = 'pre-stim cell inhibition?'
    PRESTIM_OUTLIER = 'pre-stimulus outlier?'
    RESP_TYPE = 'response type'
    PRESTIM_RATE = 'pre-stim rate'
    IS_RESP = 'trial response?'
    PCT_RESP_CELLS = '% responding cells'
    RESP_FRAC = 'responder fraction'
    POS_COND = 'positive condition?'

    # ROI classification 
    CH2_ROI_PROB = 'CH2 ROI prob.'
    CH2_ROI = 'CH2 ROI?'
    ROI_COUNT = '# ROIs'
    ROI_DENSITY = 'cells / mm2'
    NPOS_CONDS = f'# {POS_COND[:-1]}s'
    IS_RESP_ROI = 'responsive ROI?'
    ROI_RESP_TYPE = 'responder type'

    # Stats columns that should be merged to timeseries before plotting 
    # response traces
    MERGE_UPON_PLT = [
        FPS, 
        DUR,
        P, 
        DC, 
        PRF,
        ISPTA
    ]

    # Labels that must be renamed upon aggregation 
    RENAME_UPON_AGG = {
        PRESTIM_ACTIVITY: PRESTIM_RATE
    }

    # Labels that must be "resolved" upon aggregation
    RESOLVE_UPON_AGG = [
        P,
        DC,
        ISPPA,
        ISPTA,
        PSPTA,
        PSPPRMS,
        PSPTRMS,
        ISPPRMS,
        ISPTRMS,
        PRF,
        DUR,
        FPS
    ]

    # Exclusion criteria
    POORSEG = 'poor segmentation'	
    DEADCELLS = 'potential dead cells'
    NORESP = 'no/weak response'
    STRONGRESP = 'abnormal response amplitudes'
    DROP5060DC = 'abnormal drop 50-60% DC'
    DROP0406MPA = 'abnormal drop 0.4-0.6 MPa'
    UNSTABLEFO = 'large variation in fluorescence baseline'


# List of direct stimulation parameters
DIRECT_STIM_PARAMS = [
    Label.P,
    Label.DC,
    Label.PRF,
    Label.DUR,
    Label.FREQ,
    Label.SUFFIX,
]

# List of indirect stimulation parameters (derived from direct stimulation parameters)
INDIRECT_STIM_PARAMS = [
    Label.ISPPA,
    Label.ISPTA,
    Label.PSPTA,
    Label.PSPPRMS,
    Label.PSPTRMS,
    Label.ISPPRMS,
    Label.ISPTRMS,
]


# Names used for intermediate data directories along the analysis pipeline
class DataRoot:
    
    FIG = 'figs'
    RAW_BRUKER = 'raw_bruker'
    RAW_BERGAMO = 'raw_bergamo'
    STACKED = 'stacked'
    SEGAVG = 'segavg'
    PULSEDIP = 'pulsedip'
    RESAMPLED = 'resampled'
    SPLIT = 'split'
    MODEL = 'model'
    SUBSTITUTED = 'substituted'
    CORRECTED = 'corrected'
    FILTERED = 'filtered'
    SEGMENTED = 'segmented'
    CONDITIONED = 'conditioned'
    PROCESSED = 'processed'
    LINEAGG = 'lineagg'


# Response and responders type
RTYPE_MAP = {
    -1: 'negative',
    0: 'weak',
    1: 'positive'
}
RTYPE = pd.api.types.CategoricalDtype(
    categories=list(RTYPE_MAP.values()), ordered=True)


# Stats fields used to compute trial validity  
TRIAL_VALIDITY_KEYS = [
    Label.DISCARDED,
    Label.MOTION,
    # Label.OUTLIER,
    Label.PRESTIM_ACTIVITY,
    Label.PRESTIM_POP_ACTIVITY,
    Label.PRESTIM_INHIBITION,
] 

###################################### MISCELLANEOUS ######################################

IND_LETTERS = list(ascii_lowercase[8:])  # generic index letters

# SI units prefixes
SI_POWERS = {
    'y': -24,  # yocto
    'z': -21,  # zepto
    'a': -18,  # atto
    'f': -15,  # femto
    'p': -12,  # pico
    'n': -9,   # nano
    'u': -6,   # micro
    'm': -3,   # mili
    '': 0,     # None
    'k': 3,    # kilo
    'M': 6,    # mega
    'G': 9,    # giga
    'T': 12,   # tera
    'P': 15,   # peta
    'E': 18,   # exa
    'Z': 21,   # zetta
    'Y': 24,   # yotta
}

# Conversion constants
PA_TO_MPA = 1e-6
M2_TO_CM2 = 1e4
UM2_TO_MM2 = 1e-6
S_TO_MS = 1e3
HZ_TO_KHZ = 1e-3
HZ_TO_MHZ = 1e-6
MIN_TO_S = 60.

###################################### PHYSICAL CONSTANTS ######################################

# Extract from IT'IS database of tissue properties
RHO_WATER = 994.04  # density of water (kg/m3)
RHO_BRAIN = 1046.0  # density of brain tissue (kg/m3)
C_WATER = 1482.3  # speed of sound in water (m/s)
C_BRAIN = 1546.3  # speed of sound in brain tissue (m/s)
ALPHA0_BRAIN = 6.8032  # Acoustic attenuation constant of brain tissue at 1 MHz (Np/m) 
ALPHA0_WATER = 0.025328436  # Acoustic attenuation constant of water at 1 MHz (Np/m)
B_BRAIN = 1.3  # Exponent of the frequency dependency of the attenuation constant of brain tissue (-)   
B_WATER = 2.0  # Exponent of the frequency dependency of the attenuation constant of water. IT'IS database value of 1 is erroneous, taking this one from the literature. (-)
CS_BRAIN = 3630.  # specific heat capacity per unit mass of brain tissue (J/kg/°C)
CS_WATER = 4178.  # specific heat capacity per unit mass of water (J/kg/°C)


###################################### DATA ACQUISITION ######################################

DEFAULT_ANALYSIS = 'main'
DEFAULT_LINE = 'line3'
DEFAULT_LAYER = 'layer2-3'
BERGAMO_SR = 30.00  # data sampling rate on Bergamo resonant scanning system (Hz)
BERGAMO_RESAMPLED_SR = 5.0  # data sampling rate on Bergamo system after resampling (Hz)
BRUKER_SR = 3.56    # data sampling rate on Bruker galvo scanning system (Hz)
BRUKER_SR_2026 = 3.58  # data sampling rate on Bruker galvo scanning system (Hz) for data acquired in 2026 (slightly different from previous years)
FUNC_CHANNEL = 1  # index of functional channel in multi-channel Bergamo recordings
REF_NFRAMES = 1600  # reference number of frames in any given experimental run (used to check integrity of input stacks)
NFRAMES_PER_TRIAL = 100  # default number of frames per trial
DC_REF = 50.  # reference duty cycle value (in %) used to perform pressure amplitude sweeps
P_REF = .8  # reference pressure amplitude (in MPa) used to perform DC sweeps
PRF_REF = 100.  # reference pulse repetition frequency (in Hz) used in pressure and DC sweeps
OFFSET_DIRECTIONS = ('backward', 'left', 'right') # Potential lateral offset directions
MAX_LASER_POWER_REL_DEV = .15  # maximum allowed relative deviation from reference value for laser power (larger than other values because it typically warms up during experiment)
MAX_DAQ_REL_DEV = .01  # maximum allowed relative deviation from reference value for acquisition settings

####################################### INTRA-FRAME & AO EFFECT ANALYSIS ######################################
MIN_NSAMPLES_PER_AO_PULSE = 8  # minimum numer of samples per stimulation pulse
DEFAULT_STIM_TRIG_DELAY = 9e-3  # Default stimulus trigger delay in seconds (inferred from data)
BRUKER26_STIM_TRIG_DELAY = 0.  # stimulus trigger delay for 2026 aqcuisitions (in seconds)
DATASET_STIM_TRIG_DELAY = {  # Dataset-specific variations in stimulus trigger delay (inferred from data) 
    '20191112_mouse12_region1': 0.,   # main line3 
    '20191112_mouse12_region2_layer5': 0.,  # main line3
    '20190516_mouse8_region2': 18e-3,   # main sst
}
def get_stim_trig_delay(mouseline, dataset_ID):
    if mouseline == 'theo_line3':
        return BRUKER26_STIM_TRIG_DELAY
    return DATASET_STIM_TRIG_DELAY.get(dataset_ID, DEFAULT_STIM_TRIG_DELAY)

MAX_TEMPLATE_MATCHING_SHIFT = 5e-3  # Maximum signal shift allowed during template matching (in s) 

####################################### PRE-PROCESSING ######################################

FOLDER_EXCLUDE_PATTERNS = ['MIP', 'References', 'incomplete', 'duplicated', 'excluded']  # folders exclusion patterns for raw TIF data

IREF_FRAMES_BERGAMO = slice(-200, None)  # index range of reference frames for detrending on corrupted Bergamo acquisitions 
NEXPS_DECAY_DETREND = 2  # number of exponentials for initial decay detrending on corrupted Bergamo acquisitions
NSAMPLES_DECAY_DETREND = 200  # number of samples for initial decay detrending on corrupted Bergamo acquisitions
DECAY_FIT_MAX_REL_RMSE = 1.2 # max relative RMSE allowed during stack decay detrending process
QREF_BASELINE = 'q0.1'  # reference quantile code for traces baseline extraction

# Substitution maps
STIMSUB = ('stim-1', 'stim', 'trial')  # stimulus frames, every trial
FIRST_SUB = (1, 0, None)  # first run frame
SUBMAP_DICT = {  # line-specific substitution maps
    'cre': [STIMSUB],
    'default': [FIRST_SUB, STIMSUB],
}
def get_submap(line):
    ''' Get line-specific substitution map '''
    if isinstance(line, str) and line.startswith('cre'):
        return SUBMAP_DICT['cre']
    else:
        return SUBMAP_DICT['default']

# Global stack correction methods
GLOBAL_CORRECTION = {
    'line3': None,
    'sst': None,
    'pv': 'linreg_robust',
    'sarah_line3': None,
    'theo_line3': None,
    'cre_sst': None, #'linreg_robust', 'linreg_nointercept_refch2'
    'cre_ndnf': None,
    'cre_vip': None,
    'cre_all': None,
}
KALMAN_GAIN = 0.5  # gain of Kalman filter (0-1)

################################## FUNCTIONAL SEGMENTATION ##################################

REWRITTEN_S2P_KEYS = {  # suite2p options keys that are rewritten upon suite2p processing
    'fast_disk',
    'save_path0',
    'save_folder',
    'bidi_corrected',
    # 'block_size'
}  
GCAMP_DECAY_TAU = {  # GCaMP sensors exponential decay time constants (s)
    '6s': 1.25,  # GCaMP6s
    '7f': 0.7,  # GCaMP7f
}

def get_gcamp_key(line):
    ''' Get GCaMP key for a given line '''
    if isinstance(line, str) and line.startswith('cre'):
        return '7f'
    else:
        return '6s'


###################################### SIGNAL CONDITIONING ######################################

NPIX_RATIO_THR = None  # threshold (# pixels ROI) / (# pixels soma) ratio (cells above that ratio get discarded) 

# scaling coefficient for neuropil subtraction:
# - large values (around 1) tend to produce smoother dF/F0 traces with less amplitude,
# - small values (around 0) tend to produce higher amplitude dF/F0 traces with more fluctuations
# - default is 0.7 (from literature)
# - From Diego: for PV 0.5 works better, for SST 0.6. But lately it seems that is ok with 0.7 for all regardless of the line
NEUROPIL_SCALING_COEFF = 0.7

# Baseline computation
BASELINE_QUANTILE = None  #.08  # quantile used for the computation of the fluorescence baseline (if None, and adaptive quantile is used)
BASELINE_WQUANTILE = 30.  # quantile filter window size (s) to compute fluorescence baseline
BASELINE_WSMOOTHING = None  # gaussian filter window size (s) to smooth out fluorescence baseline

###################################### STATISTICS ######################################

# Trials discarding
ITRIALS_DISCARD = [0]  # indexes of trials to be automatically discarded for each ROI & run

# Activity events detection & quantification
MIN_EVENTS_DISTANCE = 2.  # minimum temporal interval between activity peaks (s)
EVENTS_BIN_INTERVAL = 1.4  # binning interval for events density quantification (s)

# Artifacts
VDISP_PEAK_THR = 20.  # threshold peak displacement velocity (um/s). Trials with peak velocities higher than this value get discarded 
VDISP_AVG_THR = 5.  # threshold average displacement velocity (um/s). Trials with average velocities higher than this value get discarded 
PCT_PREACTIVE_THR = 50.  # threshold percentage of pre-active cells for each trial. Trials with higher percentages get discarded  
NSTD_DEV_THR = 5  # number of standard deviations from timeseries distribution median outside which a trial is considered an outlier 
MIN_VALID_TRIALS = 5  # minimum of avaliable valid trials to average from for the ROI-condition to be valid 
ZTHR_REJECTION = 3000.  # threshold absolute z-score for signal rejection
PTHR_REJECTION = 0.01  # significance threshold probability for signal rejection

# Trial aggregation
TRIAL_AGGFUNC = np.median   # trial aggregation function

# Stimulation onset time (line specific)
STIM_ONSET_DICT = {
    'cre': 5.0,  # s
    'default': 2.81,  # s
}

def get_stim_onset_time(line):
    ''' Get stimulation onset time for a given line '''
    if isinstance(line, str) and line.startswith('cre'):
        return STIM_ONSET_DICT['cre']
    else:
        return STIM_ONSET_DICT['default']


# Analysis windows
TPRE = 1.4  # default size of the pre-stimulus window (s)
TPOST = 2.8  # default size of the post-stimulus window (s)

# Response classification
YKEY_CLASSIFICATION = Label.ZSCORE  # Reference variable for response classification
PTHR_DETECTION = 0.05  # significance threshold probability for activity detection in fluorescence signals
DIRECTIONAL_DETECTION = True  # whether to look for directional (i.e. positive only) effect for response detection

# Responder type classification
ISPTA_THR = 2.0  # ISPTA lower bound restricting the conditions on which to compute fraction of response occurence (W/cm2)
PROP_CONDS_THR = 0.50  # minimum proportion of conditions with given response type for a cell to be classified as that same respone type
OFFSET_MIN_PROP_POS = 0.33  # minimum proportion of positive responses in "best" condition to include datasets in offset analysis 

# Baseline fluorescence
MAX_F0_REL_DEV = .5  # max relative deviation of baseline fluorescence from its mean allowed during experiment

###################################### DOSE ANALYSIS ######################################

# Equivalent exponent n of the normalized dose (P / Pref)^n * DC for each candidate metric
DOSE_EXPONENTS = {
    Label.PSPTA: 1.,    # P * DC
    Label.PSPTRMS: 2.,  # P * sqrt(DC) = (P^2 * DC)^1/2
    Label.ISPTA: 2.,    # P^2 * DC
    Label.ISPTRMS: 4.,  # P^2 * sqrt(DC) = (P^4 * DC)^1/2
}

# Default candidate metrics, predictor kinds and alignment error definitions
DOSE_METRICS = (Label.PSPTA, Label.ISPTA, Label.ISPTRMS)
DOSE_PREDICTORS = ('fit', 'hill_decay', 'pchip', 'linear')
DOSE_NONPARAM_PREDICTORS = ('pchip', 'linear')
DOSE_ERRORS = ('sem', 'sem_noshared', 'rmse_rel')
DOSE_NGRID = np.round(np.arange(.5, 6.01, .1), 2)
DOSE_BIAS_SUBSETS = ('supra', 'noshared')
DOSE_BIAS_PMIN = .4  # minimal pressure of P sweep points in supra-threshold bias subset (MPa)

# Joint dose model fits
DOSE_JOINT_MODEL = 'hill_decay'  # fit function of joint dose model
DOSE_JOINT_N_BOUNDS = (.25, 8.)  # bounds on equivalent exponent n when fitted
DOSE_JOINT_N0S = (1., 2., 4.)  # initial guesses of n (multi-start)
DOSE_JOINT_K_QUANTILES = (.25, .5, .75)  # dose quantiles used as initial half-activation doses (multi-start)
DOSE_SEM_FLOOR_REL = .1  # SEM floor, as fraction of median SEM (avoids exploding weights)

# Resampling and confidence intervals
DOSE_NBOOT = 1000  # default number of bootstrap draws
DOSE_CI = .95  # confidence level of bootstrap percentile intervals

# Matched-dose (matched I_SPTA) analysis
MATCHED_DOSE_COVARIATES = ('runid',)  # default mixed model covariates (run ID = position in experiment)

###################################### PARSING ######################################

class Pattern:
    INT = '\d+'
    FLOAT = '[+-]?\d*[.]?\d+'
    LINE = '([A-z][A-z0-9_]*)'
    DATE = '(\d{4})(0[1-9]|1[0-2])(0[1-9]|[12][0-9]|3[01])'
    MOUSE = '[a-zA-Z]+[1-9][0-9]*'
    REGION = 'region[1-9][0-9]*[a-zA-Z]?'
    LAYER = 'layer[1-5]-?[1-5]*'
    TRIAL_LENGTH = '([0-9]+)frames'
    FREQ = '([0-9]+[.]?[0-9]*)Hz'
    DUR = '([0-9]+[.]?[0-9]*)ms'
    MPA = '([0-9]+[.]?[0-9]*)MP[Aa]'
    DC = '([0-9]+)DC'
    OPTIONAL_SUFFIX = '_?(.*)'
    RUN = '([0-9]+)'
    NAMED_RUN = 'run([0-9]+)'
    TRIAL = '([0-9]+)'
    CYCLE = 'Cycle([0-9]+)'
    CHANNEL = 'Ch([0-9])'
    FRAME = '([0-9]+)'
    OFFSET = f'({"|".join(OFFSET_DIRECTIONS)})_([0-9]+[.]?[0-9]*)mm'
    QUANTILE = 'q(0.[0-9]*)'


###################################### PLOTTING ######################################

class Palette:
    ''' Color palettes used to visualize various categories & dependencies '''
    
    DEFAULT = 'rocket_r'  # default (continuous)
    TERNARY = {  # response type (categorical)
        -1: 'C1',
        0: 'silver',
        1: 'C2'
    }
    RTYPE = {  # response type (categorical)
        'negative': 'C1',
        'weak': 'silver',
        'positive': 'C2'
    }
    LINE = {  # mouse line (categorical)
        'line3': 'C0',
        'theo_line3': 'C0',
        'sarah_line3': 'b',
        'pv': 'C1',
        'sst': 'r',
        'cre_sst': 'C2',
        'cre_vip': 'C2',
        'cre_ndnf': 'C2',
        'cre_all': 'C2',
    }
    P = 'flare'  # pressure (continuous)
    DC = 'crest'  # duty cycle (continuous)
    OFFSET = sns.cubehelix_palette(  # spatial offset distance (continous)
        start=.5, rot=-.5, reverse=True, as_cmap=True)
    GREEN = sns.dark_palette(  # For green-scale images
        'green', as_cmap=True)
    CH2_ROI = {  # CH2 ROI
        False: 'silver',
        True: 'tab:orange'
    }
    DEAFENING = {  # colors for pre- and post-deafening data
        'pre-deafening': 'C2', 
        'post-deafening': 'C5'
    }

# Sweep markers
sweep_markers = {
    Label.P: 'o',
    Label.DC: '^',
}

###################################### DATASETS ######################################

# Minimum cell density (cells/mm2) per cell line
MIN_CELL_DENSITY = {
    'line3': 1400.,
    'theo_line3': None,
    'sarah_line3': None,
    'sst': None,
    'pv': None,
    'cre_sst': None,
    'cre_vip': None,
    'cre_ndnf': None,
    'cre_all': None,
}


###################################### EXECUTION ######################################

NB_RETRY_ERRMSGS = [  # Notebook execution error messages for which to re-try execution
    'Resource temporarily unavailable',  # caused by concurrent access to TIF I/O manager (e.g. during suite2p processing)
    'Kernel died before replying to kernel_info',  # kernel address already in use (caused by ZMQ manager)
    "Kernel died",  # Caused by OOM error
    "Kernel didn't respond in 60 seconds", # ???
]


########################################## MODEL OPTIMIZATION ######################################

# Default optimization parameters
INVALID_COST = np.inf  # cost value for invalid optimization results
MAX_COST = 1e12  # maximum cost value for optimization results
COST_PLOT_RANGE = (5e-2, 2e0)  # range of cost values for plotting purposes
MIN_ACTIVITY_LEVEL = 1e-1  # minimum activity level considered meaningful (to prevent emergence of "falsly varying" profiles upon normalization) 
DISPARITY_COST_FACTOR = 0.  # cost factor for activity profiles disparity
WDEV_COST_FACTOR = 2.0  # cost factor for connectivity matrix relative deviation from reference
SRELMAX = 5.0  # maximum relative stimulus sensitivity value
WMAX = 20.0  # maximum absolute value of coupling weights
RELWMAX = 0.3  # maximum relative deviation of coupling weights from their reference values  
OPT_METHOD = 'diffev'  # default optimization method
OPT_POPSIZE = 15  # Default multiplier for total population size (only valid for differential evolution)
OPT_MAXITER = 5000  # Default number of iteration for global optimization algorithm
OPT_NRUNS = 5  # default number of optimization runs 
NORM_BEFORE_COMP = True  # whether to normalize activity profiles before optimization
CSV_DELIMITER = ','  # CSV delimiter
OPTHISTORY_KEY = 'opt_history'  # HDF5 key for access to optimization history
OPTRES_KEY = 'opt_res' # HDF5 key for access to optimization result