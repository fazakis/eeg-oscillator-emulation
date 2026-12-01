import numpy as np
from scipy import signal

RATE = 120

def preprocess(eeg, rate=500):
    """The benchmark applies zero-phase bandpass before polyphase resampling."""
    from math import gcd
    sos = signal.butter(5, [6, 14], btype='bandpass', fs=rate, output='sos')
    filtered = np.asarray([signal.sosfiltfilt(sos, row) for row in eeg], dtype='f4')
    common = gcd(rate, RATE)
    return signal.resample_poly(filtered, RATE//common, rate//common, axis=-1)

def features(x):
    """One channel; causal spectral and waveform descriptors at every sample."""
    x = np.asarray(x, dtype='d')
    lag = np.r_[0., x[:-1]]
    values = [np.hypot(x, lag), abs(x), abs(lag), abs(x - lag)]
    # Causal RMS, normalized lag-one autocorrelation and the corresponding
    # narrowband frequency estimate. All filters start at zero for each channel.
    for seconds in (.125, .5, 2., 8.):
        a = np.exp(-1/(seconds*RATE))
        def smooth(v):
            return signal.lfilter([1-a], [1,-a], v)
        power = smooth((x*x+lag*lag)/2)
        cosine = np.clip(smooth(x*lag)/(power+1e-10), -1, 1)
        values.extend([np.sqrt(power), np.arccos(cosine)*RATE/(2*np.pi)])
    for lo,hi in [(5,8),(8,10),(10,12),(12,15)]:
        band = signal.sosfilt(signal.butter(2,[lo,hi],fs=RATE,btype='bandpass',output='sos'), x)
        a = np.exp(-1/RATE)
        values.append(np.sqrt(signal.lfilter([1-a],[1,-a],band*band)))
    return np.column_stack(values).astype('f4')
