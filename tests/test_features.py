import numpy as np
import mne
import pytest

from src.eegpipe.loader import load_raw
from src.eegpipe.features import band_power


def make_sine_raw(freq: float, sfreq: float = 160.0, seconds: int = 30) -> mne.io.BaseRaw:
    # Builds a fake one-channel recording containing a pure sine wave
    t = np.arange(0, seconds, 1 / sfreq)
    signal = np.sin(2 * np.pi * freq * t)
    info = mne.create_info(["Cz"], sfreq, ch_types="eeg")
    return mne.io.RawArray(signal[np.newaxis, :], info)


def test_invalid_band():
    raw = make_sine_raw(10)
    with pytest.raises(ValueError):
        band_power(raw, 12, 8)


def test_sine_10hz_is_alpha():
    raw = make_sine_raw(10)
    assert band_power(raw, 8, 12) > band_power(raw, 13, 30)


def test_returns_float():
    raw = load_raw(1, 2)
    assert isinstance(band_power(raw, 8, 12), float)


def test_alpha_higher_with_eyes_closed():
    # Alpha should rise with eyes closed, but not for every subject, so we ask for 4 out of 5
    wins = 0
    for subject in range(1, 6):
        open_ = band_power(load_raw(subject, 1), 8, 12)
        closed = band_power(load_raw(subject, 2), 8, 12)
        wins += closed > open_
    assert wins >= 4