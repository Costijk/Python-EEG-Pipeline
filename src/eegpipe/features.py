import mne

def band_power(raw: mne.io.BaseRaw, fmin: float, fmax: float) -> float:

    if fmin >= fmax:
        raise ValueError(f"fmin must be less than fmax; got fmin={fmin} and fmax={fmax}")
    # A band where the lower limit is not below the upper one makes no sense (e.g. 12 to 8 Hz)

    psd = raw.compute_psd(fmin=fmin, fmax=fmax)
    # Power spectrum computed only inside the band we want, in V^2/Hz
    

    data = psd.get_data()
    # Array with shape (channels, frequencies), so one spectrum for each electrode

    return float(data.mean())
    # Averaging across all channels and frequencies gives one value per recording.


BANDS = {"theta": (4, 8), "alpha": (8, 12), "beta": (13, 30)}
# Frequency bands commonly used in EEG analysis, in Hz

def extract_features(raw: mne.io.BaseRaw) -> list[float]:
    listOfFeatures = []

    for band in BANDS.values():
        fmin = band[0]
        fmax = band[1]
        listOfFeatures.append(band_power(raw,fmin,fmax))
        # One band power value is collected for each frequency band

    total = sum(listOfFeatures)
    # Sum all band powers so they can be expressed as relative proportions

    for i in range(len(listOfFeatures)):
        listOfFeatures[i] /= total
    # Normalize each band power relative to the total band power

    return listOfFeatures

