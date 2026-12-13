import mne

def band_power(raw: mne.io.BaseRaw, fmin: float, fmax: float) -> float:
    # 1. validation: what makes (fmin, fmax) invalid?
    if fmin >= fmax:
        raise ValueError("fmin should be less then fmax")

    # 2. ask MNE for the power spectrum, restricted to the band
    psd = raw.compute_psd(fmin=fmin, fmax=fmax)

    # 3. turn it into a plain array and reduce it to one number
    data = psd.get_data()
    print(psd.freqs)
    return float(data.mean())