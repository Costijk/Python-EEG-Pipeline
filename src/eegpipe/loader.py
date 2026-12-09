import mne
from mne.datasets import eegbci

def load_raw(subject: int, run: int) -> mne.io.BaseRaw:

    if subject < 1 or subject > 109:
        raise ValueError("Subject should be a value between 1 and 109")

    if run < 1 or run > 2:
        raise ValueError("Run should be 1 or 2")
        
    paths = eegbci.load_data(subject, [run])
    raw = mne.io.read_raw_edf(paths[0], preload=True)
   
    return raw
