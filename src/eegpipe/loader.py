import mne
from mne.datasets import eegbci

def load_raw(subject: int, run: int) -> mne.io.BaseRaw:

    if subject < 1 or subject > 109:
        raise ValueError(f"Subject should be a value between 1 and 109, not {subject}")
    # The mne dataset has 109 subjects

    if run < 1 or run > 2:
        raise ValueError(f"Run should be 1 or 2, not {run}")
    # We are only going to use run 1(eyes open) and 2(eyes closed)
        
    paths = eegbci.load_data(subject, [run])
    # Checking if the subject and run already exists in ~/mne_data, otherwise it will be downloaded from PhysioNet
    raw = mne.io.read_raw_edf(paths[0], preload=True)
    # Transforming the EDF file into raw format
   
    return raw
