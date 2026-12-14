import mne
from mne.datasets import eegbci

def load_raw(subject: int, run: int) -> mne.io.BaseRaw:

    if subject < 1 or subject > 109:
        raise ValueError(f"Subject must be between 1 and 109; got {subject}")
    # The MNE dataset has 109 subjects.

    if run < 1 or run > 2:
        raise ValueError(f"Run must be 1 or 2; got {run}")
    # Only runs 1 (eyes open) and 2 (eyes closed) are used.
        
    paths = eegbci.load_data(subject, [run])
    # Load the data from ~/mne_data, downloading it from PhysioNet if needed.
    raw = mne.io.read_raw_edf(paths[0], preload=True)
    # Read the EDF file into an MNE Raw object.
   
    return raw
