import pytest
from src.eegpipe.loader import load_raw

def test_shape():
    raw = load_raw(1, 2)

    assert len(raw.ch_names) == 64
    assert raw.info["sfreq"] == 160.0
    # EEGBCI recordings have 64 channels sampled at 160 Hz

def test_invalid_args():
    with pytest.raises(ValueError):
        load_raw(1, 5)


