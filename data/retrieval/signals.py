import pickle

import torch
import torch.nn.functional as F

from unified_model.config import things
from unified_model.data.signals import read_signal


def neural(mod, subject):
    root = things(mod)
    if mod == "fmri":
        with (root / "Preprocessed" / subject / "test_responses.pkl").open("rb") as f:
            x = torch.as_tensor(pickle.load(f)).float().mean(1)
        assert x.shape[0] == 100
        return F.pad(x[:, :7000], (0, max(0, 7000 - x.shape[1])))
    if mod == "eeg":
        d = read_signal(root / subject / "preprocessed_eeg_test.npy")
        x = torch.from_numpy(d["preprocessed_eeg_data"]).float().mean(1)
        times = d["times"][50:]
    else:
        obj = read_signal(root / subject / "preprocessed_meg_test.pkl")
        raw = torch.from_numpy(obj["meg_data"]).float()
        x = raw.reshape(200, 12, *raw.shape[1:]).mean(1)
        times = obj["times"]
    return x[..., (times >= 0) & (times <= 1)].contiguous()
