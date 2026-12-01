# Ported from ipal_evaluate v1.3.2 (https://github.com/ipal-ids/ipal_evaluate, commit
# fd247ac, MIT licence: evaluation/LICENSE-ipal_evaluate), evaluate/settings.py. Changes:
# the ipal-tune settings are dropped and the version names this port.
"""Settings of the evaluation: the metric parameters are those of ipal-evaluate."""
import logging
from typing import IO

version = "ipal_evaluate v1.3.2 (fd247ac), ported to ics-anomaly-detection"

# Gzip options
compresslevel = 6  # 0 no compress, 1 large/fast, 9 small/slow

# In and output
input = None
inputfd: IO
output = None
outputfd: IO
attacks = None
timed_dataset = True

# Logging settings
logger = logging.getLogger("evaluation")
log = logging.WARNING
logformat = "%(levelname)s:%(name)s: %(message)s"
logfile = "-"

# FPA grace time
alarm_gracetime = 0

# Metric settings
fscore_betas = [0.1, 0.5, 1, 2, 10]  # calculate the f1-score

# TaPR settings
eTaPR_theta_p = 0.5
eTaPR_theta_r = 0.01
eTaPR_delta = 0.0

# BATADAL settings
batadal_gamma = 0.5

# NAB-score settings.
nab_profile_default = {
    "nab_atp": 1,
    "nab_afp": -0.11,
    "nab_afn": -1,
}
nab_profile_low_fp = {
    "nab_atp": 1,
    "nab_afp": -0.22,
    "nab_afn": -1,
}
nab_profile_low_fn = {
    "nab_atp": 1,
    "nab_afp": -0.11,
    "nab_afn": -2.0,
}

nab_profiles = {
    "default": nab_profile_default,
    "reward_low_fp": nab_profile_low_fp,
    "reward_low_fn": nab_profile_low_fn,
}


def evaluation_settings_to_dict():
    return {
        "version": version,
        # Generic settings
        "compresslevel": compresslevel,
        "input": input,
        "output": output,
        "attacks": attacks,
        "timed_dataset": timed_dataset,
        # Metric-specific settings
        "alarm_gracetime": alarm_gracetime,
        "fscore_beta": fscore_betas,
        "eTaPR_theta_p": eTaPR_theta_p,
        "eTaPR_theta_r": eTaPR_theta_r,
        "eTaPR_delta": eTaPR_delta,
        "batadal_gamma": batadal_gamma,
        "nab_profiles": nab_profiles,
        # Logging settings
        "log": log,
        "logformat": logformat,
        "logfile": logfile,
    }
