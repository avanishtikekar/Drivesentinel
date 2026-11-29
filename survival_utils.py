import numpy as np
import pandas as pd

MAX_DAYS = 180


def make_survival_labels(df, cutoff):
    """Time to failure (or censoring) and event flag for each snapshot row."""
    cutoff = pd.Timestamp(cutoff)
    stop = df["last_seen"].clip(upper=cutoff)
    event = ((df["failed"] == 1) & (df["last_seen"] <= cutoff)).to_numpy(dtype=int)
    time = ((stop - df["date"]).dt.days + 1).to_numpy(dtype=float)
    return time, event


def truncate(time, event, max_days=MAX_DAYS):
    event = ((event == 1) & (time <= max_days)).astype(int)
    time = np.minimum(time, max_days)
    return time, event


def breslow_baseline(time, event, log_risk, max_days=MAX_DAYS):
    """Breslow estimate of the cumulative baseline hazard. baseline[d - 1] is day d."""
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=int)
    risk = np.exp(np.asarray(log_risk, dtype=float))

    size = max_days + 2
    t_int = np.minimum(time.astype(int), size - 1)

    event_count = np.bincount(t_int[event == 1], minlength=size)
    risk_sum = np.bincount(t_int, weights=risk, minlength=size)
    at_risk = np.cumsum(risk_sum[::-1])[::-1]

    hazard = np.zeros(size)
    ok = at_risk > 0
    hazard[ok] = event_count[ok] / at_risk[ok]
    cumulative = np.cumsum(hazard)
    return cumulative[1:max_days + 1]


def failure_probability(log_risk, baseline, horizons):
    """Probability of failing within each horizon (days), one column per horizon."""
    risk = np.exp(np.asarray(log_risk, dtype=float))
    cumulative = np.array([baseline[h - 1] for h in horizons])
    return 1 - np.exp(-np.outer(risk, cumulative))


def concordance_index(time, event, risk):
    """Harrell's c-index. Tied risk scores count as 0.5."""
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=int)
    risk = np.asarray(risk, dtype=float)

    concordant = 0.0
    comparable = 0

    for i in np.where(event == 1)[0]:
        later = time > time[i]
        count = int(later.sum())
        if count == 0:
            continue
        comparable += count
        concordant += float((risk[i] > risk[later]).sum())
        concordant += 0.5 * float((risk[i] == risk[later]).sum())

    if comparable == 0:
        return float("nan")
    return concordant / comparable
