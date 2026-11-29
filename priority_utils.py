import numpy as np

FAILURE_COST = 10.0
REPLACEMENT_COST = 1.0
MONITOR_FACTOR = 0.5
ACTION_PRIORITIES = ("PULL_NOW", "SCHEDULE")
PRIORITY_ORDER = {"PULL_NOW": 0, "SCHEDULE": 1, "MONITOR": 2, "NONE": 3}


def assign_priority(p7, p30, p90, failure_cost=FAILURE_COST, replacement_cost=REPLACEMENT_COST):
    """Replace when the expected cost of failure exceeds the cost of replacement.

    break-even probability = replacement_cost / failure_cost (0.10 with the defaults).
    """
    p7 = np.asarray(p7, dtype=float)
    p30 = np.asarray(p30, dtype=float)
    p90 = np.asarray(p90, dtype=float)

    ratio = replacement_cost / failure_cost
    priority = np.full(len(p7), "NONE", dtype=object)
    priority[p90 >= ratio * MONITOR_FACTOR] = "MONITOR"
    priority[p30 >= ratio] = "SCHEDULE"
    priority[p7 >= ratio] = "PULL_NOW"
    return priority
