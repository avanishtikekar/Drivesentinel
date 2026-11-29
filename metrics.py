import numpy as np
import pandas as pd


def drive_level_metrics(df, alert):
    """Collapse row-level alerts into drive-level outcomes.

    A failed drive (any row with label 1) is caught if it alerted on at least one row
    inside its 30-day pre-failure window. Every other drive is a false alarm if it
    alerted on any row of the period passed in.
    """
    table = pd.DataFrame({
        "drive_id": df["drive_id"].values,
        "label": df["label"].values,
        "alert": np.asarray(alert, dtype=bool),
    })

    positive_rows = table[table["label"] == 1]
    caught_by_drive = positive_rows.groupby("drive_id")["alert"].max()
    failed_drives = len(caught_by_drive)
    caught = int(caught_by_drive.sum())

    good_rows = table[~table["drive_id"].isin(caught_by_drive.index)]
    alerted_by_drive = good_rows.groupby("drive_id")["alert"].max()
    good_drives = len(alerted_by_drive)
    false_alarm_drives = int(alerted_by_drive.sum())

    fdr = caught / failed_drives if failed_drives > 0 else 0.0
    far = false_alarm_drives / good_drives if good_drives > 0 else 0.0
    unnecessary = false_alarm_drives / caught if caught > 0 else float("nan")

    return {
        "failed_drives": failed_drives,
        "caught": caught,
        "fdr": round(fdr, 4),
        "good_drives": good_drives,
        "false_alarm_drives": false_alarm_drives,
        "far": round(far, 4),
        "unnecessary_per_caught": round(unnecessary, 2),
    }
