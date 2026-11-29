import numpy as np

FEATURE_LABELS = {
    "smart_5_raw": "reallocated sectors (SMART 5)",
    "smart_187_raw": "uncorrectable errors (SMART 187)",
    "smart_188_raw": "command timeouts (SMART 188)",
    "smart_192_raw": "power-off retracts (SMART 192)",
    "smart_193_raw": "load cycles (SMART 193)",
    "smart_197_raw": "pending sectors (SMART 197)",
    "smart_198_raw": "offline uncorrectable sectors (SMART 198)",
    "smart_199_raw": "interface CRC errors (SMART 199)",
    "smart_241_raw": "total data written (SMART 241)",
    "smart_242_raw": "total data read (SMART 242)",
}

KNOWN_INDICATORS = ["smart_5", "smart_187", "smart_188", "smart_197", "smart_198"]


def group_of(feature):
    if feature.startswith("smart_"):
        return "smart_" + feature.split("_")[1]
    if feature.startswith("temp"):
        return "temperature"
    return "age"


def attribute_label(group):
    if group == "temperature":
        return "temperature"
    if group == "age":
        return "drive age"
    return FEATURE_LABELS.get(group + "_raw", group)


def describe_feature(feature, value):
    label = attribute_label(group_of(feature))

    if np.isnan(value):
        return label + " is missing"
    if feature == "smart_188_raw":
        if value > 0:
            return label + " counter is elevated"
        return label + " counter is zero"
    if feature.endswith("_raw"):
        return f"{label} is {value:,.0f}"
    if feature.endswith("_d7"):
        return f"{label} changed by {value:+,.0f} in 7 days"
    if feature.endswith("_d14"):
        return f"{label} changed by {value:+,.0f} in 14 days"
    if feature.endswith("_d30"):
        return f"{label} changed by {value:+,.0f} in 30 days"
    if feature.endswith("_accel"):
        return f"{label} is speeding up ({value:+,.0f} above its 30-day pace this week)"
    if feature.endswith("_days_since_increase"):
        if value < 0:
            return f"{label} has not increased in the data"
        return f"{label} last increased {value:,.0f} days ago"
    if feature.endswith("_increases14"):
        return f"{label} increased on {value:,.0f} of the last 14 days"
    if feature.endswith("_days_since_first"):
        if value < 0:
            return f"{label} has not been above zero"
        return f"{label} first rose above zero {value:,.0f} days ago"
    if feature == "temp":
        return f"temperature is {value:.0f} C"
    if feature == "temp_mean7":
        return f"average temperature over 7 days is {value:.0f} C"
    if feature == "temp_max30":
        return f"highest temperature in 30 days is {value:.0f} C"
    if feature == "power_on_days":
        return f"drive age is {value:,.0f} days"
    return f"{label} is {value:,.2f}"


def build_causes(contribs, values, features, top_k=3):
    """Plain-English reasons from XGBoost pred_contribs (log-hazard units)."""
    groups = [group_of(f) for f in features]
    names = sorted(set(groups))
    group_index = np.array([names.index(g) for g in groups])

    notes = []
    tops = []
    details = []

    for i in range(len(values)):
        row = contribs[i, :len(features)]
        totals = np.bincount(group_index, weights=row, minlength=len(names))
        order = [g for g in np.argsort(-totals)[:top_k] if totals[g] > 0]

        if len(order) == 0:
            notes.append("No single attribute stands out")
            tops.append("none")
            details.append("")
            continue

        phrases = []
        for g in order:
            members = np.where(group_index == g)[0]
            best = members[np.argmax(row[members])]
            phrases.append(describe_feature(features[best], values[i, best]))

        notes.append("; ".join(phrases))
        tops.append(names[order[0]])
        details.append("|".join(f"{names[g]}:{totals[g]:+.2f}" for g in order))

    return notes, tops, details
