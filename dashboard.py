import pandas as pd
import streamlit as st
from sqlalchemy import create_engine, text, bindparam
from config import DB_URL, BASE_DIR

st.set_page_config(page_title="DriveSentinel", layout="wide")
engine = create_engine(DB_URL)
results_dir = BASE_DIR / "results"

LEVELS = ["PULL_NOW", "SCHEDULE", "MONITOR", "NONE"]


@st.cache_data(ttl=60)
def run_query(sql, params=None, expanding=None):
    statement = text(sql)
    if expanding:
        statement = statement.bindparams(bindparam(expanding, expanding=True))
    return pd.read_sql(statement, engine, params=params or {})


def show(df):
    try:
        st.dataframe(df, width="stretch")
    except TypeError:
        st.dataframe(df, use_container_width=True)


def show_result_file(title, filename, note=None):
    path = results_dir / filename
    if path.exists():
        st.subheader(title)
        if note:
            st.caption(note)
        frame = pd.read_csv(path)
        show(frame)
        return frame
    return None


st.title("DriveSentinel")
st.caption("Advisory drive replacement queue. Replacement authority stays with the operator.")

page = st.sidebar.radio("Page", ["Replacement queue", "Drive detail", "Review", "Results"])

if page == "Replacement queue":
    dates = run_query("SELECT DISTINCT date FROM assessment ORDER BY date DESC")["date"].tolist()
    if len(dates) == 0:
        st.warning("No assessments found. Run replay.py first.")
        st.stop()

    day = st.selectbox("Date", dates)
    levels = st.multiselect("Priority", LEVELS, default=["PULL_NOW", "SCHEDULE"])

    if len(levels) == 0:
        st.info("Pick at least one priority level.")
        st.stop()

    queue = run_query(
        "SELECT serial_number, priority, p_fail_7, p_fail_30, p_fail_90, "
        "anomaly_score, top_cause, review_status, model_version "
        "FROM assessment WHERE date = :day AND priority IN :levels "
        "ORDER BY FIELD(priority, 'PULL_NOW', 'SCHEDULE', 'MONITOR', 'NONE'), p_fail_30 DESC LIMIT 300",
        {"day": str(day), "levels": levels},
        expanding="levels",
    )

    counts = run_query(
        "SELECT priority, COUNT(*) AS drives FROM assessment WHERE date = :day GROUP BY priority",
        {"day": str(day)},
    )
    columns = st.columns(4)
    for i, level in enumerate(LEVELS):
        value = counts[counts["priority"] == level]["drives"]
        columns[i].metric(level, int(value.iloc[0]) if len(value) > 0 else 0)

    show(queue)
    st.caption("NONE rows appear only for drives with a failure probability of at least 2 percent.")

elif page == "Drive detail":
    serial_list = run_query("SELECT DISTINCT serial_number FROM assessment ORDER BY serial_number")["serial_number"].tolist()
    if len(serial_list) == 0:
        st.warning("No assessments found. Run replay.py first.")
        st.stop()

    serial = st.selectbox("Drive serial number", serial_list)
    history = run_query(
        "SELECT date, p_fail_7, p_fail_30, p_fail_90, anomaly_score, priority, top_cause "
        "FROM assessment WHERE serial_number = :s ORDER BY date",
        {"s": serial},
    )

    st.subheader("Failure probability over time")
    st.line_chart(history.set_index("date")[["p_fail_7", "p_fail_30", "p_fail_90"]])

    latest = history.iloc[-1]
    st.write("Latest stored day:", str(latest["date"]))
    st.write("Priority:", latest["priority"])
    st.write("Main reasons:", latest["top_cause"] if latest["top_cause"] else "none recorded")

    alerts = run_query(
        "SELECT alert_date, priority, review_status, resolved_date, human_status, model_version "
        "FROM review_queue WHERE serial_number = :s",
        {"s": serial},
    )
    st.subheader("Review queue entries")
    show(alerts)

    st.subheader("History")
    show(history)

elif page == "Review":
    status = st.selectbox("Outcome status", ["all", "pending", "confirmed", "false_alarm"])
    where = "" if status == "all" else "WHERE review_status = :status "
    params = {} if status == "all" else {"status": status}
    alerts = run_query(
        "SELECT alert_id, serial_number, alert_date, priority, p_fail_30, top_cause, review_status, "
        "resolved_date, human_status FROM review_queue " + where + "ORDER BY alert_date DESC LIMIT 300",
        params,
    )
    show(alerts)
    st.caption("review_status comes from what really happened. human_status is an optional reviewer opinion.")

    st.subheader("Record a reviewer opinion")
    alert_id = st.number_input("Alert id", min_value=1, step=1)
    opinion = st.radio("Reviewer opinion", ["confirmed", "false_alarm"], horizontal=True)
    if st.button("Save opinion"):
        with engine.begin() as conn:
            conn.execute(
                text("UPDATE review_queue SET human_status = :o WHERE alert_id = :i"),
                {"o": opinion, "i": int(alert_id)},
            )
        st.cache_data.clear()
        st.success("Saved. Reload the table to see it.")

    agreement = run_query(
        "SELECT review_status, human_status, COUNT(*) AS alerts FROM review_queue "
        "WHERE human_status IS NOT NULL GROUP BY review_status, human_status"
    )
    if len(agreement) > 0:
        st.subheader("Reviewer opinion against real outcome")
        show(agreement)

else:
    comparison = show_result_file(
        "Replay: survival model against fixed rules",
        "replay_comparison.csv",
        "Cost = replacements x 1 + missed failures x 10. Lowest cost first. "
        "A drive is replaced on its first alert.",
    )
    if comparison is not None and len(comparison) > 0:
        st.bar_chart(comparison.set_index("policy")[["total_cost"]])

    show_result_file("Survival c-index (model vs fixed rule)", "survival_cindex.csv",
                     "Test landmarks overlap heavily, so they are not independent tests.")
    show_result_file("Survival calibration (30-day probability)", "survival_calibration.csv")
    show_result_file("Detector (honest, thresholds set on validation)", "detector_honest.csv")
    show_result_file("Detector vs fixed rules (best on test)", "detector_comparison.csv")
    show_result_file("Fixed rules baseline", "baseline_threshold_results.csv")
