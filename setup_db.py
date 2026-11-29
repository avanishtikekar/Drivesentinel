from sqlalchemy import create_engine, text
from config import SERVER_URL, DB_URL, DB_NAME

server_engine = create_engine(SERVER_URL)
with server_engine.begin() as conn:
    conn.execute(text(f"CREATE DATABASE IF NOT EXISTS {DB_NAME}"))

engine = create_engine(DB_URL)

drive_day_sql = """
CREATE TABLE IF NOT EXISTS drive_day (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    date DATE NOT NULL,
    serial_number VARCHAR(64) NOT NULL,
    model VARCHAR(64) NOT NULL,
    failure TINYINT NOT NULL,
    smart_5_raw BIGINT,
    smart_9_raw BIGINT,
    smart_187_raw BIGINT,
    smart_188_raw BIGINT,
    smart_190_raw BIGINT,
    smart_192_raw BIGINT,
    smart_193_raw BIGINT,
    smart_194_raw BIGINT,
    smart_197_raw BIGINT,
    smart_198_raw BIGINT,
    smart_199_raw BIGINT,
    smart_241_raw BIGINT,
    smart_242_raw BIGINT,
    UNIQUE KEY uq_drive_day (model, serial_number, date),
    KEY idx_date (date)
)
"""

drive_summary_sql = """
CREATE TABLE IF NOT EXISTS drive_summary (
    model VARCHAR(64) NOT NULL,
    serial_number VARCHAR(64) NOT NULL,
    first_seen DATE NOT NULL,
    last_seen DATE NOT NULL,
    days_observed INT NOT NULL,
    failed TINYINT NOT NULL,
    censored TINYINT NOT NULL,
    PRIMARY KEY (model, serial_number)
)
"""

assessment_sql = """
CREATE TABLE IF NOT EXISTS assessment (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    serial_number VARCHAR(64) NOT NULL,
    model VARCHAR(64) NOT NULL,
    date DATE NOT NULL,
    anomaly_score DOUBLE,
    p_fail_7 DOUBLE,
    p_fail_30 DOUBLE,
    p_fail_90 DOUBLE,
    top_attribute VARCHAR(64),
    top_cause TEXT,
    cause_detail TEXT,
    priority VARCHAR(16) NOT NULL,
    review_status VARCHAR(16),
    model_version VARCHAR(32),
    KEY idx_assessment_date (date),
    KEY idx_assessment_serial (serial_number)
)
"""

review_queue_sql = """
CREATE TABLE IF NOT EXISTS review_queue (
    alert_id BIGINT AUTO_INCREMENT PRIMARY KEY,
    serial_number VARCHAR(64) NOT NULL,
    model VARCHAR(64) NOT NULL,
    alert_date DATE NOT NULL,
    priority VARCHAR(16) NOT NULL,
    p_fail_30 DOUBLE,
    top_attribute VARCHAR(64),
    top_cause TEXT,
    review_status VARCHAR(16),
    resolved_date DATE NULL,
    human_status VARCHAR(16) NULL,
    model_version VARCHAR(32),
    KEY idx_queue_serial (serial_number),
    KEY idx_queue_date (alert_date)
)
"""

with engine.begin() as conn:
    for sql in [drive_day_sql, drive_summary_sql, assessment_sql, review_queue_sql]:
        conn.execute(text(sql))

with engine.connect() as conn:
    tables = conn.execute(text("SHOW TABLES")).fetchall()

print("Database ready:", DB_NAME)
print("Tables:", [row[0] for row in tables])
