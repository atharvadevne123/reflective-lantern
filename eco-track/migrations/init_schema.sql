-- Eco-Track initial schema migration
-- Run once against PostgreSQL to initialise tables.
-- For SQLite (dev), SQLAlchemy creates these automatically on startup.

CREATE TABLE IF NOT EXISTS activity_records (
    id               SERIAL PRIMARY KEY,
    user_id          VARCHAR(64) NOT NULL,
    activity_type    VARCHAR(32) NOT NULL DEFAULT 'weekly',
    transport_km     DOUBLE PRECISION DEFAULT 0.0,
    flight_hours     DOUBLE PRECISION DEFAULT 0.0,
    electricity_kwh  DOUBLE PRECISION DEFAULT 0.0,
    natural_gas_m3   DOUBLE PRECISION DEFAULT 0.0,
    meat_meals_per_week     DOUBLE PRECISION DEFAULT 0.0,
    dairy_servings_per_day  DOUBLE PRECISION DEFAULT 0.0,
    recycling_rate   DOUBLE PRECISION DEFAULT 0.0,
    predicted_co2_kg DOUBLE PRECISION,
    sustainability_score DOUBLE PRECISION,
    created_at       TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    model_version    VARCHAR(16) DEFAULT '1.0.0'
);

CREATE INDEX IF NOT EXISTS idx_activity_records_user_id ON activity_records(user_id);
CREATE INDEX IF NOT EXISTS idx_activity_records_created_at ON activity_records(created_at);

CREATE TABLE IF NOT EXISTS prediction_logs (
    id                   SERIAL PRIMARY KEY,
    user_id              VARCHAR(64),
    input_hash           VARCHAR(64),
    predicted_co2_kg     DOUBLE PRECISION,
    sustainability_score DOUBLE PRECISION,
    model_version        VARCHAR(16),
    latency_ms           DOUBLE PRECISION,
    created_at           TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    extra                TEXT DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_prediction_logs_user_id ON prediction_logs(user_id);
CREATE INDEX IF NOT EXISTS idx_prediction_logs_created_at ON prediction_logs(created_at);

CREATE TABLE IF NOT EXISTS drift_reports (
    id             SERIAL PRIMARY KEY,
    feature_name   VARCHAR(64),
    ks_statistic   DOUBLE PRECISION,
    p_value        DOUBLE PRECISION,
    drift_detected INTEGER DEFAULT 0,
    sample_size    INTEGER,
    created_at     TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_drift_reports_created_at ON drift_reports(created_at);
