-- =====================================================================
-- Runs automatically the FIRST time the warehouse container starts
-- (when its data volume is still empty). Later starts skip it.
-- To run it again: docker compose down, delete the warehouse volume, up.
-- =====================================================================

-- Three layers, matching the project architecture:
CREATE SCHEMA IF NOT EXISTS raw;        -- data exactly as received (never modified)
CREATE SCHEMA IF NOT EXISTS staging;    -- cleaned data (output of the Spark transform)
CREATE SCHEMA IF NOT EXISTS analytics;  -- final tables for ML and the dashboard

COMMENT ON SCHEMA raw       IS 'Bronze: raw CSV loaded as-is, all columns as text';
COMMENT ON SCHEMA staging   IS 'Silver: cleaned and typed data (rules R1-R12)';
COMMENT ON SCHEMA analytics IS 'Gold: customer_monthly, customer_profile, predictions, segments';
