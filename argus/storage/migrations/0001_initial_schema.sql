-- ARGUS TimescaleDB schema.
--
-- Design decision: the hypertable time column is BIGINT holding the raw ITCH
-- timestamp (nanoseconds since midnight) rather than TIMESTAMPTZ. ITCH carries
-- only an intraday nanosecond offset with no calendar date, so an integer-time
-- hypertable is both faithful to the source and avoids fabricating a trading
-- date. chunk_time_interval is expressed in nanoseconds accordingly.

CREATE EXTENSION IF NOT EXISTS timescaledb;

-- Raw normalised message log — enables reproducible replay from the database.
CREATE TABLE IF NOT EXISTS lobster_messages (
    time       BIGINT   NOT NULL,      -- nanoseconds since midnight
    symbol     TEXT     NOT NULL,
    msg_type   SMALLINT NOT NULL,      -- 1=new 2=partial-cancel 3=full-cancel 4=execute
    order_id   BIGINT   NOT NULL,
    size       INTEGER  NOT NULL,
    price      INTEGER  NOT NULL,      -- integer price, divide by 10000 for dollars
    direction  SMALLINT NOT NULL       -- 1=bid, -1=ask
);
SELECT create_hypertable('lobster_messages', 'time',
    chunk_time_interval => 3600000000000, if_not_exists => TRUE);  -- 1 hour in ns
CREATE INDEX IF NOT EXISTS ix_msg_symbol_time ON lobster_messages (symbol, time DESC);
CREATE INDEX IF NOT EXISTS ix_msg_order ON lobster_messages (order_id)
    WHERE msg_type IN (2, 3, 4);

-- Per-event feature vectors.
CREATE TABLE IF NOT EXISTS feature_ticks (
    time                  BIGINT NOT NULL,
    symbol                TEXT   NOT NULL,
    msg_type              SMALLINT NOT NULL,
    mid_price             DOUBLE PRECISION NOT NULL,
    micro_price           DOUBLE PRECISION NOT NULL,
    spread_bps            DOUBLE PRECISION NOT NULL,
    ofi_5                 DOUBLE PRECISION NOT NULL,
    ofi_10                DOUBLE PRECISION NOT NULL,
    ofi_20                DOUBLE PRECISION NOT NULL,
    ofi_new               DOUBLE PRECISION NOT NULL,
    ofi_cancel            DOUBLE PRECISION NOT NULL,
    ofi_exec              DOUBLE PRECISION NOT NULL,
    queue_imb_1           DOUBLE PRECISION NOT NULL,
    queue_imb_5           DOUBLE PRECISION NOT NULL,
    queue_imb_10          DOUBLE PRECISION NOT NULL,
    vol_imb_5             DOUBLE PRECISION NOT NULL,
    vol_imb_10            DOUBLE PRECISION NOT NULL,
    realized_vol_94       DOUBLE PRECISION NOT NULL,
    realized_vol_97       DOUBLE PRECISION NOT NULL,
    realized_vol_99       DOUBLE PRECISION NOT NULL,
    hawkes_intensity      DOUBLE PRECISION NOT NULL,
    hawkes_intensity_new  DOUBLE PRECISION NOT NULL,
    hawkes_intensity_cancel DOUBLE PRECISION NOT NULL,
    vwap_1s               DOUBLE PRECISION NOT NULL,
    vwap_10s              DOUBLE PRECISION NOT NULL,
    vwap_60s              DOUBLE PRECISION NOT NULL,
    pred_up               DOUBLE PRECISION NOT NULL DEFAULT 0,
    pred_flat             DOUBLE PRECISION NOT NULL DEFAULT 0,
    pred_down             DOUBLE PRECISION NOT NULL DEFAULT 0
);
SELECT create_hypertable('feature_ticks', 'time',
    chunk_time_interval => 3600000000000, if_not_exists => TRUE);
CREATE INDEX IF NOT EXISTS ix_feat_symbol_time ON feature_ticks (symbol, time DESC);

-- Top-20 book snapshots stored as parallel arrays.
CREATE TABLE IF NOT EXISTS lob_snapshots (
    time       BIGINT NOT NULL,
    symbol     TEXT   NOT NULL,
    bid_prices DOUBLE PRECISION[] NOT NULL,
    bid_sizes  DOUBLE PRECISION[] NOT NULL,
    ask_prices DOUBLE PRECISION[] NOT NULL,
    ask_sizes  DOUBLE PRECISION[] NOT NULL
);
SELECT create_hypertable('lob_snapshots', 'time',
    chunk_time_interval => 3600000000000, if_not_exists => TRUE);
CREATE INDEX IF NOT EXISTS ix_snap_symbol_time ON lob_snapshots (symbol, time DESC);

-- Model predictions.
CREATE TABLE IF NOT EXISTS predictions (
    time          BIGINT NOT NULL,
    symbol        TEXT   NOT NULL,
    pred_up       DOUBLE PRECISION NOT NULL,
    pred_flat     DOUBLE PRECISION NOT NULL,
    pred_down     DOUBLE PRECISION NOT NULL,
    model_version TEXT   NOT NULL
);
SELECT create_hypertable('predictions', 'time',
    chunk_time_interval => 3600000000000, if_not_exists => TRUE);
CREATE INDEX IF NOT EXISTS ix_pred_symbol_time ON predictions (symbol, time DESC);
