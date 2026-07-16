"""Prometheus metrics for the pipeline hot path.

Latency histograms use explicit microsecond-scale buckets aligned to the SLA
targets (10 µs LOB update, 100 µs features, 500 µs inference) so the Grafana
panels can chart P99 against the thresholds directly. All metrics are process-
global and exported over an HTTP endpoint scraped by Prometheus.
"""

from __future__ import annotations

from prometheus_client import Counter, Histogram, start_http_server

# Second-scale buckets covering ~1 µs to ~50 ms.
_LATENCY_BUCKETS = (
    1e-6, 5e-6, 1e-5, 2.5e-5, 5e-5, 1e-4, 2.5e-4, 5e-4, 1e-3, 2.5e-3, 5e-3, 1e-2, 5e-2,
)

MESSAGES_PROCESSED = Counter(
    "argus_messages_processed_total", "Messages applied to the LOB", ["symbol"]
)
FEATURES_EMITTED = Counter(
    "argus_features_emitted_total", "Feature ticks emitted", ["symbol"]
)
PREDICTIONS_EMITTED = Counter(
    "argus_predictions_emitted_total", "Model predictions emitted", ["symbol"]
)
INVARIANT_VIOLATIONS = Counter(
    "argus_invariant_violations_total", "LOB invariant violations detected", ["symbol"]
)

LOB_UPDATE_LATENCY = Histogram(
    "argus_lob_update_seconds", "LOB apply() latency", buckets=_LATENCY_BUCKETS
)
FEATURE_LATENCY = Histogram(
    "argus_feature_seconds", "Feature computation latency", buckets=_LATENCY_BUCKETS
)
INFERENCE_LATENCY = Histogram(
    "argus_inference_seconds", "ONNX inference latency", buckets=_LATENCY_BUCKETS
)
REDIS_PUBLISH_LATENCY = Histogram(
    "argus_redis_publish_seconds", "Redis XADD latency", buckets=_LATENCY_BUCKETS
)


def start_metrics_server(port: int = 9100) -> None:
    """Expose the Prometheus scrape endpoint on ``port``."""
    start_http_server(port)
