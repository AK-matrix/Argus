"""OpenTelemetry tracing setup.

Configures a tracer provider with an OTLP exporter when ``OTEL_EXPORTER_OTLP_ENDPOINT``
is set, and is otherwise a no-op — so local runs and tests carry no tracing
overhead and no exporter connection errors. Idempotent.
"""

from __future__ import annotations

import os

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

_CONFIGURED = False


def configure_tracing(service_name: str = "argus-pipeline") -> trace.Tracer:
    """Install a tracer provider (OTLP if configured) and return a tracer."""
    global _CONFIGURED
    if not _CONFIGURED:
        provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
        endpoint = os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT")
        if endpoint:
            from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter

            provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
        trace.set_tracer_provider(provider)
        _CONFIGURED = True
    return trace.get_tracer(service_name)
