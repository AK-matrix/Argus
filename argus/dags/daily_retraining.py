"""Airflow DAG: retrain DeepLOB nightly from the day's messages.

Runs after the close: parse the latest ITCH file, then retrain and re-export the
model. The DAG is import-safe without Airflow installed (the import is guarded)
so the module does not break the rest of the package in environments that only
need the pipeline.
"""

from __future__ import annotations

from datetime import datetime, timedelta

try:
    from airflow import DAG
    from airflow.operators.bash import BashOperator

    _AIRFLOW = True
except ImportError:  # Airflow is an operational dependency, not a runtime one.
    _AIRFLOW = False


def build_dag() -> object:
    """Construct the daily retraining DAG."""
    default_args = {
        "owner": "arnav",
        "retries": 1,
        "retry_delay": timedelta(minutes=5),
    }
    with DAG(
        dag_id="argus_daily_retraining",
        default_args=default_args,
        schedule="0 21 * * 1-5",  # 21:00 on trading days.
        start_date=datetime(2024, 1, 1),
        catchup=False,
        tags=["argus", "ml"],
    ) as dag:
        parse = BashOperator(
            task_id="parse_itch",
            bash_command="python -m argus.ingestion.itch_parser "
            "--input 'data/itch/*.gz' --output data/processed/AAPL_messages.csv",
        )
        train = BashOperator(
            task_id="train_deeplob",
            bash_command="python -m argus.ml.training.train "
            "--messages data/processed/AAPL_messages.csv",
        )
        parse >> train
    return dag


if _AIRFLOW:
    dag = build_dag()
