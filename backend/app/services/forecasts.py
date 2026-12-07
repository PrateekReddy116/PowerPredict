"""Query stored next-hour forecasts. Empty when no training run wrote rows — never dummy y_pred."""

from __future__ import annotations

from collections import defaultdict
from datetime import timezone

from sqlalchemy.orm import Session

from app.models.forecast import Forecast
from app.models.model_metric import ModelMetric

FORECAST_LIMIT = 10_000
LIST_LIMIT = 500
HEATMAP_LIMIT = 50_000

_DOW_LABELS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


def serialize_forecast(row: Forecast, model_name: str | None = None) -> dict:
    return {
        "id": row.id,
        "building_id": row.building_id,
        "model_run_id": row.model_metrics_id,
        "model_metrics_id": row.model_metrics_id,
        "target_ts": row.target_ts,
        "y_true": row.y_true,
        "y_pred": row.y_pred,
        "split": row.split,
        "model_name": model_name,
    }


def query_forecasts(
    db: Session,
    *,
    building_id: str | None = None,
    model: str | None = None,
    limit: int = FORECAST_LIMIT,
) -> list[dict]:
    q = db.query(Forecast, ModelMetric.model_name).outerjoin(
        ModelMetric, Forecast.model_metrics_id == ModelMetric.id
    )
    if building_id is not None:
        q = q.filter(Forecast.building_id == building_id)
    if model is not None:
        q = q.filter(ModelMetric.model_name == model)
    rows = q.order_by(Forecast.target_ts.asc()).limit(limit).all()
    return [serialize_forecast(forecast, name) for forecast, name in rows]


def forecast_error_heatmap(
    db: Session,
    *,
    building_id: str,
    model: str | None = None,
    limit: int = HEATMAP_LIMIT,
) -> dict:
    """Mean |y_true − y_pred| by UTC hour × weekday. Never invents cells with fake errors."""
    q = db.query(Forecast, ModelMetric.model_name).outerjoin(
        ModelMetric, Forecast.model_metrics_id == ModelMetric.id
    )
    q = q.filter(Forecast.building_id == building_id)
    if model is not None:
        q = q.filter(ModelMetric.model_name == model)
    rows = q.order_by(Forecast.target_ts.asc()).limit(limit).all()

    buckets: dict[tuple[int, int], list[float]] = defaultdict(list)
    skipped = 0
    for forecast, _name in rows:
        if forecast.y_true is None:
            skipped += 1
            continue
        ts = forecast.target_ts
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        else:
            ts = ts.astimezone(timezone.utc)
        hour = ts.hour
        # Monday=0 … Sunday=6 (ISO weekday - 1)
        dow = ts.weekday()
        buckets[(hour, dow)].append(abs(float(forecast.y_true) - float(forecast.y_pred)))

    cells: list[dict] = []
    used = 0
    for hour in range(24):
        for dow in range(7):
            errs = buckets.get((hour, dow), [])
            used += len(errs)
            cells.append(
                {
                    "hour": hour,
                    "dow": dow,
                    "dow_label": _DOW_LABELS[dow],
                    "mae": (sum(errs) / len(errs)) if errs else None,
                    "n": len(errs),
                }
            )

    return {
        "building_id": building_id,
        "model": model,
        "n_used": used,
        "n_skipped_no_y_true": skipped,
        "cells": cells,
    }
