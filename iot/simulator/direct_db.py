"""Write SIMULATED IoT readings straight into the app database (no Mosquitto).

Use this when Docker/Mosquitto is unavailable. Still labeled simulated_iot — never LIVE.
"""

from __future__ import annotations

import logging
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from iot.simulator.patterns import generate_reading
from iot.simulator.payload import validate_mqtt_payload

logger = logging.getLogger("iot.simulator.direct_db")

REPO_ROOT = Path(__file__).resolve().parents[2]


def _ensure_backend_imports() -> None:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    backend = REPO_ROOT / "backend"
    if str(backend) not in sys.path:
        sys.path.insert(0, str(backend))


def run_direct_db_loop(
    *,
    building_ids: list[str],
    interval_s: float = 5.0,
    ticks: int | None = None,
    accelerate: bool = False,
    tick_minutes: float = 0.0,
    live_now: bool = False,
    now_fn: Callable[[], datetime] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> int:
    """Generate simulated payloads and persist via the same ingest path as MQTT."""
    _ensure_backend_imports()
    from app.db.session import get_session_factory, reset_engine
    from app.models import load_all_models
    from app.services.iot_ingest import persist_mqtt_reading

    load_all_models()
    reset_engine()
    factory = get_session_factory()

    wait = 1.0 if accelerate and interval_s >= 5.0 and not live_now else max(0.05, interval_s)
    # live_now: wall-clock timestamps for Overview “current” tile (no hour jumps).
    # accelerate (without live_now): jump +60 simulated minutes so IoT chart shows a day curve.
    if live_now:
        sim_step_minutes = 0.0
        use_jitter = True
    else:
        sim_step_minutes = tick_minutes if tick_minutes > 0 else (60.0 if accelerate else 0.0)
        use_jitter = False
    now = (now_fn or (lambda: datetime.now(UTC)))()
    # End the accelerated day at ~wall-clock now so Showcase B (--live-now) timestamps
    # stay newer than Showcase A's last point (and the Overview chart isn't in the future).
    if sim_step_minutes > 0 and not live_now:
        steps = max(0, (ticks - 1) if ticks is not None else 23)
        clock = now - timedelta(minutes=sim_step_minutes * steps)
    else:
        clock = now
    written = 0

    logger.warning(
        "SIMULATED direct-db writer starting for %s (no Mosquitto)",
        ", ".join(building_ids),
    )
    print(
        "Mode: --direct-db  →  writes simulated_iot rows to DATABASE_URL (no MQTT broker).",
        flush=True,
    )
    if live_now:
        print(
            "Mode: --live-now  →  wall-clock timestamps + small jitter (Overview current updates). "
            "Still simulated_iot — not a real meter.",
            flush=True,
        )
    elif sim_step_minutes > 0:
        print(
            f"Simulated clock advances +{sim_step_minutes:g} min per tick "
            "(so energy/occupancy can change). Override with --tick-minutes.",
            flush=True,
        )

    try:
        iteration = 0
        while ticks is None or iteration < ticks:
            db = factory()
            try:
                for building_id in building_ids:
                    raw = generate_reading(building_id, clock, jitter=use_jitter)
                    payload = validate_mqtt_payload(raw)
                    persist_mqtt_reading(db, payload)
                    written += 1
                    logger.info(
                        "SIMULATED direct-db %s ts=%s energy_kwh=%s occupancy=%s",
                        building_id,
                        payload["ts"].isoformat(),
                        payload["energy_kwh"],
                        payload["occupancy"],
                    )
                db.commit()
            except Exception:
                db.rollback()
                logger.exception("direct-db write failed")
                raise
            finally:
                db.close()

            iteration += 1
            if ticks is not None and iteration >= ticks:
                break
            sleep_fn(wait)
            if sim_step_minutes > 0:
                clock = clock + timedelta(minutes=sim_step_minutes)
            else:
                clock = (now_fn or (lambda: datetime.now(UTC)))()
    except KeyboardInterrupt:
        logger.warning("SIMULATED direct-db writer stopped by user")
    finally:
        logger.warning("SIMULATED direct-db finished (%s rows)", written)
    return 0
