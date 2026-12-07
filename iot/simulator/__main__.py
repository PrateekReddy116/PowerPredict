"""PowerPredict MQTT simulator CLI. Publishes SIMULATED readings only."""

from __future__ import annotations

import argparse
import logging
import os

from iot.env import mqtt_settings
from iot.simulator.buildings import resolve_building_ids
from iot.simulator.patterns import generate_reading
from iot.simulator.payload import MQTT_ORIGINS, SCHEMA_VERSION, topic_filter, topic_for
from iot.simulator.publisher import SIMULATED_BANNER, run_loop


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m iot.simulator",
        description=(
            "Publish SIMULATED building sensor readings to Mosquitto. "
            "data_origin is always simulated_iot. This is not live physical sensor data. "
            "Historical CSV ingest never uses this publisher."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print one simulated payload per building and exit (no MQTT connect).",
    )
    parser.add_argument(
        "--direct-db",
        action="store_true",
        help=(
            "Write simulated_iot rows straight into DATABASE_URL (no Mosquitto). "
            "Use when Docker is unavailable so the IoT dashboard can show simulated data."
        ),
    )
    parser.add_argument(
        "--live-now",
        action="store_true",
        help=(
            "Continuous wall-clock stream for Overview: timestamps = now, small jitter so "
            "values update every tick. Does not jump the simulated hour (use --accelerate "
            "for a 24h IoT curve instead). Implies --direct-db."
        ),
    )
    parser.add_argument(
        "--buildings",
        nargs="+",
        metavar="ID",
        help="Building ids to publish. Default: pipeline selection, else building_001/002/003.",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=5.0,
        help="Wall-clock seconds between publish ticks (default: 5; --live-now default 1).",
    )
    parser.add_argument(
        "--accelerate",
        action="store_true",
        help=(
            "Faster demo tick; also jumps simulated clock +60 min/tick so IoT charts show "
            "day/night (unless --live-now)."
        ),
    )
    parser.add_argument(
        "--tick-minutes",
        type=float,
        default=0.0,
        help="If > 0, advance a simulated clock by this many minutes each tick.",
    )
    parser.add_argument(
        "--ticks",
        type=int,
        default=None,
        help="Publish this many ticks then exit (default: run until Ctrl+C).",
    )
    parser.add_argument(
        "--host",
        default=None,
        help="Broker host (default: MQTT_HOST from .env / environment).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Broker port (default: MQTT_PORT from .env / environment).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s SIMULATED %(levelname)s %(name)s: %(message)s",
    )
    parser = build_parser()
    args = parser.parse_args(argv)
    settings = mqtt_settings()
    if args.host:
        settings["host"] = args.host
    if args.port:
        settings["port"] = args.port
    buildings = resolve_building_ids(args.buildings)
    root = settings["topic_root"]

    print(SIMULATED_BANNER.strip())
    print(f"Allowed MQTT data_origin values: {', '.join(sorted(MQTT_ORIGINS))}")
    print(f"schema_version={SCHEMA_VERSION}  occupancy_source=simulated")
    print(f"Subscribe filter: {topic_filter(root)}")
    print(f"Buildings: {', '.join(buildings)}")
    print("Historical CSV ingest must not use this publisher.")
    if os.environ.get("MQTT_PASSWORD"):
        print(f"Broker: {settings['host']}:{settings['port']} (credentials from env, not source)")
    else:
        print(f"Broker: {settings['host']}:{settings['port']} (set MQTT_USERNAME / MQTT_PASSWORD in .env)")

    if args.live_now:
        args.direct_db = True
        if args.interval == 5.0:
            args.interval = 1.0
        if args.accelerate:
            parser.error("--live-now uses wall-clock time; do not combine with --accelerate "
                         "(use --accelerate for the 24h IoT curve instead)")

    if args.dry_run and args.direct_db:
        parser.error("use either --dry-run or --direct-db/--live-now, not both")

    if args.dry_run:
        for building_id in buildings:
            payload = generate_reading(building_id)
            print(f"{topic_for(building_id, root=root)}  {payload}")
        return 0

    if args.direct_db:
        from iot.simulator.direct_db import run_direct_db_loop

        return run_direct_db_loop(
            building_ids=buildings,
            interval_s=args.interval,
            ticks=args.ticks,
            accelerate=args.accelerate,
            tick_minutes=args.tick_minutes,
            live_now=bool(args.live_now),
        )

    return run_loop(
        settings=settings,
        building_ids=buildings,
        interval_s=args.interval,
        ticks=args.ticks,
        accelerate=args.accelerate,
        tick_minutes=args.tick_minutes,
        client_id=f"powerpredict-simulator-{os.getpid()}",
    )


if __name__ == "__main__":
    raise SystemExit(main())
