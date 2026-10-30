#!/usr/bin/env python3
"""Read-only PostgreSQL export into a fresh permanent Mongo project version.

Default invocation only inventories the four project schemas. Examples::

    python scripts/migrate_project_data_to_mongo.py
    python scripts/migrate_project_data_to_mongo.py --write --version import-20261030
    python scripts/migrate_project_data_to_mongo.py --verify --version import-20261030
    python scripts/migrate_project_data_to_mongo.py --activate --version import-20261030

Supply POSTGRES_* and MONGO_* through the process environment. This script never
loads credential files, modifies SQL data, removes caches, or reuses an import
version. An interrupted import is safely restarted with a NEW version/snapshot.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from db.project_data_store import ALLOWED_SCHEMAS, EXCLUDED_TABLES, PROJECT_TABLES, ProjectDataImporter, validate_table

BINARY_TABLES = frozenset({"qsar_models.model_bytes", "qsar_models.model_files"})
PROGRESS_ROWS = 50000


def _emit(event, **fields):
    print(json.dumps({"event": event, **fields}, default=str, sort_keys=True), flush=True)


def connect_source():
    """No credentials are logged or returned in diagnostic messages."""
    try:
        import psycopg2
        from psycopg2.extras import register_uuid
    except ImportError as exc:
        raise RuntimeError("psycopg2 is required to read the PostgreSQL source") from exc
    required = [name for name in ("POSTGRES_HOST", "POSTGRES_USER", "POSTGRES_DB") if not os.getenv(name)]
    if required:
        raise ValueError("Missing source configuration: " + ", ".join(required))
    lock_timeout = int(os.getenv("POSTGRES_MIGRATION_LOCK_TIMEOUT_MS", "5000"))
    statement_timeout = int(os.getenv("POSTGRES_MIGRATION_STATEMENT_TIMEOUT_MS", "600000"))
    if lock_timeout < 1 or statement_timeout < 1:
        raise ValueError("Migration timeouts must be positive milliseconds")
    kwargs = {"host": os.environ["POSTGRES_HOST"], "port": int(os.getenv("POSTGRES_PORT", "5432")), "user": os.environ["POSTGRES_USER"], "dbname": os.environ["POSTGRES_DB"], "connect_timeout": 15, "application_name": "predictor_project_readonly_migration", "options": f"-c lock_timeout={lock_timeout} -c statement_timeout={statement_timeout}"}
    if os.getenv("POSTGRES_PASSWORD"):
        kwargs["password"] = os.environ["POSTGRES_PASSWORD"]
    if os.getenv("POSTGRES_SSLMODE"):
        kwargs["sslmode"] = os.environ["POSTGRES_SSLMODE"]
    connection = psycopg2.connect(**kwargs)
    register_uuid(conn_or_curs=connection)
    return connection


@contextmanager
def source_snapshot(connection):
    connection.set_session(isolation_level="REPEATABLE READ", readonly=True, autocommit=False)
    try:
        with connection.cursor() as cursor:
            cursor.execute("SELECT pg_export_snapshot(), current_database(), current_setting('server_version')")
            snapshot, database, server_version = cursor.fetchone()
        yield {"host": os.getenv("POSTGRES_HOST"), "port": int(os.getenv("POSTGRES_PORT", "5432")), "database": database, "server_version": server_version, "snapshot": snapshot, "isolation": "repeatable read", "readonly": True}
    finally:
        connection.rollback()


def source_inventory(connection, unknown_tables=None):
    """Only reviewed project tables; unknown future tables require review."""
    with connection.cursor() as cursor:
        cursor.execute("""
            SELECT n.nspname, c.relname, c.reltuples::bigint,
                   pg_total_relation_size(c.oid)
            FROM pg_catalog.pg_class c
            JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace
            WHERE n.nspname = ANY(%s) AND c.relkind IN ('r', 'p')
              AND NOT c.relispartition
            ORDER BY n.nspname, c.relname
        """, (sorted(ALLOWED_SCHEMAS),))
        result = []
        for schema, name, estimated_rows, size_bytes in cursor.fetchall():
            table = schema + "." + name
            if table in EXCLUDED_TABLES:
                continue
            entry = {"table": table, "estimated_rows": estimated_rows, "bytes": size_bytes}
            if table not in PROJECT_TABLES:
                if unknown_tables is None:
                    raise ValueError("Unknown source table requires explicit project allowlist review")
                unknown_tables.append(entry)
                continue
            validate_table(table)
            result.append(entry)
        return result


def iter_source_rows(connection, table, batch_size=500):
    """Stream a deterministic table order within the same read-only snapshot."""
    validate_table(table)
    batch_size = 1 if table in BINARY_TABLES else batch_size
    schema, name = table.split(".")
    with connection.cursor() as meta:
        meta.execute("SELECT column_name FROM information_schema.columns WHERE table_schema = %s AND table_name = %s ORDER BY ordinal_position", (schema, name))
        columns = [row[0] for row in meta.fetchall()]
    if not columns:
        raise RuntimeError("Source table has no visible columns")
    # Identifiers are validated before interpolation; no user SQL is accepted.
    quoted = '"' + schema + '"."' + name + '"'
    order = '"id", ctid' if "id" in columns else "ctid"
    cursor = connection.cursor(name="pf_project_export_" + uuid.uuid4().hex)
    cursor.itersize = batch_size
    try:
        cursor.execute(f"SELECT * FROM {quoted} ORDER BY {order}")
        while True:
            batch = cursor.fetchmany(batch_size)
            if not batch:
                break
            for values in batch:
                yield dict(zip(columns, values))
    finally:
        cursor.close()


def capture_canonical_order(connection, store, version, source, progress=None):
    """Capture the actual column collation inside the current source snapshot."""
    with connection.cursor() as cursor:
        cursor.execute("""SELECT d.datcollate, d.datctype, c.collname, c.collprovider,
                   c.collisdeterministic, c.collversion
            FROM pg_catalog.pg_database d
            JOIN pg_catalog.pg_namespace n ON n.nspname = 'qsar_datasets'
            JOIN pg_catalog.pg_class t ON t.relnamespace = n.oid AND t.relname = 'data_points'
            JOIN pg_catalog.pg_attribute a ON a.attrelid = t.oid AND a.attname = 'canon_qsar_smiles'
            JOIN pg_catalog.pg_collation c ON c.oid = a.attcollation
            WHERE d.datname = current_database()""")
        metadata = cursor.fetchone()
    if not metadata:
        raise RuntimeError("Source canonical column collation is unavailable")
    collation = dict(zip(("database_collate", "database_ctype", "column_collation", "provider", "deterministic", "version"), metadata))
    def ordered_values():
        cursor = connection.cursor(name="pf_project_collation_" + uuid.uuid4().hex)
        cursor.itersize = 10000
        try:
            cursor.execute("SELECT DISTINCT canon_qsar_smiles FROM qsar_datasets.data_points ORDER BY canon_qsar_smiles ASC NULLS LAST")
            while True:
                batch = cursor.fetchmany(10000)
                if not batch:
                    return
                for row in batch:
                    yield row[0]
        finally:
            cursor.close()
    return store.write_canonical_order(version, ordered_values(), source, collation, progress=progress)


def stage_import(connection, store, version, inventory, source, batch_size=500):
    tables = [entry["table"] for entry in inventory]
    source = {**source, "inventory": inventory}
    store.start(version, source, tables)
    if "qsar_datasets.data_points" in tables:
        reference = capture_canonical_order(connection, store, version, source, progress=_emit)
        store.attach_canonical_order(version, allow_pending=True)
        _emit("collation_imported", version=version, rows=reference["count"], sha256=reference["sha256"])
    for entry in inventory:
        table = entry["table"]
        _emit("table_start", version=version, table=table)
        started = time.monotonic()
        source_read_seconds = 0.0
        table_batch_size = 1 if table in BINARY_TABLES else batch_size
        def timings():
            elapsed = time.monotonic() - started
            return {"elapsed_seconds": round(elapsed, 3), "source_read_seconds": round(source_read_seconds, 3), "target_and_encoding_seconds": round(max(0.0, elapsed - source_read_seconds), 3)}
        def progress_rows():
            nonlocal source_read_seconds
            source_rows = iter(iter_source_rows(connection, table, table_batch_size))
            count = 0
            while True:
                source_started = time.monotonic()
                try:
                    row = next(source_rows)
                except StopIteration:
                    return
                source_read_seconds += time.monotonic() - source_started
                count += 1
                yield row
                if count % PROGRESS_ROWS == 0:
                    _emit("table_progress", version=version, table=table, rows=count, **timings())
        result = store.write_table(table, progress_rows(), batch_size=table_batch_size)
        _emit("table_imported", version=version, table=table, **result, **timings())
    return store.manifest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--write", action="store_true", help="stage a fresh import; otherwise inventory only")
    parser.add_argument("--verify", action="store_true", help="stream Mongo rows/blobs and compare source counts and hashes")
    parser.add_argument("--progress", action="store_true", help="emit per-table verification progress and timings")
    parser.add_argument("--activate", action="store_true", help="atomically select an already verified version")
    parser.add_argument("--version", help="immutable import version; required for verify/activate without --write")
    parser.add_argument("--batch-size", type=int, default=500)
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.batch_size > 10000:
        parser.error("--batch-size must be between 1 and 10000")
    if (args.verify or args.activate) and not args.write and not args.version:
        parser.error("--version is required for verification or activation of an existing import")
    if args.write and args.activate and not args.verify:
        parser.error("--write --activate requires --verify")
    version = args.version or (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + uuid.uuid4().hex[:8])
    source_connection, store = None, None
    try:
        if args.write or not (args.verify or args.activate):
            source_connection = connect_source()
            with source_snapshot(source_connection) as source:
                unknown_tables = []
                inventory = source_inventory(source_connection, unknown_tables=unknown_tables)
                if not args.write:
                    _emit("inventory", mode="dry-run", tables=inventory, total_bytes=sum(entry["bytes"] for entry in inventory), excluded_tables=sorted(EXCLUDED_TABLES), unknown_tables=unknown_tables)
                    return 0
                if unknown_tables:
                    _emit("unknown_tables", tables=unknown_tables)
                    raise ValueError("Unknown source table requires explicit project allowlist review")
                store = ProjectDataImporter()
                stage_import(source_connection, store, version, inventory, source, args.batch_size)
            _emit("staged", version=version, state="importing")
        if args.verify or args.activate:
            store = store or ProjectDataImporter()
        if args.verify:
            manifest = store.verify(version, progress=_emit) if args.progress else store.verify(version)
            _emit("verified", version=version, table_count=len(manifest["tables"]))
        if args.activate:
            store.activate(version)
            _emit("activated", version=version)
        return 0
    except Exception as exc:
        # Driver exception strings may include connection configuration or SQL
        # contents. Emit a safe category only; all staged data remains inactive.
        _emit("error", category=type(exc).__name__, message="Migration did not complete; active version was not changed unless activation was reported")
        return 1
    finally:
        if source_connection is not None:
            source_connection.close()
        if store is not None:
            store.close()


if __name__ == "__main__":
    raise SystemExit(main())
