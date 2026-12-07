"""Scaled deployment reference: PostgreSQL pool, Redis Cluster, Kubernetes, & Litestream migration."""
from __future__ import annotations

import importlib
import json
import sqlite3
import tempfile
import time
from pathlib import Path
from typing import Any

import anyio

from harness.cache import CacheEntry, SQLiteCache
from harness.config import Settings
from harness.core.models import SideEffect

_PG_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS tool_cache (
    cache_key     TEXT PRIMARY KEY,
    tool_name     TEXT NOT NULL,
    tool_version  TEXT NOT NULL,
    side_effect   TEXT NOT NULL,
    output_json   JSONB NOT NULL,
    created_at_ms BIGINT NOT NULL,
    expires_at_ms BIGINT,
    hit_count     INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_tool_cache_expires
    ON tool_cache (expires_at_ms)
    WHERE expires_at_ms IS NOT NULL;

CREATE TABLE IF NOT EXISTS checkpoints (
    checkpoint_id TEXT PRIMARY KEY,
    run_id        TEXT NOT NULL,
    step_index    INTEGER NOT NULL,
    status        TEXT NOT NULL,
    reason_code   TEXT NOT NULL,
    state_hash    TEXT NOT NULL,
    payload_json  JSONB NOT NULL,
    created_at_ms BIGINT NOT NULL,
    resumed_at_ms BIGINT
);

CREATE INDEX IF NOT EXISTS idx_checkpoints_run_id
    ON checkpoints (run_id, step_index);
"""


def build_postgres_pool_config(settings: Settings) -> dict[str, Any]:
    """Build tuned SQLAlchemy `async_sessionmaker` + connection-pool parameters."""
    url = settings.database_url or "postgresql+asyncpg://harness:harness@postgres:5432/agent_harness"
    return {
        "url": url,
        "pool_size": settings.db_pool_size,
        "max_overflow": settings.db_max_overflow,
        "pool_pre_ping": settings.db_pool_pre_ping,
        "pool_recycle": 1800,
        "expire_on_commit": False,
    }


def create_postgres_async_pool(settings: Settings) -> tuple[Any, Any]:
    """Instantiate SQLAlchemy async engine + `async_sessionmaker` (requires `agent-harness[deploy]`)."""
    cfg = build_postgres_pool_config(settings)
    try:
        sa_async = importlib.import_module("sqlalchemy.ext.asyncio")
    except ImportError as exc:
        raise RuntimeError(
            "PostgreSQL async pooling requires optional extra: pip install 'agent-harness[deploy]'"
        ) from exc

    engine = sa_async.create_async_engine(
        cfg["url"],
        pool_size=cfg["pool_size"],
        max_overflow=cfg["max_overflow"],
        pool_pre_ping=cfg["pool_pre_ping"],
        pool_recycle=cfg["pool_recycle"],
    )
    session_factory = sa_async.async_sessionmaker(engine, expire_on_commit=cfg["expire_on_commit"])
    return engine, session_factory


def build_redis_cluster_config(settings: Settings) -> dict[str, Any]:
    """Build Redis Cluster startup-node configuration for distributed `RedisCache` / rate limiters."""
    nodes = settings.parsed_redis_cluster_nodes() or [
        ("redis-cluster-0.redis-headless", 6379),
        ("redis-cluster-1.redis-headless", 6379),
        ("redis-cluster-2.redis-headless", 6379),
    ]
    return {
        "startup_nodes": [{"host": h, "port": p} for h, p in nodes],
        "decode_responses": True,
        "read_from_replicas": True,
        "require_full_coverage": True,
        "socket_timeout": 5.0,
        "socket_connect_timeout": 5.0,
    }


def create_redis_cluster_client(settings: Settings) -> Any:
    """Create `redis.asyncio.cluster.RedisCluster` client (requires `agent-harness[redis]`)."""
    cfg = build_redis_cluster_config(settings)
    try:
        cluster_mod = importlib.import_module("redis.asyncio.cluster")
    except ImportError as exc:
        raise RuntimeError(
            "Redis Cluster support requires optional extra: pip install 'agent-harness[redis]'"
        ) from exc

    startup = [cluster_mod.ClusterNode(n["host"], n["port"]) for n in cfg["startup_nodes"]]
    return cluster_mod.RedisCluster(
        startup_nodes=startup,
        decode_responses=cfg["decode_responses"],
        read_from_replicas=cfg["read_from_replicas"],
        socket_timeout=cfg["socket_timeout"],
        socket_connect_timeout=cfg["socket_connect_timeout"],
    )


def _pg_quote(value: Any) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, (int, float)):
        return str(value)
    escaped = str(value).replace("'", "''")
    return f"'{escaped}'"


def migrate_sqlite_to_postgres(
    sqlite_path: str | Path,
    *,
    output_sql_path: str | Path | None = None,
) -> dict[str, Any]:
    """Export a Litestream-restored SQLite WAL DB (`tool_cache` + `checkpoints`) into PostgreSQL SQL."""
    src = Path(sqlite_path)
    if not src.is_file():
        raise FileNotFoundError(f"SQLite snapshot not found: {src}")

    conn = sqlite3.connect(str(src))
    conn.row_factory = sqlite3.Row
    try:
        cache_rows = conn.execute(
            """
            SELECT cache_key, tool_name, tool_version, side_effect,
                   output_json, created_at_ms, expires_at_ms, hit_count
            FROM tool_cache
            """
        ).fetchall()
        cp_rows = conn.execute(
            """
            SELECT checkpoint_id, run_id, step_index, status, reason_code,
                   state_hash, payload_json, created_at_ms, resumed_at_ms
            FROM checkpoints
            """
        ).fetchall()
    finally:
        conn.close()

    stmts: list[str] = ["BEGIN;", _PG_SCHEMA_SQL.strip()]

    for row in cache_rows:
        # Validate JSON cleanly before emitting ::jsonb literals
        json.loads(str(row["output_json"]))
        stmts.append(
            "INSERT INTO tool_cache "
            "(cache_key, tool_name, tool_version, side_effect, output_json, created_at_ms, expires_at_ms, hit_count) "
            f"VALUES ({_pg_quote(row['cache_key'])}, {_pg_quote(row['tool_name'])}, "
            f"{_pg_quote(row['tool_version'])}, {_pg_quote(row['side_effect'])}, "
            f"{_pg_quote(row['output_json'])}::jsonb, {int(row['created_at_ms'])}, "
            f"{_pg_quote(row['expires_at_ms'])}, {int(row['hit_count'])}) "
            "ON CONFLICT (cache_key) DO UPDATE SET "
            "output_json = EXCLUDED.output_json, expires_at_ms = EXCLUDED.expires_at_ms, hit_count = EXCLUDED.hit_count;"
        )

    for row in cp_rows:
        json.loads(str(row["payload_json"]))
        stmts.append(
            "INSERT INTO checkpoints "
            "(checkpoint_id, run_id, step_index, status, reason_code, state_hash, payload_json, created_at_ms, resumed_at_ms) "
            f"VALUES ({_pg_quote(row['checkpoint_id'])}, {_pg_quote(row['run_id'])}, "
            f"{int(row['step_index'])}, {_pg_quote(row['status'])}, {_pg_quote(row['reason_code'])}, "
            f"{_pg_quote(row['state_hash'])}, {_pg_quote(row['payload_json'])}::jsonb, "
            f"{int(row['created_at_ms'])}, {_pg_quote(row['resumed_at_ms'])}) "
            "ON CONFLICT (checkpoint_id) DO NOTHING;"
        )

    stmts.append("COMMIT;")
    sql_text = "\n\n".join(stmts) + "\n"
    if output_sql_path is not None:
        out = Path(output_sql_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(sql_text, encoding="utf-8")

    return {
        "tool_cache_rows": len(cache_rows),
        "checkpoint_rows": len(cp_rows),
        "sql": sql_text,
    }


def render_kubernetes_manifest(settings: Settings) -> str:
    """Render a production Kubernetes Deployment, Service, and HPA manifest."""
    return f"""apiVersion: apps/v1
kind: Deployment
metadata:
  name: agent-harness-studio
  labels:
    app: agent-harness-studio
spec:
  replicas: 3
  selector:
    matchLabels:
      app: agent-harness-studio
  template:
    metadata:
      labels:
        app: agent-harness-studio
    spec:
      containers:
        - name: harness-backend
          image: ghcr.io/nikhil-merugu/agent-harness:latest
          command: ["harness", "backend", "--host", "0.0.0.0", "--port", "{settings.studio_port}"]
          ports:
            - containerPort: {settings.studio_port}
          env:
            - name: HARNESS_CACHE_URL
              value: "{settings.cache_url}"
            - name: HARNESS_MEM0_BACKEND
              value: "{settings.mem0_backend}"
            - name: HARNESS_QDRANT_URL
              value: "{settings.qdrant_url or 'http://qdrant.default.svc:6333'}"
            - name: HARNESS_REDIS_CLUSTER_NODES
              value: "{settings.redis_cluster_nodes or 'redis-cluster-0.redis-headless:6379,redis-cluster-1.redis-headless:6379'}"
            - name: HARNESS_MAX_SESSIONS
              value: "{settings.max_sessions}"
            - name: HARNESS_OTEL_SERVICE_NAME
              value: "{settings.otel_service_name}"
          readinessProbe:
            httpGet:
              path: /health
              port: {settings.studio_port}
            initialDelaySeconds: 5
            periodSeconds: 10
          livenessProbe:
            httpGet:
              path: /health
              port: {settings.studio_port}
            initialDelaySeconds: 15
            periodSeconds: 20
          resources:
            requests:
              cpu: "250m"
              memory: "512Mi"
            limits:
              cpu: "1000m"
              memory: "2Gi"
---
apiVersion: v1
kind: Service
metadata:
  name: agent-harness-studio
spec:
  selector:
    app: agent-harness-studio
  ports:
    - name: http
      port: 80
      targetPort: {settings.studio_port}
---
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: agent-harness-studio-hpa
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: agent-harness-studio
  minReplicas: 3
  maxReplicas: 12
  metrics:
    - type: Resource
      resource:
        name: cpu
        target:
          type: Utilization
          averageUtilization: 70
"""


def main() -> None:
    """Demonstrate scaled config, PostgreSQL pool, Redis Cluster, K8s manifest & migration."""
    scaled = Settings(
        cache_url="redis://redis-cluster-0.redis-headless:6379/0",
        mem0_backend="cloud",
        database_url="postgresql+asyncpg://harness:harness@postgres:5432/agent_harness",
        db_pool_size=20,
        db_max_overflow=40,
        db_pool_pre_ping=True,
        redis_cluster_nodes="10.0.1.10:6379,10.0.1.11:6379,10.0.1.12:6379",
        qdrant_url="http://qdrant.internal:6333",
        max_sessions=5000,
    )
    print("PostgreSQL Pool Config:", json.dumps(build_postgres_pool_config(scaled), indent=2))
    print("Redis Cluster Config:", json.dumps(build_redis_cluster_config(scaled), indent=2))

    # Offline Litestream-style SQLite WAL -> PostgreSQL migration demo
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "harness.db"
        sql_out = Path(tmp) / "migrate_pg.sql"
        cache = SQLiteCache(db_path)

        async def _seed_and_close() -> None:
            await cache.set(
                CacheEntry(
                    cache_key="k_demo_1",
                    tool_name="lookup_order",
                    tool_version="1",
                    side_effect=SideEffect.READ,
                    output={"order_id": "ord_1", "total": 120.0},
                    created_at_ms=int(time.time() * 1000),
                    expires_at_ms=None,
                )
            )
            cache.save_checkpoint(
                checkpoint_id="cp_demo_1",
                run_id="run_demo_1",
                step_index=1,
                status="done",
                reason_code="DONE",
                state_hash="abc123",
                payload={"step": 1, "state": {"order_id": "ord_1"}},
            )
            await cache.close()

        anyio.run(_seed_and_close)
        report = migrate_sqlite_to_postgres(db_path, output_sql_path=sql_out)
        print(
            f"Migrated {report['tool_cache_rows']} tool_cache row(s) and "
            f"{report['checkpoint_rows']} checkpoint row(s) -> {sql_out}"
        )


if __name__ == "__main__":
    main()
