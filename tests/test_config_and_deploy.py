"""Tests for Settings configuration management, deploy wiring, and scaled deployment helpers."""
from __future__ import annotations

import importlib.util
import time
from pathlib import Path
from typing import Any

import anyio
import pytest
import yaml
from pydantic import ValidationError

from harness import (
    CacheEntry,
    Harness,
    Settings,
    SideEffect,
    SQLiteCache,
    StudioController,
    clear_settings_cache,
    get_settings,
    load_settings,
)
from harness.studio.server import StudioHttpError


def _load_scaled_module() -> Any:
    script_path = Path(__file__).resolve().parent.parent / "examples" / "scaled_deployment.py"
    spec = importlib.util.spec_from_file_location("scaled_deployment", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_settings_dotenv_and_env_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """HARNESS_* env vars override .env values, while .env overrides field defaults."""
    env_file = tmp_path / ".env"
    env_file.write_text(
        (
            "# Harness production settings\n"
            "HARNESS_CACHE_URL=sqlite:///.harness/from_dotenv.db\n"
            "HARNESS_MEM0_BACKEND=cloud\n"
            "HARNESS_TRACE_DIR=.harness/dotenv_traces\n"
            "HARNESS_MAX_SESSIONS=250\n"
            "HARNESS_REDIS_CLUSTER_NODES=10.0.0.1:6379,10.0.0.2:6380,10.0.0.3\n"
            "HARNESS_QDRANT_URL=http://qdrant.local:6333\n"
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("HARNESS_TRACE_DIR", ".harness/env_override_traces")

    s = load_settings(env_file=env_file)
    assert s.cache_url == "sqlite:///.harness/from_dotenv.db"
    assert s.mem0_backend == "cloud"
    assert s.trace_dir == ".harness/env_override_traces"
    assert s.max_sessions == 250
    assert s.qdrant_url == "http://qdrant.local:6333"
    assert s.parsed_redis_cluster_nodes() == [
        ("10.0.0.1", 6379),
        ("10.0.0.2", 6380),
        ("10.0.0.3", 6379),
    ]

    with pytest.raises(ValidationError):
        Settings(max_sessions=0)

    clear_settings_cache()
    cached_a = get_settings()
    cached_b = get_settings()
    assert cached_a is cached_b
    clear_settings_cache()


def test_harness_and_studio_accept_settings(tmp_path: Path) -> None:
    """Harness & StudioController wire trace_dir, cache_url, OTel, and max_sessions from Settings."""
    db_file = tmp_path / "cfg_cache.db"
    traces = tmp_path / "cfg_traces"
    s = Settings(
        cache_url=f"sqlite:///{db_file}",
        trace_dir=str(traces),
        max_sessions=1,
        otel_service_name="harness-prod-west",
    )
    h = Harness(settings=s)
    assert h.settings is s
    assert h.trace_dir == traces
    assert isinstance(h.cache, SQLiteCache)

    async def _close_h_cache() -> None:
        assert h.cache is not None
        await h.cache.close()

    anyio.run(_close_h_cache)

    studio_ws = tmp_path / "studio_ws"
    studio_ws.mkdir()
    ctrl = StudioController(
        workspace_dir=studio_ws,
        settings=Settings(
            cache_url="sqlite:///.harness/studio_cfg.db",
            trace_dir=".harness/custom_traces",
            max_sessions=1,
            otel_service_name="studio-custom",
        ),
    )
    assert ctrl.max_sessions == 1
    assert ctrl.trace_dir == (studio_ws / ".harness" / "custom_traces").resolve()
    assert ctrl.otel_config is not None
    assert ctrl.otel_config.service_name == "studio-custom"

    async def _exercise_capacity() -> None:
        try:
            async with anyio.create_task_group() as tg:
                await ctrl.start_run({"task": "first run"}, task_group=tg)
                with pytest.raises(StudioHttpError, match="Session capacity limit reached") as exc_info:
                    await ctrl.start_run({"task": "second run"}, task_group=tg)
                assert exc_info.value.status_code == 429
        finally:
            await ctrl.aclose()

    anyio.run(_exercise_capacity)


def test_scaled_deployment_helpers_and_manifests(tmp_path: Path) -> None:
    """Validate PostgreSQL pool config, Redis Cluster config, K8s manifests, & SQLite->PG export."""
    mod = _load_scaled_module()
    scaled = Settings(
        cache_url="redis://redis-cluster-0.redis-headless:6379/0",
        mem0_backend="cloud",
        database_url="postgresql+asyncpg://harness:secret@pg:5432/harness",
        db_pool_size=24,
        db_max_overflow=48,
        db_pool_pre_ping=True,
        redis_cluster_nodes="10.0.1.10:6379,10.0.1.11:6379",
        qdrant_url="http://qdrant:6333",
        max_sessions=2500,
    )

    pg_cfg = mod.build_postgres_pool_config(scaled)
    assert pg_cfg["pool_size"] == 24
    assert pg_cfg["max_overflow"] == 48
    assert pg_cfg["pool_pre_ping"] is True
    assert "postgresql+asyncpg://" in pg_cfg["url"]

    rc_cfg = mod.build_redis_cluster_config(scaled)
    assert rc_cfg["startup_nodes"] == [
        {"host": "10.0.1.10", "port": 6379},
        {"host": "10.0.1.11", "port": 6379},
    ]

    k8s_rendered = mod.render_kubernetes_manifest(scaled)
    docs = list(yaml.safe_load_all(k8s_rendered))
    assert [d["kind"] for d in docs] == ["Deployment", "Service", "HorizontalPodAutoscaler"]

    # Static deployment assets parse cleanly
    deploy_dir = Path(__file__).resolve().parent.parent / "examples" / "deploy"
    k8s_static = list(yaml.safe_load_all((deploy_dir / "k8s-harness-studio.yaml").read_text(encoding="utf-8")))
    assert len(k8s_static) == 3
    litestream_cfg = yaml.safe_load((deploy_dir / "litestream.yml").read_text(encoding="utf-8"))
    assert "dbs" in litestream_cfg and len(litestream_cfg["dbs"]) == 1

    # Seed SQLiteCache + export PostgreSQL migration SQL
    sqlite_db = tmp_path / "seed.db"
    out_sql = tmp_path / "pg_migration.sql"
    cache = SQLiteCache(sqlite_db)

    async def _seed() -> None:
        await cache.set(
            CacheEntry(
                cache_key="k_test_1",
                tool_name="lookup_order",
                tool_version="1",
                side_effect=SideEffect.READ,
                output={"order_id": "ord_9", "total": 99.5},
                created_at_ms=int(time.time() * 1000),
                expires_at_ms=None,
            )
        )
        cache.save_checkpoint(
            checkpoint_id="cp_test_1",
            run_id="run_test_1",
            step_index=2,
            status="done",
            reason_code="DONE",
            state_hash="hash_xyz",
            payload={"step": 2, "state": {"order_id": "ord_9"}},
        )
        await cache.close()

    anyio.run(_seed)
    report = mod.migrate_sqlite_to_postgres(sqlite_db, output_sql_path=out_sql)
    assert report["tool_cache_rows"] == 1
    assert report["checkpoint_rows"] == 1
    sql_text = out_sql.read_text(encoding="utf-8")
    assert "CREATE TABLE IF NOT EXISTS tool_cache" in sql_text
    assert "INSERT INTO tool_cache" in sql_text
    assert "INSERT INTO checkpoints" in sql_text
    assert "ord_9" in sql_text
