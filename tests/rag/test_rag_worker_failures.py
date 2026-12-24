"""Worker 停机、瞬态异常和 CLI 失败路径，不连接外部服务。"""

import asyncio
import errno
import json
import os
import signal
from contextlib import asynccontextmanager
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from shed_agent import rag_worker as cli
from shed_agent.RAG import ImageModelSettings, RagContainer, SmartOCRPipeline, open_image_pipeline
from shed_agent.RAG.worker import RagWorker, WorkerOptions
from shed_agent.RAG.worker import postgres


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
@pytest.mark.parametrize("failure", ["unlisten", "release", "both"])
async def test_listener_cancellation_survives_cleanup_failure(failure):
    ready = asyncio.Event()
    conn = Mock(is_closed=Mock(return_value=False), add_listener=AsyncMock(), remove_listener=AsyncMock())
    if failure in ("unlisten", "both"):
        conn.remove_listener.side_effect = ConnectionResetError("disconnect")

    @asynccontextmanager
    async def acquire(*, timeout=None):
        try:
            yield conn
        finally:
            if failure in ("release", "both"):
                raise TimeoutError("reset failed")

    db = SimpleNamespace(acquire=Mock(side_effect=acquire), get_max_size=lambda: 3)
    listener = asyncio.create_task(postgres.listen(db, lambda _: ready.set()))
    try:
        await asyncio.wait_for(ready.wait(), 1)
        listener.cancel()
        done, _ = await asyncio.wait([listener], timeout=0.3)
        assert listener in done and listener.cancelled(), "cancelled listener entered reconnect backoff"
        db.acquire.assert_called_once_with(timeout=10)
        if failure != "release":
            conn.terminate.assert_called_once()
    finally:
        if not listener.done():
            listener.cancel()
        await asyncio.gather(listener, return_exceptions=True)


@pytest.mark.anyio
async def test_cancel_during_registration_never_unlistens():
    started = asyncio.Event()

    async def add(*args):
        started.set()
        await asyncio.Future()

    conn = Mock(is_closed=Mock(return_value=False), add_listener=add, remove_listener=AsyncMock())

    @asynccontextmanager
    async def acquire(*, timeout):
        yield conn

    db = SimpleNamespace(acquire=acquire, get_max_size=lambda: 3)
    task = asyncio.create_task(postgres.listen(db, Mock()))
    await asyncio.wait_for(started.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 1)
    conn.remove_listener.assert_not_called()
    conn.terminate.assert_called_once()


@pytest.mark.anyio
async def test_worker_shutdown_terminates_half_open_listener_before_release(monkeypatch):
    ready, stop = asyncio.Event(), asyncio.Event()
    monkeypatch.setattr(postgres, "_LISTENER_TIMEOUT", 0.03)
    conn = Mock(is_closed=Mock(return_value=False))

    async def add(*args):
        ready.set()

    async def remove(*args):
        await asyncio.Future()

    conn.add_listener = add
    conn.remove_listener = remove
    released = []

    @asynccontextmanager
    async def acquire(*, timeout):
        try:
            yield conn
        finally:
            released.append(conn.terminate.called)

    db = SimpleNamespace(acquire=acquire, get_max_size=lambda: 3)
    worker = RagWorker({"default": AsyncMock(return_value=False)}, database=db,
                       options=WorkerOptions(concurrency={"default": 1}, poll_seconds=300))
    host = asyncio.create_task(worker.run(stop))
    await asyncio.wait_for(ready.wait(), 1)
    stop.set()
    await asyncio.wait_for(host, 1)
    assert released == [True]


@pytest.mark.parametrize("number", [errno.ENETUNREACH, errno.EHOSTUNREACH, 10051, 10065])
def test_network_errors_only(number):
    assert postgres.is_transient(OSError(number, "offline"))
    exc = OSError("winsock")
    exc.winerror = number
    assert postgres.is_transient(exc)
    assert not postgres.is_transient(OSError(errno.ENOSPC, "disk full"))
    assert not postgres.is_transient(FileNotFoundError("missing"))


def test_asyncpg_transient_errors_are_selective():
    pg = pytest.importorskip("asyncpg")
    for exc in (pg.InterfaceError("connection is closed"), pg.QueryCanceledError(), pg.OutOfMemoryError()):
        assert postgres.is_transient(exc)
    for exc in (pg.InterfaceError("pool is closed"), pg.InterfaceError("another operation is in progress"),
                pg.UndefinedColumnError(), pg.InvalidPasswordError(), RuntimeError("connection is closed")):
        assert not postgres.is_transient(exc)


@pytest.mark.anyio
@pytest.mark.parametrize("key,missing", [("caption_api_key", "OCR_API_KEY"), ("ocr_api_key", "CAPTION_API_KEY")])
async def test_partial_smartocr_fails_before_claim_but_custom_pipeline_still_works(key, missing):
    db = AsyncMock()
    options = WorkerOptions(concurrency={"multimodal": 1})
    async with open_image_pipeline(ImageModelSettings(**{key: "dummy"})) as pipeline:
        writer = RagContainer(db, Mock(), Mock(), Mock(), image_pipeline=pipeline)
        with pytest.raises(cli.WorkerConfigError, match=missing):
            cli.build_rag_worker(writer, options=options)
        cli.build_rag_worker(writer, options=WorkerOptions(concurrency={"default": 1}))
        custom = SmartOCRPipeline(captioner=Mock(), ocrer=Mock())
        cli.build_rag_worker(replace(writer, image_pipeline=custom), options=options)
    db.fetchrow.assert_not_called()


def test_chat_specs_normalize_before_deduplication():
    spec = " paper = openai / org/model "
    values = {"OPENAI_API_KEY": " dummy ", "OPENAI_BASE_URL": "   "}
    config = cli._chat_configs([spec], values)["paper"]
    assert config.model == "org/model" and config.base_url is None
    with pytest.raises(cli.WorkerConfigError, match="unique"):
        cli._chat_configs([spec, "paper=openai/other"], values)
    values["OPENAI_BASE_URL"] = "  https://example.invalid/v1  "
    assert cli._chat_configs([spec], values)["paper"].base_url == "https://example.invalid/v1"


def _stub_cli(monkeypatch, **methods):
    @asynccontextmanager
    async def open_writer(settings):
        yield SimpleNamespace(database=Mock())

    monkeypatch.setattr(cli, "_load_env_mapping", lambda **kwargs: {})
    monkeypatch.setattr(cli, "open_rag_container", open_writer)
    monkeypatch.setattr(cli, "check_schema", AsyncMock())
    factory = Mock(return_value=SimpleNamespace(**methods))
    monkeypatch.setattr(cli, "build_rag_worker", factory)
    return factory


def test_startup_sigint_cancels_schema_check(monkeypatch):
    async def check(db):
        signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
        await asyncio.sleep(0)

    factory = _stub_cli(monkeypatch, run=AsyncMock())
    monkeypatch.setattr(cli, "check_schema", check)
    assert cli.main(["run", "--queues", "default"]) == 130
    factory.assert_not_called()


def test_interrupted_drain_reports_partial_progress(monkeypatch, capsys):
    async def drain(stop):
        signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
        # 回调尚未被事件循环调度，CLI 也必须报告中断。
        return {"default": 2}

    original = signal.getsignal(signal.SIGTERM)
    _stub_cli(monkeypatch, drain_ready=drain)
    assert cli.main(["drain", "--queues", "default"]) == 130
    assert json.loads(capsys.readouterr().out) == {"claimed": {"default": 2}, "interrupted": True}
    assert signal.getsignal(signal.SIGTERM) is original


def test_two_signals_in_one_loop_tick_force_cancellation(monkeypatch):
    async def run(stop):
        handler = signal.getsignal(signal.SIGINT)
        handler(signal.SIGINT, None)
        handler(signal.SIGINT, None)
        await asyncio.sleep(0)
        pytest.fail("second signal did not cancel the worker")

    _stub_cli(monkeypatch, run=run)
    assert cli.main(["run", "--queues", "default"]) == 130


@pytest.mark.parametrize("command,line,key", [
    ("status", "DB_PORT=not-a-port", "DB_PORT"),
    ("run", "PDF_PARSER_BACKEND=unknown", "PDF_PARSER_BACKEND"),
    ("run", "ELASTICSEARCH_ADDR=http://localhost:sensitive", "ELASTICSEARCH_ADDR"),
    ("drain", None, "--env-file"),
])
def test_config_errors_exit_two_without_exposing_values(command, line, key, tmp_path, monkeypatch, capsys):
    path = tmp_path / "test.env"
    if line:
        monkeypatch.delenv(key, raising=False)
        path.write_text(line, encoding="utf-8")
    assert cli.main([command, "--env-file", str(path)]) == 2
    err = capsys.readouterr().err
    assert key in err and "sensitive" not in err


def test_configured_env_file_missing_fails_before_connecting(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SHED_RAG_ENV_FILE", str(tmp_path / "missing.env"))
    monkeypatch.setattr(cli, "open_rag_container", Mock(side_effect=AssertionError))
    assert cli.main(["drain", "--queues", "default"]) == 2
    error = capsys.readouterr().err
    assert "SHED_RAG_ENV_FILE" in error and "FileNotFoundError" in error


def test_runtime_error_logs_sqlstate_and_location_without_payload(monkeypatch, caplog):
    async def fail(stop):
        exc = ValueError("sensitive")
        exc.sqlstate = "42703"
        raise ExceptionGroup("private", [exc, RuntimeError("sensitive")])

    _stub_cli(monkeypatch, run=fail)
    assert cli.main(["run", "--queues", "default"]) == 1
    assert "SQLSTATE=42703" in caplog.text and "chunk_schema.sql" in caplog.text
    assert "sensitive" not in caplog.text and "private" not in caplog.text
    assert "RuntimeError" in caplog.text


@pytest.mark.parametrize("use_env_pointer", [False, True])
def test_explicit_env_passes_only_supported_settings_and_restores_them(tmp_path, monkeypatch, use_env_pointer):
    loader = cli._load_env_mapping
    for name in (*cli._PROCESS_SETTINGS, "WORKER_IGNORED", "LOCAL_STORAGE_BASE_DIR", "MINERU_API_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LOCAL_STORAGE_BASE_DIR", "   ")
    monkeypatch.setenv("WEKNORA_LANGUAGE", "fr")
    path = tmp_path / "test.env"
    path.write_text(
        f"MY_AGENT_HOME={tmp_path.as_posix()}\nWEKNORA_LANGUAGE=zh\nWEKNORA_DOCREADER_CALL_TIMEOUT=75\n"
        "GENERATE_QUESTIONS_MAX_TOKENS=1500\nKNOWLEDGE_BASE_PROFILE_MAX_TOKENS=1200\nWORKER_IGNORED=private\n"
        "MINERU_API_TOKEN=test-token\n",
        encoding="utf-8",
    )

    async def run(stop):
        assert os.environ["WEKNORA_LANGUAGE"] == "fr"
        assert os.environ["WEKNORA_DOCREADER_CALL_TIMEOUT"] == "75"
        assert os.environ["GENERATE_QUESTIONS_MAX_TOKENS"] == "1500"
        assert os.environ["KNOWLEDGE_BASE_PROFILE_MAX_TOKENS"] == "1200"
        assert "WORKER_IGNORED" not in os.environ and "MINERU_API_TOKEN" not in os.environ

    factory = _stub_cli(monkeypatch, run=run)
    monkeypatch.setattr(cli, "_load_env_mapping", loader)
    monkeypatch.setenv("SHED_RAG_ENV_FILE", str(path) if use_env_pointer else "ignored-relative-path")
    args = [] if use_env_pointer else ["--env-file", str(path)]
    assert cli.main(["run", *args, "--queues", "default"]) == 0
    assert factory.call_args.kwargs["storage_root"] == tmp_path / "storage"
    assert "MY_AGENT_HOME" not in os.environ and "WEKNORA_DOCREADER_CALL_TIMEOUT" not in os.environ
    assert os.environ["WEKNORA_LANGUAGE"] == "fr"
