"""独立文献队列宿主。python -m shed_agent.rag_worker --help"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import signal
import sys
from collections.abc import Mapping, Sequence
from contextlib import AsyncExitStack
from dataclasses import replace
from functools import partial
from pathlib import Path

import httpx

from shed_llm import LLM, Config

from .paths import local_storage_root
from .RAG.container import RagContainer, open_postgres, open_rag_container
from .RAG.indexing.chunk_tasks import IMAGE_QUEUE, PostgresTaskQueue
from .RAG.indexing.document_tasks import DOCUMENT_QUEUE
from .RAG.multimodal.image_models import BailianCaptioner, SiliconFlowOCRer
from .RAG.post_process.post_process_models import QUESTION, ROUTES, SUMMARY, ShedPostProcessModels
from .RAG.retrieval.bailian import BailianEmbedder
from .RAG.settings import PDFParserSettings, PostgresSettings, RagSettings, _load_env_mapping, configured_env_file
from .RAG.worker import DEFAULT_CONCURRENCY, RagWorker, WorkerOptions, check_schema, read_status
from .RAG.worker.pool import Consumer

logger = logging.getLogger(__name__)

# 仅 CLI 在运行期间补齐仍通过 os.getenv 读取的设置，嵌入 API 不修改宿主环境。
_PROCESS_SETTINGS = (
    "MY_AGENT_HOME", "WEKNORA_LANGUAGE", "WEKNORA_DOCREADER_CALL_TIMEOUT",
    "WEKNORA_DOCUMENT_PROCESS_TIMEOUT", "GENERATE_QUESTIONS_MAX_TOKENS",
    "KNOWLEDGE_BASE_PROFILE_MAX_TOKENS", "MAX_FILE_SIZE_MB",
)


class WorkerConfigError(ValueError):
    """可直接向操作员展示的配置错误。"""


def _limited_container(container: RagContainer, options: WorkerOptions) -> RagContainer:
    # 只复制适配器，所有服务仍共用原容器的 HTTP 客户端和数据库连接池。
    models = container.bailian
    if models and isinstance(models.embedder, BailianEmbedder):
        embedder = replace(models.embedder, limiter=asyncio.Semaphore(options.embedding_limit))
        models = replace(models, embedder=embedder)
    pipeline = container.image_pipeline
    if pipeline and IMAGE_QUEUE in options.concurrency:
        if isinstance(pipeline.captioner, BailianCaptioner):
            captioner = replace(pipeline.captioner, limiter=asyncio.Semaphore(options.caption_limit))
            pipeline = replace(pipeline, captioner=captioner)
        if isinstance(pipeline.ocrer, SiliconFlowOCRer):
            ocrer = replace(pipeline.ocrer, limiter=asyncio.Semaphore(options.ocr_limit))
            pipeline = replace(pipeline, ocrer=ocrer)
    return replace(container, bailian=models, image_pipeline=pipeline)


def _validate_models(options: WorkerOptions, has_images: bool, has_chats: bool) -> None:
    if IMAGE_QUEUE in options.concurrency and not has_images:
        raise WorkerConfigError("multimodal requires SmartOCR (CAPTION_API_KEY and OCR_API_KEY)")
    if {ROUTES[SUMMARY], ROUTES[QUESTION]} & options.concurrency.keys() and not has_chats:
        raise WorkerConfigError("summary/question require --chat-model ID=provider/model")


def build_rag_worker(
    container: RagContainer, *, chats: Mapping[str, LLM] | None = None,
    storage_root: str | Path | None = None, options: WorkerOptions | None = None,
    pdf_parser: PDFParserSettings | None = None,
) -> RagWorker:
    """借用写容器和对话客户端。调用方在 Worker 结束后关闭资源。"""
    options = options or WorkerOptions()
    pipeline = container.image_pipeline
    _validate_models(options, pipeline is not None, bool(chats))
    if IMAGE_QUEUE in options.concurrency and pipeline is not None:
        if isinstance(pipeline.captioner, BailianCaptioner) and not pipeline.captioner.settings.caption_api_key:
            raise WorkerConfigError("multimodal requires CAPTION_API_KEY for BailianCaptioner")
        if isinstance(pipeline.ocrer, SiliconFlowOCRer) and not pipeline.ocrer.settings.ocr_api_key:
            raise WorkerConfigError("multimodal requires OCR_API_KEY for SiliconFlowOCRer")
    container = _limited_container(container, options)
    queue = PostgresTaskQueue(container.database)
    root = local_storage_root(storage_root)
    consumers: dict[str, Consumer] = {}
    if DOCUMENT_QUEUE in options.concurrency:
        # 手动装配且未指定 PDF 配置时，也只读取宿主信任的文件，不扫描 Worker 启动目录。
        if pdf_parser is None and container.pdf_parser is None:
            pdf_parser = PDFParserSettings.from_env(env_file=configured_env_file(), auto_discover=False)
        documents = container.create_knowledge_service(
            task_queue=queue, storage_root=root, pdf_parser=pdf_parser,
        )
        consumers[DOCUMENT_QUEUE] = documents.consume_one
    if IMAGE_QUEUE in options.concurrency:
        images = container.create_image_multimodal_service(task_queue=queue, storage_root=root)
        consumers[IMAGE_QUEUE] = images.consume_one
    post_queues = [name for name in options.concurrency if name in ROUTES.values()]
    if post_queues:
        post = container.create_knowledge_post_process_service(
            task_queue=queue,
            models=ShedPostProcessModels(chats=chats or {}, chat_limiter=asyncio.Semaphore(options.chat_limit)),
        )
        for name in post_queues:
            consumers[name] = partial(post.consume_one, queue=name)
    return RagWorker(consumers, options=options, database=container.database)


def _options(args: argparse.Namespace) -> WorkerOptions:
    names = [name.strip() for name in args.queues.split(",")]
    if len(set(names)) != len(names) or set(names) - DEFAULT_CONCURRENCY.keys():
        raise WorkerConfigError("--queues expects distinct names from " + ",".join(DEFAULT_CONCURRENCY))
    counts = {name: DEFAULT_CONCURRENCY[name] for name in names}
    seen = set()
    for spec in args.concurrency:
        name, _, number = spec.partition("=")
        name, number = name.strip(), number.strip()
        if name not in counts or name in seen or not number.isdecimal():
            raise WorkerConfigError("--concurrency expects one QUEUE=N per enabled queue")
        counts[name] = int(number)
        seen.add(name)
    try:
        return WorkerOptions(
            concurrency=counts, poll_seconds=args.poll_seconds, shutdown_seconds=args.shutdown_seconds,
            check_seconds=args.check_seconds, embedding_limit=args.embedding_limit, caption_limit=args.caption_limit,
            ocr_limit=args.ocr_limit, chat_limit=args.chat_limit,
        )
    except ValueError as exc:
        raise WorkerConfigError(str(exc)) from exc


def _chat_configs(specs: Sequence[str], values: Mapping[str, str]) -> dict[str, Config]:
    configs = {}
    for spec in specs:
        name, _, target = spec.partition("=")
        provider, _, model = target.partition("/")
        name, provider, model = name.strip(), provider.strip(), model.strip()
        if (not name or name in configs or not model
                or provider not in {"openai", "deepseek", "anthropic"}):
            raise WorkerConfigError("use unique --chat-model ID=provider/model (openai, deepseek, anthropic)")
        key = provider.upper() + "_API_KEY"
        if not values.get(key, "").strip():
            raise WorkerConfigError(f"missing {key}")
        configs[name] = Config(
            provider=provider, model=model, api_key=values[key].strip(),
            base_url=values.get(provider.upper() + "_BASE_URL", "").strip() or None,
        )
    return configs


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Shed 文献入库后台任务")
    commands = parser.add_subparsers(dest="command", required=True)
    defaults = WorkerOptions()
    for name, help_text in (("run", "持续消费"), ("drain", "处理当前到期任务"), ("status", "只读查看 PostgreSQL 队列")):
        cmd = commands.add_parser(name, help=help_text)
        cmd.add_argument("--env-file", type=Path, help="指定可信配置文件，默认使用 SHED_RAG_ENV_FILE，进程环境优先")
        if name == "status":
            continue
        cmd.add_argument("--storage-root", type=Path)
        cmd.add_argument("--queues", default=",".join(DEFAULT_CONCURRENCY), help="逗号分隔，默认全部队列")
        cmd.add_argument("--chat-model", action="append", default=[], metavar="ID=provider/model")
        for model in ("embedding", "caption", "ocr", "chat"):
            key = model + "_limit"
            cmd.add_argument(f"--{model}-limit", type=int, default=getattr(defaults, key))
        cmd.set_defaults(concurrency=[], poll_seconds=defaults.poll_seconds, check_seconds=defaults.check_seconds,
                         shutdown_seconds=defaults.shutdown_seconds)
        if name == "run":
            cmd.add_argument("--concurrency", action="append", metavar="QUEUE=N")
            cmd.add_argument("--poll-seconds", type=float, help="兜底轮询间隔，默认 5 秒")
            cmd.add_argument("--check-seconds", type=float, help="队列巡检间隔，默认 300 秒")
            cmd.add_argument("--shutdown-seconds", type=float, help="停机宽限期，默认 60 秒")
    return parser.parse_args(argv)


async def _execute(args: argparse.Namespace) -> int:
    try:
        env_file = args.env_file or configured_env_file()
        values = _load_env_mapping(env_file=env_file)
    except (OSError, ValueError) as exc:
        source = "--env-file" if args.env_file is not None else "SHED_RAG_ENV_FILE"
        raise WorkerConfigError(f"cannot read {source} ({type(exc).__name__})") from exc

    # 限定配置异常的捕获范围，避免把运行期 ValueError 误报为配置错误。
    try:
        settings = PostgresSettings.from_mapping(values) if args.command == "status" else RagSettings.from_env(values)
    except ValueError as exc:
        raise WorkerConfigError(str(exc)) from exc

    if isinstance(settings, PostgresSettings):
        async with open_postgres(settings) as database:
            enabled = await check_schema(database)
            print(json.dumps({"notify_trigger": enabled, **await read_status(database)}))
        return 0

    options = _options(args)
    images = settings.image_models
    configs = _chat_configs(args.chat_model, values)
    _validate_models(options, bool(images.caption_api_key and images.ocr_api_key), bool(configs))
    stop = asyncio.Event()
    stopping = False
    loop = asyncio.get_running_loop()
    main_task = asyncio.current_task()

    def handle_signal(_number: int, _frame: object) -> None:
        nonlocal stopping
        if stopping and main_task is not None:
            loop.call_soon_threadsafe(main_task.cancel)
        else:
            stopping = True
            loop.call_soon_threadsafe(stop.set)

    async with AsyncExitStack() as stack:
        if env_file is not None:
            for key in _PROCESS_SETTINGS:
                if key not in os.environ and values.get(key, "").strip():
                    os.environ[key] = values[key].strip()
                    stack.callback(os.environ.pop, key, None)
        root = local_storage_root(args.storage_root or values.get("LOCAL_STORAGE_BASE_DIR", "").strip())
        chats = {}
        for name, config in configs.items():
            chats[name] = LLM(config)
            stack.push_async_callback(chats[name].aclose)
        container = await stack.enter_async_context(open_rag_container(settings))
        await check_schema(container.database)
        worker = build_rag_worker(container, chats=chats, options=options, storage_root=root)
        # 建连和校验期间保留 asyncio.run 的 Ctrl+C 取消行为。
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous = signal.signal(sig, handle_signal)
            stack.callback(signal.signal, sig, previous)
        if args.command == "drain":
            counts = await worker.drain_ready(stop)
            if stopping or stop.is_set():
                print(json.dumps({"claimed": counts, "interrupted": True}))
                return 130
            print(json.dumps({"claimed": counts}))
        else:
            logger.info("Starting RAG worker %s", dict(options.concurrency))
            await worker.run(stop)
            logger.info("RAG worker stopped")
    return 0


def _log_failure(exc: BaseException) -> None:
    """只记录错误分类、协议状态和源代码位置，不记录原始异常文本、SQL 或请求。"""
    if isinstance(exc, BaseExceptionGroup):
        for child in exc.exceptions:
            _log_failure(child)
        return
    details = [type(exc).__name__]
    state = getattr(exc, "sqlstate", None)
    if isinstance(state, str) and re.fullmatch(r"[A-Z0-9]{5}", state):
        details.append(f"SQLSTATE={state}")
        if state in {"42P01", "42703"}:
            details.append("check search_path and apply chunk_schema.sql")
        elif state in {"28000", "28P01"}:
            details.append("check PostgreSQL authentication")
    elif isinstance(exc, httpx.HTTPStatusError):
        details.append(f"HTTP={exc.response.status_code}")
    elif isinstance(exc, OSError) and exc.errno is not None:
        details.append(f"errno={exc.errno}")
    tb = exc.__traceback__
    while tb is not None:
        code = tb.tb_frame.f_code
        if tb.tb_next is None or tb.tb_frame.f_globals.get("__name__", "").startswith("shed_agent."):
            details.append(f"{Path(code.co_filename).name}:{tb.tb_lineno} in {code.co_name}")
        tb = tb.tb_next
    logger.error("RAG worker failed (%s)", ", ".join(details))


def main(argv: Sequence[str] | None = None) -> int:
    args = _arguments(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        return asyncio.run(_execute(args))
    except WorkerConfigError as exc:
        print(f"Worker configuration error: {exc}", file=sys.stderr)
        return 2
    except (KeyboardInterrupt, asyncio.CancelledError):
        return 130
    except Exception as exc:
        _log_failure(exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
