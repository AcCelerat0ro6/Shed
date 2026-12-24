"""学术文献 RAG 双存储连接与 PDF 解析引擎环境配置模块。

统一管理 PostgreSQL 元数据库、Elasticsearch 8 检索引擎以及双后端 PDF 解析器
（MinerU 云端 API v4 主力 + 本地 PyMuPDF 离线分支开关）的环境配置与边界校验：
1. **覆盖优先级**：进程环境变量始终高于显式指定、``SHED_RAG_ENV_FILE`` 或自动发现的 ``.env``
   文件，再回退至内置默认值；
2. **密钥脱敏红线**：数据库密码、ES 密码与 MinerU 令牌均标记 ``repr=False``，
   防止日志、调试输出或异常追踪泄漏敏感凭据；
3. **入口强校验**：在 ``__post_init__`` 阶段即严格拦截非法端口号、带凭据/查询参数的 URL、
   不合法 ES 索引名与非正超时配置，确保故障前置暴露。
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from dotenv import dotenv_values

# 允许的 PDF 解析引擎分支类型字面量。
PDFParserBackend = Literal["mineru", "pymupdf"]

_DEFAULT_ES_INDEX = "xwrag_default"
_DEFAULT_MINERU_BASE_URL = "https://mineru.net/api/v4"
_DEFAULT_MINERU_MODEL_VERSION = "vlm"
_DEFAULT_MINERU_POLL_INTERVAL_SEC = 2.0
_DEFAULT_MINERU_TIMEOUT_SEC = 600.0


@dataclass(frozen=True, slots=True, kw_only=True)
class PostgresSettings:
    """PostgreSQL 文献元数据、分块与定位仓储连接配置。"""

    host: str = "localhost"
    port: int = 5432
    user: str = "postgres"
    password: str = field(default="", repr=False)
    database: str = "my_pi_agent"

    def __post_init__(self) -> None:
        if not 1 <= self.port <= 65535:
            raise ValueError("DB_PORT must be between 1 and 65535")
        if not (self.host.strip() and self.user.strip() and self.database.strip()):
            raise ValueError("DB_HOST, DB_USER and DB_NAME must be nonempty")

    @classmethod
    def from_mapping(cls, values: Mapping[str, str]) -> PostgresSettings:
        """从扁平键值映射解析并校验 PostgreSQL 连接参数。"""
        if values.get("DB_DRIVER", "postgres").strip() != "postgres":
            raise ValueError("DB_DRIVER must be postgres")
        try:
            port = int(values.get("DB_PORT", "5432"))
        except ValueError as exc:
            raise ValueError("DB_PORT must be a TCP port number") from exc
        return cls(
            host=values.get("DB_HOST", "localhost"),
            port=port,
            user=values.get("DB_USER", "postgres"),
            password=values.get("DB_PASSWORD", ""),
            database=values.get("DB_NAME", "my_pi_agent"),
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class ElasticsearchSettings:
    """Elasticsearch 8 文献向量与 BM25 混合检索存储连接配置。"""

    addr: str = "http://localhost:9200"
    username: str = ""
    password: str = field(default="", repr=False)
    index: str = _DEFAULT_ES_INDEX

    def __post_init__(self) -> None:
        _validate_base_url("ELASTICSEARCH_ADDR", self.addr)
        if self.password and not self.username:
            raise ValueError("ELASTICSEARCH_PASSWORD requires ELASTICSEARCH_USERNAME")
        if (not self.index or self.index != self.index.lower() or self.index in (".", "..")
                or self.index[0] in "-_+" or len(self.index.encode()) > 255
                or re.search(r'[\\/*?"<>|\s,#:]', self.index)):
            raise ValueError("ELASTICSEARCH_INDEX must name one valid lowercase index")


@dataclass(frozen=True, slots=True, kw_only=True)
class MinerUSettings:
    """MinerU 云端解析 API v4 连接与轮询超时配置（``api_token`` 已做脱敏保护）。"""

    api_token: str = field(default="", repr=False)
    base_url: str = _DEFAULT_MINERU_BASE_URL
    model_version: str = _DEFAULT_MINERU_MODEL_VERSION
    language: str = ""
    poll_interval_sec: float = _DEFAULT_MINERU_POLL_INTERVAL_SEC
    timeout_sec: float = _DEFAULT_MINERU_TIMEOUT_SEC

    def __post_init__(self) -> None:
        normalized_url = self.base_url.strip().rstrip("/")
        _validate_base_url("MINERU_API_BASE_URL", normalized_url)
        object.__setattr__(self, "base_url", normalized_url)
        if not self.model_version.strip():
            raise ValueError("MINERU_MODEL_VERSION must be nonempty")
        if self.poll_interval_sec <= 0:
            raise ValueError("MINERU_POLL_INTERVAL_SEC must be positive")
        if self.timeout_sec <= 0:
            raise ValueError("MINERU_TIMEOUT_SEC must be positive")


@dataclass(frozen=True, slots=True, kw_only=True)
class PDFParserSettings:
    """PDF 解析引擎分支开关（默认 ``mineru``）及云端 MinerU 后端详细配置。"""

    backend: PDFParserBackend = "mineru"
    mineru: MinerUSettings = field(default_factory=MinerUSettings)

    @classmethod
    def from_env(
        cls,
        environ: Mapping[str, str] | None = None,
        *,
        env_file: str | Path | None = None,
        auto_discover: bool = True,
    ) -> PDFParserSettings:
        """从进程环境变量与 ``.env`` 文件加载 PDF 解析配置（环境变量优先级最高）。"""
        values = _load_env_mapping(environ, env_file=env_file, auto_discover=auto_discover)
        return cls.from_mapping(values)

    @classmethod
    def from_mapping(cls, values: Mapping[str, str]) -> PDFParserSettings:
        """从扁平键值映射解析并校验 ``PDFParserSettings`` 与内嵌 ``MinerUSettings``。"""
        backend = (values.get("PDF_PARSER_BACKEND") or "mineru").strip().lower()
        if backend not in ("mineru", "pymupdf"):
            raise ValueError("PDF_PARSER_BACKEND must be 'mineru' or 'pymupdf'")
        try:
            poll_interval = float(values.get("MINERU_POLL_INTERVAL_SEC") or _DEFAULT_MINERU_POLL_INTERVAL_SEC)
        except ValueError as exc:
            raise ValueError("MINERU_POLL_INTERVAL_SEC must be a number") from exc
        try:
            timeout = float(values.get("MINERU_TIMEOUT_SEC") or _DEFAULT_MINERU_TIMEOUT_SEC)
        except ValueError as exc:
            raise ValueError("MINERU_TIMEOUT_SEC must be a number") from exc
        return cls(
            backend=backend,  # type: ignore[arg-type]
            mineru=MinerUSettings(
                api_token=(values.get("MINERU_API_TOKEN") or "").strip(),
                base_url=(values.get("MINERU_API_BASE_URL") or _DEFAULT_MINERU_BASE_URL).strip(),
                model_version=(values.get("MINERU_MODEL_VERSION") or _DEFAULT_MINERU_MODEL_VERSION).strip(),
                language=(values.get("MINERU_LANGUAGE") or "").strip(),
                poll_interval_sec=poll_interval,
                timeout_sec=timeout,
            ),
        )

    def __post_init__(self) -> None:
        normalized = self.backend.strip().lower()
        if normalized not in ("mineru", "pymupdf"):
            raise ValueError("PDF_PARSER_BACKEND must be 'mineru' or 'pymupdf'")
        object.__setattr__(self, "backend", normalized)


@dataclass(frozen=True, slots=True, kw_only=True)
class RagSettings:
    """RAG 存储与 PDF 解析配置聚合根。"""

    postgres: PostgresSettings = field(default_factory=PostgresSettings)
    elasticsearch: ElasticsearchSettings = field(default_factory=ElasticsearchSettings)
    pdf_parser: PDFParserSettings = field(default_factory=PDFParserSettings)

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None, *, env_file: Path | None = None) -> RagSettings:
        """从环境变量与可选显式 ``env_file`` 加载并校验完整 ``RagSettings``。"""
        values = _load_env_mapping(environ, env_file=env_file, auto_discover=True)
        postgres = PostgresSettings.from_mapping(values)
        if values.get("RETRIEVE_DRIVER", "elasticsearch_v8").strip() != "elasticsearch_v8":
            raise ValueError("RETRIEVE_DRIVER must be elasticsearch_v8")
        return cls(
            postgres=postgres,
            elasticsearch=ElasticsearchSettings(
                addr=values.get("ELASTICSEARCH_ADDR", "http://localhost:9200"),
                username=values.get("ELASTICSEARCH_USERNAME", ""),
                password=values.get("ELASTICSEARCH_PASSWORD", ""),
                index=values.get("ELASTICSEARCH_INDEX") or _DEFAULT_ES_INDEX,
            ),
            pdf_parser=PDFParserSettings.from_mapping(values),
        )


def discover_dotenv_file(start_dirs: tuple[Path, ...] | None = None) -> Path | None:
    """从当前工作目录与源码目录向上逐级查找首个存在的 ``.env`` 文件，未找到时返回 ``None``。"""
    roots = start_dirs if start_dirs is not None else (Path.cwd(), Path(__file__).resolve().parent)
    seen: set[Path] = set()
    for origin in roots:
        current = origin.resolve()
        for directory in (current, *current.parents):
            if directory in seen:
                continue
            seen.add(directory)
            candidate = directory / ".env"
            if candidate.is_file():
                return candidate
    return None


def configured_env_file() -> Path | None:
    """读取宿主通过 ``SHED_RAG_ENV_FILE`` 指定的可信绝对路径，避免相对路径随工作目录漂移。"""
    value = os.environ.get("SHED_RAG_ENV_FILE", "").strip()
    if not value:
        return None
    path = Path(value)
    if not path.is_absolute():
        raise ValueError("SHED_RAG_ENV_FILE must be an absolute path")
    return path


def _load_env_mapping(
    environ: Mapping[str, str] | None = None,
    *,
    env_file: str | Path | None = None,
    auto_discover: bool = False,
) -> dict[str, str]:
    """合并 dotenv 文件键值与进程环境变量（关闭变量插值以保留密码字面量，环境变量优先级更高）。"""
    values: dict[str, str] = {}
    if env_file is None and auto_discover and environ is None:
        env_file = configured_env_file() or discover_dotenv_file()
    if env_file is not None:
        with Path(env_file).open(encoding="utf-8") as stream:
            values.update({k: v for k, v in dotenv_values(stream=stream, interpolate=False).items() if v is not None})
    values.update(os.environ if environ is None else environ)
    return values


def _validate_base_url(name: str, value: str) -> None:
    """校验基础端点为不含内嵌凭据、查询参数与锚点的合法 HTTP(S) URL。"""
    try:
        url = urlsplit(value)
        if (url.scheme in ("http", "https") and url.hostname and url.username is None
                and not url.query and not url.fragment and url.port != 0):
            return
    except ValueError:
        pass
    raise ValueError(f"{name} must be an HTTP(S) base URL without credentials, query or fragment")
