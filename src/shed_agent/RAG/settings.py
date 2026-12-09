"""RAG 存储连接设置。进程环境覆盖显式指定的 dotenv 文件。"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from dotenv import dotenv_values

_DEFAULT_ES_INDEX = "xwrag_default"
_DEFAULT_MINERU_BASE_URL = "https://mineru.net/api/v4"
_DEFAULT_MINERU_MODEL_VERSION = "vlm"
_DEFAULT_MINERU_POLL_INTERVAL_SEC = 2.0
_DEFAULT_MINERU_TIMEOUT_SEC = 600.0
PDFParserBackend = Literal["mineru", "pymupdf"]


def discover_dotenv_file(start_dirs: tuple[Path, ...] | None = None) -> Path | None:
    """从工作目录与源码树向上查找首个 `.env` 文件，未找到时返回 None。"""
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


def _load_env_mapping(
    environ: Mapping[str, str] | None = None,
    *,
    env_file: str | Path | None = None,
    auto_discover: bool = False,
) -> dict[str, str]:
    """合并 dotenv 文件与进程环境变量，环境变量优先级始终高于 dotenv 文件。"""
    values: dict[str, str] = {}
    resolved_file: Path | None = None
    if env_file is not None:
        resolved_file = Path(env_file)
        with resolved_file.open(encoding="utf-8") as stream:
            values.update({k: v for k, v in dotenv_values(stream=stream, interpolate=False).items() if v is not None})
    elif auto_discover and environ is None:
        resolved_file = discover_dotenv_file()
        if resolved_file is not None:
            with resolved_file.open(encoding="utf-8") as stream:
                values.update({k: v for k, v in dotenv_values(stream=stream, interpolate=False).items() if v is not None})
    values.update(os.environ if environ is None else environ)
    return values


@dataclass(frozen=True, slots=True, kw_only=True)
class PostgresSettings:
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


@dataclass(frozen=True, slots=True, kw_only=True)
class ElasticsearchSettings:
    addr: str = "http://localhost:9200"
    username: str = ""
    password: str = field(default="", repr=False)
    index: str = _DEFAULT_ES_INDEX

    def __post_init__(self) -> None:
        url = urlsplit(self.addr)
        if (url.scheme not in ("http", "https") or not url.hostname or url.username is not None
                or url.query or url.fragment or url.port == 0):
            raise ValueError("ELASTICSEARCH_ADDR must be an HTTP(S) base URL without credentials, query or fragment")
        if self.password and not self.username:
            raise ValueError("ELASTICSEARCH_PASSWORD requires ELASTICSEARCH_USERNAME")
        if (not self.index or self.index != self.index.lower() or self.index in (".", "..")
                or self.index[0] in "-_+" or len(self.index.encode()) > 255
                or re.search(r'[\\/*?"<>|\s,#:]', self.index)):
            raise ValueError("ELASTICSEARCH_INDEX must name one valid lowercase index")


@dataclass(frozen=True, slots=True, kw_only=True)
class MinerUSettings:
    """MinerU 云端解析 API v4 配置。"""

    api_token: str = field(default="", repr=False)
    base_url: str = _DEFAULT_MINERU_BASE_URL
    model_version: str = _DEFAULT_MINERU_MODEL_VERSION
    language: str = ""
    poll_interval_sec: float = _DEFAULT_MINERU_POLL_INTERVAL_SEC
    timeout_sec: float = _DEFAULT_MINERU_TIMEOUT_SEC

    def __post_init__(self) -> None:
        normalized_url = self.base_url.strip().rstrip("/")
        url = urlsplit(normalized_url)
        if (url.scheme not in ("http", "https") or not url.hostname or url.username is not None
                or url.query or url.fragment or url.port == 0):
            raise ValueError("MINERU_API_BASE_URL must be an HTTP(S) base URL without credentials, query or fragment")
        object.__setattr__(self, "base_url", normalized_url)
        if not self.model_version.strip():
            raise ValueError("MINERU_MODEL_VERSION must be nonempty")
        if self.poll_interval_sec <= 0:
            raise ValueError("MINERU_POLL_INTERVAL_SEC must be positive")
        if self.timeout_sec <= 0:
            raise ValueError("MINERU_TIMEOUT_SEC must be positive")


@dataclass(frozen=True, slots=True, kw_only=True)
class PDFParserSettings:
    """PDF 解析引擎分支开关与 MinerU 后端配置。"""

    backend: PDFParserBackend = "mineru"
    mineru: MinerUSettings = field(default_factory=MinerUSettings)

    def __post_init__(self) -> None:
        normalized = self.backend.strip().lower()
        if normalized not in ("mineru", "pymupdf"):
            raise ValueError("PDF_PARSER_BACKEND must be 'mineru' or 'pymupdf'")
        object.__setattr__(self, "backend", normalized)

    @classmethod
    def from_mapping(cls, values: Mapping[str, str]) -> PDFParserSettings:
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

    @classmethod
    def from_env(
        cls,
        environ: Mapping[str, str] | None = None,
        *,
        env_file: str | Path | None = None,
        auto_discover: bool = True,
    ) -> PDFParserSettings:
        """从环境变量与 `.env` 文件加载 PDF 解析配置（进程环境变量优先级最高）。"""
        values = _load_env_mapping(environ, env_file=env_file, auto_discover=auto_discover)
        return cls.from_mapping(values)


@dataclass(frozen=True, slots=True, kw_only=True)
class RagSettings:
    postgres: PostgresSettings = field(default_factory=PostgresSettings)
    elasticsearch: ElasticsearchSettings = field(default_factory=ElasticsearchSettings)
    pdf_parser: PDFParserSettings = field(default_factory=PDFParserSettings)

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None, *, env_file: Path | None = None) -> RagSettings:
        values = _load_env_mapping(environ, env_file=env_file, auto_discover=False)
        if values.get("DB_DRIVER", "postgres").strip() != "postgres":
            raise ValueError("DB_DRIVER must be postgres")
        if values.get("RETRIEVE_DRIVER", "elasticsearch_v8").strip() != "elasticsearch_v8":
            raise ValueError("RETRIEVE_DRIVER must be elasticsearch_v8")
        try:
            port = int(values.get("DB_PORT", "5432"))
        except ValueError as exc:
            raise ValueError("DB_PORT must be a TCP port number") from exc
        return cls(
            postgres=PostgresSettings(
                host=values.get("DB_HOST", "localhost"), port=port, user=values.get("DB_USER", "postgres"),
                password=values.get("DB_PASSWORD", ""), database=values.get("DB_NAME", "my_pi_agent"),
            ),
            elasticsearch=ElasticsearchSettings(
                addr=values.get("ELASTICSEARCH_ADDR", "http://localhost:9200"),
                username=values.get("ELASTICSEARCH_USERNAME", ""), password=values.get("ELASTICSEARCH_PASSWORD", ""),
                index=values.get("ELASTICSEARCH_INDEX") or _DEFAULT_ES_INDEX,
            ),
            pdf_parser=PDFParserSettings.from_mapping(values),
        )
