"""学术文献 RAG 双存储连接、PDF 解析引擎与图文多模态模型环境配置模块。

统一管理 PostgreSQL 元数据库、Elasticsearch 8 检索引擎、双后端 PDF 解析器
（MinerU 云端 API v4 主力 + 本地 PyMuPDF 离线分支开关）、阿里云百炼图文向量/重排模型以及
SmartOCR 图注/OCR 双路云端模型的环境配置与边界校验：
1. **覆盖优先级**：进程环境变量始终高于显式指定、``SHED_RAG_ENV_FILE`` 或自动发现的 ``.env``
   文件，再回退至内置默认值；
2. **密钥脱敏红线**：数据库密码、ES 密码、MinerU 令牌、百炼两路密钥与 SmartOCR 两路密钥均标记
   ``repr=False``，防止日志、调试输出或异常追踪泄漏敏感凭据；
3. **入口强校验**：在 ``__post_init__`` 阶段即严格拦截非法端口号、带凭据/查询参数的 URL、
   非北京地域 DashScope 端点、非法向量维度、不合法 ES 索引名与非正/非有限超时配置，故障前置暴露。
"""

from __future__ import annotations

import math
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

# ---------------------------------------------------------------------------
# 1. 内置默认端点、模型标识与合法维度常量（供下方配置类默认值引用）
# ---------------------------------------------------------------------------
_DEFAULT_ES_INDEX = "xwrag_default"
_DEFAULT_MINERU_BASE_URL = "https://mineru.net/api/v4"
_DEFAULT_MINERU_MODEL_VERSION = "vlm"
_DEFAULT_MINERU_POLL_INTERVAL_SEC = 2.0
_DEFAULT_MINERU_TIMEOUT_SEC = 600.0
_BAILIAN_BASE_URL = "https://dashscope.aliyuncs.com/api/v1"
_EMBEDDING_MODEL = "qwen3-vl-embedding"
_RERANK_MODEL = "qwen3-vl-rerank"
_EMBEDDING_DIMENSIONS = (256, 512, 768, 1024, 1536, 2048, 2560)
_CAPTION_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
_CAPTION_MODEL = "qwen4-35b-a3b"
_OCR_BASE_URL = "https://api.siliconflow.cn/v1"
_OCR_MODEL = "PaddlePaddle/PaddleOCR-VL-1.5"


# ---------------------------------------------------------------------------
# 2. 分域不可变配置类（PostgreSQL / ES / PDF 解析 / 百炼 / SmartOCR / 聚合根）
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True, kw_only=True)
class PostgresSettings:
    """PostgreSQL 文献元数据、分块与任务队列连接配置。"""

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
            host=values.get("DB_HOST", "localhost"), port=port, user=values.get("DB_USER", "postgres"),
            password=values.get("DB_PASSWORD", ""), database=values.get("DB_NAME", "my_pi_agent"),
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
class BailianSettings:
    """阿里云百炼北京地域原生 DashScope 图文向量与重排配置（两路凭据独立，可按需单配）。"""

    base_url: str = _BAILIAN_BASE_URL
    embedding_model: str = _EMBEDDING_MODEL
    embedding_dimensions: int = 1024
    embedding_api_key: str = field(default="", repr=False)
    rerank_model: str = _RERANK_MODEL
    rerank_api_key: str = field(default="", repr=False)
    timeout_sec: float = 30.0

    def __post_init__(self) -> None:
        url = self.base_url.strip().rstrip("/")
        if url != _BAILIAN_BASE_URL and not re.fullmatch(
            r"https://[a-z0-9-]+\.cn-beijing\.maas\.aliyuncs\.com/api/v1", url,
        ):
            raise ValueError("BAILIAN_BASE_URL must be a Beijing DashScope HTTPS /api/v1 endpoint")
        object.__setattr__(self, "base_url", url)
        if self.embedding_model != _EMBEDDING_MODEL or self.rerank_model != _RERANK_MODEL:
            raise ValueError(f"expected EMBEDDING_MODEL={_EMBEDDING_MODEL} and RERANK_MODEL={_RERANK_MODEL}")
        if type(self.embedding_dimensions) is not int or self.embedding_dimensions not in _EMBEDDING_DIMENSIONS:
            raise ValueError(f"EMBEDDING_DIMENSIONS must be one of {_EMBEDDING_DIMENSIONS}")
        if not math.isfinite(self.timeout_sec) or self.timeout_sec <= 0:
            raise ValueError("BAILIAN_TIMEOUT_SEC must be positive and finite")
        for name in ("embedding_api_key", "rerank_api_key"):
            object.__setattr__(self, name, _api_key(name, getattr(self, name)))

    @classmethod
    def from_env(
        cls, environ: Mapping[str, str] | None = None, *, env_file: str | Path | None = None,
    ) -> BailianSettings:
        """从进程环境变量与 ``.env`` 文件加载并校验百炼图文模型配置。"""
        values = _load_env_mapping(environ, env_file=env_file, auto_discover=True)
        return cls.from_mapping(values)

    @classmethod
    def from_mapping(cls, values: Mapping[str, str]) -> BailianSettings:
        """从扁平键值映射解析百炼多模态向量维度、超时与两路独立 API Key。"""
        try:
            dimension = int(values.get("EMBEDDING_DIMENSIONS") or 1024)
        except ValueError:
            raise ValueError("EMBEDDING_DIMENSIONS must be an integer") from None
        try:
            timeout = float(values.get("BAILIAN_TIMEOUT_SEC") or 30)
        except ValueError:
            raise ValueError("BAILIAN_TIMEOUT_SEC must be a number") from None
        return cls(
            base_url=values.get("BAILIAN_BASE_URL") or _BAILIAN_BASE_URL,
            embedding_model=(values.get("EMBEDDING_MODEL") or _EMBEDDING_MODEL).strip(),
            embedding_dimensions=dimension,
            embedding_api_key=values.get("EMBEDDING_API_KEY", ""),
            rerank_model=(values.get("RERANK_MODEL") or _RERANK_MODEL).strip(),
            rerank_api_key=values.get("RERANK_API_KEY", ""),
            timeout_sec=timeout,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class ImageModelSettings:
    """SmartOCR 双路 OpenAI 兼容视觉接口配置（百炼图注 + 硅基流动 OCR，凭据严格分流）。"""

    caption_base_url: str = _CAPTION_BASE_URL
    caption_model: str = _CAPTION_MODEL
    caption_api_key: str = field(default="", repr=False)
    ocr_base_url: str = _OCR_BASE_URL
    ocr_model: str = _OCR_MODEL
    ocr_api_key: str = field(default="", repr=False)
    timeout_sec: float = 90.0

    def __post_init__(self) -> None:
        caption = self.caption_base_url.strip().rstrip("/")
        if caption != _CAPTION_BASE_URL and not re.fullmatch(
            r"https://[a-z0-9-]+\.cn-beijing\.maas\.aliyuncs\.com/compatible-mode/v1", caption,
        ):
            raise ValueError("CAPTION_BASE_URL must be a Beijing DashScope HTTPS /compatible-mode/v1 endpoint")
        if self.ocr_base_url.strip().rstrip("/") != _OCR_BASE_URL:
            raise ValueError(f"OCR_BASE_URL must be {_OCR_BASE_URL}")
        object.__setattr__(self, "caption_base_url", caption)
        object.__setattr__(self, "ocr_base_url", _OCR_BASE_URL)
        if self.caption_model != _CAPTION_MODEL or self.ocr_model != _OCR_MODEL:
            raise ValueError(f"expected CAPTION_MODEL={_CAPTION_MODEL} and OCR_MODEL={_OCR_MODEL}")
        if not math.isfinite(self.timeout_sec) or self.timeout_sec <= 0:
            raise ValueError("IMAGE_MODEL_TIMEOUT_SEC must be positive and finite")
        for name in ("caption_api_key", "ocr_api_key"):
            object.__setattr__(self, name, _api_key(name, getattr(self, name)))

    @classmethod
    def from_env(
        cls, environ: Mapping[str, str] | None = None, *, env_file: str | Path | None = None,
    ) -> ImageModelSettings:
        """从进程环境变量与 ``.env`` 文件加载并校验 SmartOCR 双路视觉模型配置。"""
        return cls.from_mapping(_load_env_mapping(environ, env_file=env_file, auto_discover=True))

    @classmethod
    def from_mapping(cls, values: Mapping[str, str]) -> ImageModelSettings:
        """从扁平键值映射解析 SmartOCR 图注模型与 OCR 模型的端点、模型名与密钥。"""
        try:
            timeout = float(values.get("IMAGE_MODEL_TIMEOUT_SEC") or 90)
        except ValueError:
            raise ValueError("IMAGE_MODEL_TIMEOUT_SEC must be a number") from None
        return cls(
            caption_base_url=values.get("CAPTION_BASE_URL") or _CAPTION_BASE_URL,
            caption_model=(values.get("CAPTION_MODEL") or _CAPTION_MODEL).strip(),
            caption_api_key=values.get("CAPTION_API_KEY", ""),
            ocr_base_url=values.get("OCR_BASE_URL") or _OCR_BASE_URL,
            ocr_model=(values.get("OCR_MODEL") or _OCR_MODEL).strip(),
            ocr_api_key=values.get("OCR_API_KEY", ""),
            timeout_sec=timeout,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class RagSettings:
    """RAG 全栈配置聚合根：统一封装双存储、PDF 解析、百炼图文检索与 SmartOCR 模型配置。"""

    postgres: PostgresSettings = field(default_factory=PostgresSettings)
    elasticsearch: ElasticsearchSettings = field(default_factory=ElasticsearchSettings)
    pdf_parser: PDFParserSettings = field(default_factory=PDFParserSettings)
    bailian: BailianSettings = field(default_factory=BailianSettings)
    image_models: ImageModelSettings = field(default_factory=ImageModelSettings)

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
                username=values.get("ELASTICSEARCH_USERNAME", ""), password=values.get("ELASTICSEARCH_PASSWORD", ""),
                index=values.get("ELASTICSEARCH_INDEX") or _DEFAULT_ES_INDEX,
            ),
            pdf_parser=PDFParserSettings.from_mapping(values),
            bailian=BailianSettings.from_mapping(values),
            image_models=ImageModelSettings.from_mapping(values),
        )


# ---------------------------------------------------------------------------
# 3. 公开配置文件发现工具与内部校验/合并辅助
# ---------------------------------------------------------------------------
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
    # 显式传入 environ 的调用方（如只读检索宿主）自行决定信任哪个文件。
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
        # urllib 的端口和主机名异常可能包含输入原文。
        pass
    raise ValueError(f"{name} must be an HTTP(S) base URL without credentials, query or fragment")


def _api_key(name: str, value: str) -> str:
    """剥离首尾空白并限制 API Key 仅含可见 ASCII 字符，防止换行或控制字符污染 HTTP 鉴权头。"""
    key = value.strip()
    if key and not re.fullmatch(r"[!-~]+", key):
        raise ValueError(f"invalid characters in {name.upper()}")
    return key
