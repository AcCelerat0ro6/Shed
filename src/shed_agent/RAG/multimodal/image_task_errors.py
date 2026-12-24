"""图片多模态请求故障分类与脱敏归档摘要模块。

本模块供 ``ImageMultimodalService`` 与任务队列在失败归档或日志告警时调用，解决两大生产痛点：
1. **永久性故障快速短路**（``is_permanent_vlm_failure``）：沿完整异常因果链识别 HTTP 4xx
   客户端配置/鉴权错误（排除 408/429）与连接建立/代理/写入错误，直接归档避免无效重试烧额；
   而对 HTTP 5xx、429 限流及慢速 VLM 常见的 ``ReadTimeout`` 保留队列退避重试机会；
2. **安全可入库错误摘要**（``image_failure_summary``）：保留最多 6 层因果链与 ``ExceptionGroup``
   结构，截断至 512 字符，并严格剥离 HTTP 响应正文、Pydantic 原始输入与 API Key / Bearer Token。
"""

from __future__ import annotations

import re
from collections.abc import Iterator

import httpx
from pydantic import ValidationError

from ..ingest.knowledge_process import _safe_message


# ---------------------------------------------------------------------------
# 1. 公开故障分类与脱敏摘要入口
# ---------------------------------------------------------------------------
def is_permanent_vlm_failure(error: BaseException) -> bool:
    """判定视觉模型异常是否属于不可通过重投恢复的永久性故障。

    - 4xx 客户端错误（不含 408 超时与 429 限流）及建连/代理/写请求故障返回 ``True``（立即归档）；
    - ``ReadTimeout``、5xx 服务端错误与限流返回 ``False``（允许队列继续退避重试）。
    """
    for exc in _chain(error):
        if (status := _status_code(exc)) is not None:
            return 400 <= status < 500 and status not in (408, 429)
        # httpx 无法用 ReadTimeout 区分首字节等待和响应中断，慢速 VLM 两者均保留重试。
        if isinstance(exc, httpx.ReadTimeout):
            return False
        if isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout, httpx.ProxyError, httpx.WriteError, httpx.WriteTimeout)):
            return True
    return False


def image_failure_summary(error: BaseException) -> str:
    """生成适合写入 ``rag_tasks.failure`` 与运维日志的脱敏短摘要（上限 512 字符）。

    完整保留因果链与分组异常层次，同时省略 HTTP 响应正文、校验输入值及各类密钥令牌。
    """
    def describe(exc: BaseException, depth: int) -> str:
        parts = []
        for item in _chain(exc):
            name = type(item).__name__
            if isinstance(item, BaseExceptionGroup):
                children = [describe(e, depth + 1) for e in item.exceptions[:4]] if depth < 3 else ["…"]
                parts.append(f"{name} [{', '.join(children)}]")
                break
            if (status := _status_code(item)) is not None:
                parts.append(f"{name} HTTP {status}")
                break
            if isinstance(item, ValidationError):
                fields = item.errors(include_input=False, include_url=False, include_context=False)
                parts.append(f"{name} {fields[0]['type']}" if fields else name)
                break
            raw = str(item).splitlines()
            message = _SECRET.sub("[redacted]", _safe_message(raw[0], {}))[:120] if raw else ""
            parts.append(f"{name}({message})" if message else name)
            if len(parts) == 6:
                break
        return " <- ".join(parts)

    return describe(error, 0)[:512]


# ---------------------------------------------------------------------------
# 2. 内部异常链遍历、HTTP 状态码提取与凭据脱敏正则
# ---------------------------------------------------------------------------
def _chain(error: BaseException) -> Iterator[BaseException]:
    """按 ``__cause__`` / 未抑制的 ``__context__`` 无环遍历异常因果链。"""
    seen: set[int] = set()
    exc: BaseException | None = error
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        yield exc
        exc = exc.__cause__ or (None if exc.__suppress_context__ else exc.__context__)


def _status_code(exc: BaseException) -> int | None:
    """无 SDK 依赖地从常见 HTTP/模型异常对象或 Antigravity 错误消息中提取有效 HTTP 状态码。"""
    # OpenAI / Anthropic 的 APIStatusError 直接携带 status_code，无需导入 SDK。
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "response", None), "status_code", None)
    if isinstance(status, int) and 100 <= status <= 599:
        return status
    if isinstance(exc, RuntimeError) and (match := _ANTIGRAVITY_STATUS.match(str(exc))):
        return int(match[1])
    return None


_ANTIGRAVITY_STATUS = re.compile(r"^Antigravity request failed \((\d{3})\):")
# 有明确字段名时隐藏整段值。独立凭据只匹配令牌本身，保留后面的诊断信息。
_SECRET = re.compile(
    r"""\b(?:authorization|api[-_ ]?key|access_token|refresh_token|password|secret|token)["']?\s*[:=][^\r\n]*"""
    r"|(?<![A-Za-z0-9_-])(?:bearer[ \t]+[^\s,;]+|basic[ \t]+[A-Za-z0-9+/=]{12,}|(?:sk|pk)-[^\s,;]+)",
    re.IGNORECASE,
)
