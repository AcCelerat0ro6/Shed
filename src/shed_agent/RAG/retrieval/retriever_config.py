"""文献库检索超参配置及其数据库 JSON 序列化协议。

本模块管理知识库/租户级别的默认检索参数，包括向量召回深度、向量/关键词过滤阈值、
重排参数以及倒数排名融合（RRF）平滑常数与通道权重，并提供与数据库 JSON 列兼容的
双向编解码（``value`` / ``scan``）。
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field, fields

# ---------------------------------------------------------------------------
# 检索默认超参与安全上限常量
# ---------------------------------------------------------------------------

DEFAULT_RETRIEVAL_TOP_K = 50  # 默认初始召回深度，同时用作混合检索候选池的下限。
DEFAULT_RERANK_THRESHOLD = 0.2  # 未显式配置重排阈值时的默认相关性过滤下限。
MAX_REQUESTED_RESULTS = 200  # 单次公开检索请求数及请求级 rerank.top_k 的硬性上限。


# ---------------------------------------------------------------------------
# 核心检索配置模型
# ---------------------------------------------------------------------------


@dataclass(slots=True, kw_only=True)
class RetrievalConfig:
    """租户/文献库级检索参数配置。

    字段本身保存未经填充的原始配置值（允许 0 或空串代表“未显式设置”），
    所有运行时决策均通过 ``get_effective_*`` 系列方法按缺省策略读取生效值。
    """

    embedding_top_k: int = 0  # 向量通道初始召回的分块数量。
    vector_threshold: float = 0.0  # 向量余弦相似度最低阈值。
    keyword_threshold: float = 0.0  # 关键词匹配得分最低阈值。
    rerank_top_k: int = 0  # 重排后保留的证据条数上限。
    rerank_threshold: float = 0.0  # 重排模型相关性得分过滤阈值。
    rerank_model_id: str = ""  # 显式绑定的重排模型 ID。
    rrf_k: int = field(default=0, metadata={"omitempty": True})  # RRF 倒数排名融合的平滑常数 k。
    rrf_vector_weight: float = field(default=0.0, metadata={"omitempty": True})  # RRF 向量通道权重。
    rrf_keyword_weight: float = field(default=0.0, metadata={"omitempty": True})  # RRF 关键词通道权重。

    def get_effective_embedding_top_k(self) -> int:
        """返回生效的向量召回深度；非正值时回退至 ``DEFAULT_RETRIEVAL_TOP_K``（50）。"""
        if self is None or self.embedding_top_k <= 0:
            return DEFAULT_RETRIEVAL_TOP_K
        return self.embedding_top_k

    def get_effective_vector_threshold(self) -> float:
        """返回生效的向量相似度阈值；非正值时回退至 0.15。"""
        if self is None or self.vector_threshold <= 0:
            return 0.15
        return self.vector_threshold

    def get_effective_keyword_threshold(self) -> float:
        """返回生效的关键词匹配阈值；非正值时回退至 0.3。"""
        if self is None or self.keyword_threshold <= 0:
            return 0.3
        return self.keyword_threshold

    def get_effective_rerank_top_k(self) -> int:
        """返回生效的重排输出条数上限；非正值时回退至 10。"""
        if self is None or self.rerank_top_k <= 0:
            return 10
        return self.rerank_top_k

    def get_effective_rerank_threshold(self) -> float:
        """返回生效的重排相关性阈值；非正值时回退至 ``DEFAULT_RERANK_THRESHOLD``（0.2）。"""
        if self is None or self.rerank_threshold <= 0:
            return DEFAULT_RERANK_THRESHOLD
        return self.rerank_threshold

    def get_effective_rrf_k(self) -> int:
        """返回生效的 RRF 平滑常数 ``k``；非正值时回退至经典默认值 60。"""
        if self is None or self.rrf_k <= 0:
            return 60
        return self.rrf_k

    def get_effective_rrf_weights(self) -> tuple[float, float]:
        """按 ``(向量权重, 关键词权重)`` 顺序返回生效的 RRF 权重。

        两项独立判断：正值按原值生效，非正值分别回退至默认权重 ``(0.7, 0.3)``。
        """
        if self is None:
            return 0.7, 0.3
        vector = 0.7 if self.rrf_vector_weight <= 0 else self.rrf_vector_weight
        keyword = 0.3 if self.rrf_keyword_weight <= 0 else self.rrf_keyword_weight
        return vector, keyword

    def value(self) -> bytes:
        """将原始配置编码为紧凑 UTF-8 JSON 字节流，供持久化写入数据库。

        标记了 ``omitempty`` 且当前值为 0 的字段会被省略；禁止输出 NaN/Infinity。

        Raises:
            ValueError: 任一字段类型非法或数值超出可表示范围。
        """
        payload = {}
        for item in fields(self):
            value = _config_scalar(item.name, getattr(self, item.name), type(item.default))
            if item.metadata.get("omitempty") and value == 0:
                continue
            payload[item.name] = value
        return json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")

    def scan(self, value: object) -> None:
        """从数据库读取的 JSON 字节反序列化并原地更新当前配置。

        契约细节：
            - 非字节序列或 JSON ``null`` 时不做修改；
            - 缺失字段或值为 ``null`` 的字段保留对象原有值；
            - 键名按大小写不敏感匹配；遇到非法字段值时记录首个错误并继续解析其余字段
              （对齐 Go ``json.Unmarshal`` 行为），最终抛出首个字段错误。

        Args:
            value: 数据库返回的原始字段值，期望为 ``bytes`` / ``bytearray`` / ``memoryview``。

        Raises:
            ValueError: JSON 顶层不是对象、包含非法数值常量或存在类型/范围不符的字段。
        """
        if not isinstance(value, (bytes, bytearray, memoryview)):
            return
        # 通过 object_pairs_hook=tuple 保留对象键值对顺序（含重复键），同时 JSON 数组仍正常解码为 list。
        pairs = json.loads(bytes(value).decode("utf-8", errors="replace"),
                           object_pairs_hook=tuple, parse_constant=_reject_json_constant)
        if pairs is None:
            return
        if not isinstance(pairs, tuple):
            raise ValueError("RetrievalConfig requires a JSON object")
        schema = {item.name: type(item.default) for item in fields(self)}
        first_error = None
        for key, raw in pairs:
            name = key.casefold()
            if name not in schema or raw is None:
                continue
            try:
                setattr(self, name, _config_scalar(name, raw, schema[name]))
            except ValueError as error:
                # 对齐既有反序列化行为：继续扫描其余字段，结束后统一抛出首个字段类型错误。
                if first_error is None:
                    first_error = error
        if first_error is not None:
            raise first_error


# ---------------------------------------------------------------------------
# 内部 JSON 标量校验辅助函数
# ---------------------------------------------------------------------------


def _reject_json_constant(token: str) -> None:
    """拒绝非标准 JSON 数值常量（如 NaN、Infinity、-Infinity）。"""
    raise ValueError(f"invalid JSON number: {token}")


def _config_scalar(name: str, value: object, kind: type) -> int | float | str:
    """按严格标量语义校验并转换配置字段（string、有符号 64 位 int 或有限 float64）。

    明确拒绝 Python 中作为 int 子类的 bool，并拦截整数溢出与非有限浮点数。
    """
    if kind is str and isinstance(value, str):
        # 将孤立的 UTF-16 代理码点替换为 Unicode 替代字符，确保下游 UTF-8 编码安全。
        return re.sub(r"[\ud800-\udfff]", "\ufffd", value)
    if kind is int and type(value) is int and -(2**63) <= value < 2**63:
        return value
    if kind is float and isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            number = float(value)
        except OverflowError:
            pass
        else:
            if math.isfinite(number):
                return number
    raise ValueError(f"{name} must be a representable {kind.__name__}")
