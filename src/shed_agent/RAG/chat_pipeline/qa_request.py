"""传输层无关的 QA 请求上下文封装（对应会话入口层的请求装配边界）。

负责将宿主接入层（Web 阅读台、CLI 或开放 API Key 调用）传入的多图附件与鉴权模式
转换为标准化 ``QARequest``，自动派生图片引用序列、拼接图片说明以及 ``attended`` /
``unattended`` 运行模式标记。
"""

from dataclasses import dataclass, fields

from ..type.qa import QAInput, QARequest


@dataclass(frozen=True, slots=True, kw_only=True)
class ImageAttachment:
    """单轮问答请求附带的用户图片（例如论文截图、公式图片）及其可选文字说明。"""

    data: str = ""
    url: str = ""
    caption: str = ""


@dataclass(frozen=True, slots=True, kw_only=True)
class QARequestContext(QAInput):
    """会话入口层收到的原始问答上下文，用于统一派生内部 ``QARequest``。"""

    images: tuple[ImageAttachment, ...] = ()
    called_with_api_key: bool = False

    def build_qa_request(self) -> QARequest:
        """继承全部 ``QAInput`` 字段并归一化图片列表、图片描述与调用模式（API Key 调用设为无人值守不可挂起）。"""
        values = {item.name: getattr(self, item.name) for item in fields(QAInput)}
        return QARequest(
            **values,
            image_urls=tuple(image.data or image.url for image in self.images if image.data or image.url),
            image_description="\n".join(image.caption for image in self.images if image.caption),
            suspendable=not self.called_with_api_key,
            mode="unattended" if self.called_with_api_key else "attended",
        )
