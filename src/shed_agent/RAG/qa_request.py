"""Transport-independent equivalent of the session handler's qaRequestContext."""

from dataclasses import dataclass, fields

from .type.qa import QAInput, QARequest


@dataclass(frozen=True, slots=True, kw_only=True)
class ImageAttachment:
    data: str = ""
    url: str = ""
    caption: str = ""


@dataclass(frozen=True, slots=True, kw_only=True)
class QARequestContext(QAInput):
    images: tuple[ImageAttachment, ...] = ()
    called_with_api_key: bool = False

    def build_qa_request(self) -> QARequest:
        values = {item.name: getattr(self, item.name) for item in fields(QAInput)}
        return QARequest(
            **values,
            image_urls=tuple(image.data or image.url for image in self.images if image.data or image.url),
            image_description="\n".join(image.caption for image in self.images if image.caption),
            suspendable=not self.called_with_api_key,
            mode="unattended" if self.called_with_api_key else "attended",
        )
