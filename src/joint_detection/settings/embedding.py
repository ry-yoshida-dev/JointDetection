from dataclasses import dataclass
from typing import TYPE_CHECKING

from .embedding_backend import EmbeddingBackend

if TYPE_CHECKING:
    from image_encoding import EncoderSettings


@dataclass(frozen=True, kw_only=True)
class EmbeddingSettings:
    """
    Where appearance embeddings come from: the ``embedding`` section of a configuration.

    Attributes
    ----------
    backend : EmbeddingBackend
        None, the source, or an encoder.
    encoder : EncoderSettings | None
        Settings of the ImageEncoding encoder for ``ENCODER``, whose global feature is the embedding.
    class_names : tuple[str, ...]
        Classes that get an embedding, by name in the label set of the source; empty for every class. Detections of
        other classes stay in the result, marked as having none.

    Raises
    ------
    ValueError
        If ``encoder`` is not given exactly for ``ENCODER``.
    """

    backend: EmbeddingBackend = EmbeddingBackend.NONE
    encoder: "EncoderSettings | None" = None
    class_names: tuple[str, ...] = ("person",)

    def __post_init__(self) -> None:
        if (self.encoder is not None) != (self.backend is EmbeddingBackend.ENCODER):
            raise ValueError(f"the encoder section belongs to embedding backend encoder. got backend {self.backend}")
