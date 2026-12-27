from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from image_encoding import EncoderSettings


@dataclass(frozen=True, kw_only=True)
class EmbeddingSettings:
    """
    What computes appearance embeddings: the ``embedding`` section of a configuration.

    Attributes
    ----------
    encoder : EncoderSettings | None
        Settings of the ImageEncoding encoder whose global feature is the embedding; None for no embedding.
    is_l2_normalized : bool
        Whether the embeddings are scaled to unit length, as for cosine similarity; only with an encoder.
    class_names : tuple[str, ...]
        Classes that get an embedding, by name in the class set of the source; empty for every class. Detections of
        other classes stay in the result, marked as having none.

    Raises
    ------
    ValueError
        If ``is_l2_normalized`` is set without an encoder.
    """

    encoder: "EncoderSettings | None" = None
    is_l2_normalized: bool = False
    class_names: tuple[str, ...] = ("person",)

    def __post_init__(self) -> None:
        if self.is_l2_normalized and self.encoder is None:
            raise ValueError("is_l2_normalized needs an encoder.")
