from enum import StrEnum


class EmbeddingBackend(StrEnum):
    """
    Where the appearance embedding of each detection comes from.

    Attributes
    ----------
    NONE : str
        No embedding.
    FROM_SOURCE : str
        The model that finds the boxes gives it.
    ENCODER : str
        An ImageEncoding encoder computes it from the box.
    """

    NONE = "none"
    FROM_SOURCE = "from_source"
    ENCODER = "encoder"
