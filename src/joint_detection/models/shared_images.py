from collections.abc import Sequence
from threading import Lock

import torch
from image_container import ImageBatch


class SharedImages:
    """
    Images every model of a pipeline reads, uploaded once to each device a model runs on.

    Parameters
    ----------
    batches : Sequence[ImageBatch]
        RGB images, taken together as one batch on the device of the first.
    """

    def __init__(self, batches: Sequence[ImageBatch]) -> None:
        self._images: ImageBatch = (
            batches[0]
            if len(batches) == 1
            else ImageBatch.from_tensors(
                [batch[position].value for batch in batches for position in range(len(batch))],
                device=batches[0].device,
            )
        )
        self._uploads: dict[torch.device, ImageBatch] = {}
        self._lock: Lock = Lock()

    def on(self, device: torch.device) -> ImageBatch:
        """
        Give the images on a device, uploading them the first time.

        Parameters
        ----------
        device : torch.device
            Device of the model.

        Returns
        -------
        ImageBatch
            RGB images, shared between callers and not to be modified.
        """
        # Runtimes name one device in two ways, cuda and cuda:0; a tensor there has the full name.
        resolved: torch.device = torch.empty(0, device=device).device
        with self._lock:
            images: ImageBatch | None = self._uploads.get(resolved)
            if images is None:
                images = self._images.to(resolved)
                self._uploads[resolved] = images
            return images
