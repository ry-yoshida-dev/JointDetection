from collections.abc import Generator, Iterable, Iterator, Sequence

import torch
from image_container import (
    ChannelOrder,
    HighBitDepth,
    ImageBatch,
    ImageContainer,
    ImageInput,
    TensorImageContainer,
)
from license_kit import LicenseExpression
from object_detection import ClassSet

from .configuration import JointDetectionConfig
from .execution import Executor
from .models import JointModels, RegionStage
from .outputs import JointOutputs
from .results import JointDetectionTensors


class JointDetector:
    """
    Detects objects in images, with an embedding and a pose of each detection as configured.

    Build it with ``JointDetectionConfig.build``. The results hold the same values whichever execution mode the
    configuration names. Several streams may run at once, each model serving them one call at a
    time, except on MPS, where PyTorch takes work from one thread at a time only.

    Parameters
    ----------
    models : JointModels
        Loaded models.
    config : JointDetectionConfig
        Configuration the models were built from.
    """

    def __init__(self, models: JointModels, config: JointDetectionConfig) -> None:
        self.config: JointDetectionConfig = config
        self._models: JointModels = models
        self._executor: Executor = config.execution.mode_parameters.build_executor(models)

    @property
    def outputs(self) -> JointOutputs:
        """
        What every result carries besides detections.

        Returns
        -------
        JointOutputs
            ``config.outputs``.
        """
        return self.config.outputs

    @property
    def class_set(self) -> ClassSet:
        """
        Class set of the detections.

        Returns
        -------
        ClassSet
            Classes a detection may have.
        """
        return self._models.source.class_set

    @property
    def licenses(self) -> tuple[LicenseExpression, ...]:
        """
        Licenses of the weights of every loaded model.

        Returns
        -------
        tuple[LicenseExpression, ...]
            That of the source, then those of the embedding and the pose model, where loaded, each with the terms of
            its training datasets; ``license_kit.UseAssessment.of`` gives what a use of one requires.
        """
        stages: tuple[RegionStage | None, ...] = (self._models.embedding, self._models.pose)
        return (self._models.source.license, *(stage.license for stage in stages if stage is not None))

    def detect_images(self, images: ImageBatch | Sequence[ImageInput]) -> JointDetectionTensors:
        """
        Process images, as many at a time as the ``execution.batch_size`` of the source.

        Only the images being worked on are converted and on the device, not all of them.

        Parameters
        ----------
        images : ImageBatch | Sequence[ImageInput]
            PIL images or image containers of any sizes, or an RGB batch, which may already be on the device.

        Returns
        -------
        JointDetectionTensors
            Result of every image, in their order.

        Raises
        ------
        ValueError
            If there are no images, a batch is not RGB, an image has no pixels, or a PIL image has more than 8 bits per
            sample, which nobody told how to scale.
        """
        if len(images) == 0:
            raise ValueError("at least one image is needed.")
        if not isinstance(images, ImageBatch):
            # Once, as a sequence may load an image on each access, and one such as a deque takes no slices.
            images = list(images)
            self._check_images(images)
        size: int = self._models.source.batch_size
        batches: Iterator[ImageBatch] = (
            self._rgb(images[start : start + size]) for start in range(0, len(images), size)
        )
        return JointDetectionTensors.concatenate(list(self._executor.run(batches)))

    def iter_detect(self, frames: Iterable[ImageInput]) -> Generator[JointDetectionTensors]:
        """
        Process a stream of images, such as the frames of a video, in order.

        Each result holds one frame, or several consecutive ones when pipelined execution batches frames that wait
        (``max_batch_size``); ``to_batch`` gives the sequence of its frames either way. An error of ``frames`` or of
        a model is raised after the results of the frames before it, except those the source took together with the
        failing one. Closing the generator early, e.g. with ``contextlib.closing``, or dropping it stops the models.

        Parameters
        ----------
        frames : Iterable[ImageInput]
            8-bit PIL images or image containers of any sizes. Pipelined execution reads them in a thread of its own, a
            few frames ahead, and waits for a read in progress when closed. Frames are copied as they are read, so
            one buffer may be filled again for every frame.

        Returns
        -------
        Generator[JointDetectionTensors]
            Results in frame order.
        """
        return self._executor.run(self._rgb([self._owned(frame)]) for frame in frames)

    @staticmethod
    def _owned(frame: ImageInput) -> ImageInput:
        # The only input a batch of one shares memory with, while pipelined execution reads on into the same buffer.
        if isinstance(frame, TensorImageContainer) and frame.channel_order is ChannelOrder.RGB:
            return TensorImageContainer(frame.value.clone(), frame.channel_order)
        return frame

    @staticmethod
    def _check_images(images: Sequence[ImageInput]) -> None:
        # Converting an image finds this too, but only after the models ran on the images before it.
        for position, image in enumerate(images):
            if 0 in image.size:
                raise ValueError(f"image {position} has no pixels. got size {image.size}")
            if not isinstance(image, ImageContainer) and HighBitDepth.is_high_bit_depth(image):
                raise ValueError(
                    f"image {position} is a high-bit-depth image of mode {image.mode}; scale it to 8 bits."
                )

    @staticmethod
    def _rgb(images: ImageBatch | Sequence[ImageInput]) -> ImageBatch:
        if not isinstance(images, ImageBatch):
            # Tensors may be on a device while other images of the same batch are on the host.
            device: torch.device | None = next(
                (image.value.device for image in images if isinstance(image, TensorImageContainer)), None
            )
            return ImageBatch.from_inputs(images, device=device, high_bit_depth=HighBitDepth.RAISE)
        if images.channel_order is not ChannelOrder.RGB:
            raise ValueError(f"a batch must be RGB. got {images.channel_order}")
        return images
