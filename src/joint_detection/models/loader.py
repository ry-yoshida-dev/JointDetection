from typing import TYPE_CHECKING

from ..settings import PoseBackend
from .box_source import BoxSource
from .loaded import JointModels
from .region_stage import RegionStage

if TYPE_CHECKING:
    from image_encoding import ImageEncoder
    from pose_estimation import KeypointLayout, TopDownPoseEstimator

    from ..configuration import JointDetectionConfig


class ModelLoader:
    """Loads the models a configuration names, importing the packages of these models only."""

    @classmethod
    def load(cls, config: "JointDetectionConfig") -> JointModels:
        """
        Load the models.

        Parameters
        ----------
        config : JointDetectionConfig
            Configuration, already checked.

        Returns
        -------
        JointModels
            Its models.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing of a model does not permit the intended use.
        KeyError
            If a class name is not in the label set of a detector that takes the classes of its checkpoint.
        """
        source: BoxSource = cls._load_source(config)
        for names, is_used in (
            (config.embedding.class_names, config.outputs.is_embedding_produced),
            (config.pose.class_names, config.outputs.is_pose_produced),
        ):
            if is_used:
                source.label_set.indices_of(names)
        embedding: RegionStage | None = cls._load_embedding(config)
        if config.pose.top_down is None:
            return JointModels(source, embedding)
        from .region_describers.top_down import TopDownRegionDescriber

        estimator: TopDownPoseEstimator = config.pose.top_down.build(config.model_downloader)
        layout: KeypointLayout = estimator.layout
        return JointModels(
            source, embedding, RegionStage(TopDownRegionDescriber(estimator), config.pose.class_names), layout
        )

    @staticmethod
    def _load_source(config: "JointDetectionConfig") -> BoxSource:
        if config.source.detector is not None:
            from .box_sources.detector import DetectorBoxSource

            return DetectorBoxSource(config.source.detector.build(config.model_downloader))
        if config.source.bottom_up is not None:
            from .box_sources.bottom_up import BottomUpBoxSource

            return BottomUpBoxSource(
                estimator=config.source.bottom_up.build(config.model_downloader),
                is_pose_kept=config.pose.backend is PoseBackend.FROM_SOURCE,
            )
        raise ValueError(f"source backend {config.source.backend} has no section.")

    @staticmethod
    def _load_embedding(config: "JointDetectionConfig") -> RegionStage | None:
        if config.embedding.encoder is None:
            return None
        from .region_describers.encoder import EncoderRegionDescriber

        encoder: ImageEncoder = config.embedding.encoder.build(config.model_downloader)
        return RegionStage(EncoderRegionDescriber(encoder), config.embedding.class_names)
