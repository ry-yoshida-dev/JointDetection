from typing import TYPE_CHECKING

from inference_engine import RuntimeKind
from model_downloader import ModelCatalog

from ..settings import PoseBackend
from .box_source import BoxSource
from .joint_models import JointModels
from .region_stage import RegionStage

if TYPE_CHECKING:
    from image_encoding import EncoderSettings, ImageEncoder
    from object_detection import DetectorSettings
    from pose_estimation import BottomUpSettings, KeypointLayout, TopDownPoseEstimator, TopDownSettings

    from ..configuration import JointDetectionConfig


class ModelLoader:
    """Loads the models a configuration names, importing the packages of these models only."""

    @classmethod
    def load(cls, config: "JointDetectionConfig") -> JointModels:
        """
        Load the models, once the licensing of all of them permits the intended use.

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
            If a class name is not in the class set of a detector that takes the classes of its checkpoint.
        ValueError
            If a model cannot run with its settings, or such a detector never finds the classes embeddings or poses are
            for.
        """
        cls._check_uses(config)
        source: BoxSource = cls._load_source(config)
        config.check_classes(source.class_set)
        embedding: RegionStage | None = cls._load_embedding(config)
        if config.pose.top_down is None:
            return JointModels(source, embedding)
        from pose_estimation import TopDownLoader

        from .region_describers.top_down import TopDownRegionDescriber

        estimator: TopDownPoseEstimator = TopDownLoader.load(config.pose.top_down, config.model_downloader)
        layout: KeypointLayout = estimator.layout
        return JointModels(
            source, embedding, RegionStage(TopDownRegionDescriber(estimator), config.pose.class_names), layout
        )

    @classmethod
    def _check_uses(cls, config: "JointDetectionConfig") -> None:
        # Each loader checks its own weights, but only after the models before it are downloaded and loaded.
        if config.source.detector is not None:
            from object_detection import DETECTION_WEIGHTS

            cls._check_use(config, DETECTION_WEIGHTS, config.source.detector)
        if config.embedding.encoder is not None:
            encoder: EncoderSettings = config.embedding.encoder
            cls._check_use(config, encoder.backend.checkpoint_loader.WEIGHTS, encoder)
        for estimator in (config.source.bottom_up, config.pose.top_down):
            if estimator is not None:
                from pose_estimation import POSE_WEIGHTS

                cls._check_use(config, POSE_WEIGHTS, estimator)

    @staticmethod
    def _check_use(
        config: "JointDetectionConfig",
        catalog: ModelCatalog,
        settings: "DetectorSettings | EncoderSettings | BottomUpSettings | TopDownSettings",
    ) -> None:
        # Only an export itself says which weights it was made from, so its loader checks it.
        if settings.weights.name in catalog or settings.execution.runtime is RuntimeKind.PYTORCH:
            config.model_downloader.check_use(catalog, settings.weights)

    @staticmethod
    def _load_source(config: "JointDetectionConfig") -> BoxSource:
        if config.source.detector is not None:
            from object_detection import DetectorLoader

            from .box_sources.detector import DetectorBoxSource

            return DetectorBoxSource(DetectorLoader.load(config.source.detector, config.model_downloader))
        if config.source.bottom_up is not None:
            from pose_estimation import BottomUpLoader

            from .box_sources.bottom_up import BottomUpBoxSource

            return BottomUpBoxSource(
                estimator=BottomUpLoader.load(config.source.bottom_up, config.model_downloader),
                is_pose_kept=config.pose.backend is PoseBackend.FROM_SOURCE,
            )
        raise ValueError("the source names no model.")

    @staticmethod
    def _load_embedding(config: "JointDetectionConfig") -> RegionStage | None:
        if config.embedding.encoder is None:
            return None
        from image_encoding import EncoderLoader

        from .region_describers.encoder import EncoderRegionDescriber

        encoder: ImageEncoder = EncoderLoader.load(config.embedding.encoder, config.model_downloader)
        return RegionStage(
            EncoderRegionDescriber(encoder, is_l2_normalized=config.embedding.is_l2_normalized),
            config.embedding.class_names,
        )
