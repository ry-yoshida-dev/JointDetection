from dataclasses import dataclass, field, fields, replace
from typing import TYPE_CHECKING

from dictconfig_handler import DictConfigHandler
from license_kit import UsePolicy
from model_downloader import ModelDownloader
from object_detection import ClassSet, DetectorSettings
from omegaconf import DictConfig, OmegaConf

from .execution import ExecutionSettings
from .extra import Extra
from .outputs import JointOutputs
from .settings import (
    EmbeddingSettings,
    PoseBackend,
    PoseSettings,
    SourceSettings,
)

if TYPE_CHECKING:
    from image_encoding import EncoderSettings
    from pose_estimation import BottomUpSettings, TopDownSettings

    from .detector import JointDetector


@dataclass(frozen=True, kw_only=True)
class JointDetectionConfig:
    """
    Which models find boxes, embeddings and poses, and how they run together.

    ``source``, ``embedding`` and ``pose`` are chosen independently; a combination that cannot work is refused here,
    before any weights are loaded. Every model section is the settings class of the package owning the model, so its
    presets and fields are used as they are. Packages of models that are not configured are not imported.

    Attributes
    ----------
    source : SourceSettings
        Model that finds the boxes.
    embedding : EmbeddingSettings
        What computes appearance embeddings; none by default.
    pose : PoseSettings
        Where poses come from; none by default.
    execution : ExecutionSettings
        Sequential or pipelined execution.
    model_downloader : ModelDownloader
        Downloader of the weights of every model, with its Hub settings and use policy.

    Raises
    ------
    ValueError
        If poses are to come from a source that does not give them, or embeddings or poses are only for classes the
        source never finds.
    KeyError
        If a class name is not in the class set of the source.
    """

    source: SourceSettings
    embedding: EmbeddingSettings = field(default_factory=EmbeddingSettings)
    pose: PoseSettings = field(default_factory=PoseSettings)
    execution: ExecutionSettings = field(default_factory=ExecutionSettings)
    model_downloader: ModelDownloader = field(default_factory=ModelDownloader)

    def __post_init__(self) -> None:
        if self.pose.backend is PoseBackend.FROM_SOURCE and self.source.bottom_up is None:
            raise ValueError("a detector gives no poses; use a top-down estimator or none.")
        if self.source.class_set is not None:
            self.check_classes(self.source.class_set)

    @property
    def outputs(self) -> JointOutputs:
        """
        What results will carry besides detections.

        Returns
        -------
        JointOutputs
            Whether embeddings and poses are produced.
        """
        return JointOutputs(
            is_embedding_produced=self.embedding.encoder is not None,
            is_pose_produced=self.pose.backend is not PoseBackend.NONE,
        )

    def check_classes(self, class_set: ClassSet) -> None:
        """
        Check that the source can find the classes embeddings and poses are for.

        It runs on construction when the settings tell the class set, and otherwise once the checkpoint of the source is
        loaded, before the other models are.

        Parameters
        ----------
        class_set : ClassSet
            Class set of the source.

        Raises
        ------
        KeyError
            If a class name is not in the class set.
        ValueError
            If the source finds none of the classes a model is for.
        """
        found: set[int] = set(class_set.indices_of(self.source.class_names).tolist())
        for section, names, is_used in (
            ("embedding", self.embedding.class_names, self.outputs.is_embedding_produced),
            ("pose", self.pose.class_names, self.outputs.is_pose_produced),
        ):
            if not is_used:
                continue
            wanted: set[int] = set(class_set.indices_of(names).tolist())
            if wanted and found and not wanted & found:
                raise ValueError(f"{section} is for {names}, but the source finds only {self.source.class_names}.")

    @classmethod
    def from_config(cls, cfg: DictConfig) -> "JointDetectionConfig":
        """
        Build the configuration from a config, e.g. the one Hydra composed.

        Parameters
        ----------
        cfg : DictConfig
            Config with a ``source`` section and optional ``embedding``, ``pose``, ``execution``, ``model_downloader``
            and ``use_policy`` (``license_kit.UsePolicy``, checked before anything is downloaded) sections. Other
            sections, such as those of the application, are ignored. To read a nested section, pass it.

        Returns
        -------
        JointDetectionConfig
            The configuration.

        Raises
        ------
        KeyError
            If the ``source`` section or a required one within a section is missing, or a class name is unknown.
        TypeError
            If a section is not a mapping, or a field has a value of another type.
        ValueError
            If a section has an unknown or missing field or an invalid value, is still ``???``, or the combination
            cannot work.
        ModuleNotFoundError
            If the package of a configured model is not installed.
        """
        handler: DictConfigHandler = DictConfigHandler(cfg=cfg)
        model_downloader: ModelDownloader = (
            handler.build_dataclass(ModelDownloader, "model_downloader")
            if cls._is_given(cfg, "model_downloader")
            else ModelDownloader()
        )
        if cls._is_given(cfg, "use_policy"):
            # A dataclass builder does not build an optional nested section, so the policy has a section of its own.
            model_downloader = replace(model_downloader, use_policy=handler.build_dataclass(UsePolicy, "use_policy"))
        return cls(
            source=cls._build_source(cfg),
            embedding=cls._build_embedding(cfg),
            pose=cls._build_pose(cfg),
            execution=handler.build_dataclass(ExecutionSettings, "execution")
            if cls._is_given(cfg, "execution")
            else ExecutionSettings(),
            model_downloader=model_downloader,
        )

    def build(self) -> "JointDetector":
        """
        Load the configured models, and only those.

        Returns
        -------
        JointDetector
            The detector.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing of a model does not permit the intended use.
        KeyError
            If a class name is not in the class set of a detector that takes the classes of its checkpoint.
        ValueError
            If a model cannot run with its settings, such as on a runtime it does not have, or such a detector never
            finds the classes embeddings or poses are for.
        """
        from .detector import JointDetector
        from .models import ModelLoader

        return JointDetector(ModelLoader.load(self), self)

    @classmethod
    def _build_source(cls, cfg: DictConfig) -> SourceSettings:
        section: DictConfig = cls._section(cfg, "source", SourceSettings)
        handler: DictConfigHandler = DictConfigHandler(cfg=section)
        bottom_up: BottomUpSettings | None = None
        if cls._is_given(section, "bottom_up"):
            Extra.POSE.require()
            import pose_estimation

            bottom_up = handler.build_dataclass(pose_estimation.BottomUpSettings, "bottom_up")
        return SourceSettings(
            detector=handler.build_dataclass(DetectorSettings, "detector")
            if cls._is_given(section, "detector")
            else None,
            bottom_up=bottom_up,
        )

    @classmethod
    def _build_embedding(cls, cfg: DictConfig) -> EmbeddingSettings:
        if not cls._is_given(cfg, "embedding"):
            return EmbeddingSettings()
        section: DictConfig = cls._section(cfg, "embedding", EmbeddingSettings)
        handler: DictConfigHandler = DictConfigHandler(cfg=section)
        encoder: EncoderSettings | None = None
        if cls._is_given(section, "encoder"):
            Extra.EMBEDDING.require()
            import image_encoding

            encoder = handler.build_dataclass(image_encoding.EncoderSettings, "encoder")
        return EmbeddingSettings(
            encoder=encoder,
            is_l2_normalized=handler.get_bool_value("is_l2_normalized")
            if cls._is_given(section, "is_l2_normalized")
            else EmbeddingSettings.is_l2_normalized,
            class_names=cls._class_names(section, EmbeddingSettings.class_names),
        )

    @classmethod
    def _build_pose(cls, cfg: DictConfig) -> PoseSettings:
        if not cls._is_given(cfg, "pose"):
            return PoseSettings()
        section: DictConfig = cls._section(cfg, "pose", PoseSettings)
        handler: DictConfigHandler = DictConfigHandler(cfg=section)
        top_down: TopDownSettings | None = None
        if cls._is_given(section, "top_down"):
            Extra.POSE.require()
            import pose_estimation

            top_down = handler.build_dataclass(pose_estimation.TopDownSettings, "top_down")
        return PoseSettings(
            backend=PoseBackend(handler.get_str_value("backend")),
            top_down=top_down,
            class_names=cls._class_names(section, PoseSettings.class_names),
        )

    @staticmethod
    def _is_given(cfg: DictConfig, key: str) -> bool:
        if OmegaConf.is_missing(cfg, key):  # Selecting it gives None, as if it had been left out.
            raise ValueError(f"the value of {key} is missing: it is still ???.")
        return OmegaConf.select(cfg, key) is not None

    @staticmethod
    def _section(
        cfg: DictConfig, key: str, settings: type[SourceSettings] | type[EmbeddingSettings] | type[PoseSettings]
    ) -> DictConfig:
        # A dataclass builder builds neither optional nested sections nor types imported only when used, so the
        # sections holding a model are built by hand, as strictly.
        section: DictConfig = DictConfigHandler(cfg=cfg).get_dictconfig_value(key)
        unknown: set[str] = {str(name) for name in section} - {item.name for item in fields(settings)}
        if unknown:
            raise ValueError(f"the {key} section has unknown keys {sorted(unknown)}.")
        return section

    @classmethod
    def _class_names(cls, section: DictConfig, default: tuple[str, ...]) -> tuple[str, ...]:
        if not cls._is_given(section, "class_names"):
            return default
        names: list[object] = list(DictConfigHandler(cfg=section).get_listconfig_value("class_names"))
        texts: tuple[str, ...] = tuple(name for name in names if isinstance(name, str))
        if len(texts) != len(names):
            raise TypeError(f"class_names must be strings. got {names}")
        return texts
