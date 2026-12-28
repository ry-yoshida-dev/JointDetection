import subprocess
import sys
from importlib.machinery import ModuleSpec
from importlib.util import find_spec
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from inference_engine import Precision
from omegaconf import DictConfig, OmegaConf

import joint_detection
from joint_detection import (
    ExecutionMode,
    JointDetectionConfig,
    JointOutputs,
    PipelinedParameters,
    PoseBackend,
    SourceSettings,
)
from joint_detection import extra as extra_module

pytestmark = pytest.mark.filterwarnings("error")

GROUPS: Path = Path(joint_detection.__file__).parent / "config"
SOURCES: list[str] = sorted(path.stem for path in (GROUPS / "source").glob("*.yaml"))
POSES: list[str] = sorted(path.stem for path in (GROUPS / "pose").glob("*.yaml"))
EMBEDDINGS: list[str] = sorted(path.stem for path in (GROUPS / "embedding").glob("*.yaml"))


@pytest.fixture
def config_directory(tmp_path: Path) -> Path:
    """Primary config of an application, as the README shows it."""
    (tmp_path / "config.yaml").write_text(
        """
defaults:
  - source: rf_detr
  - embedding: none
  - pose: none
  - execution: pipelined
  - _self_
hydra:
  searchpath: [pkg://joint_detection.config, pkg://object_detection, pkg://pose_estimation, pkg://image_encoding]
""",
        encoding="utf-8",
    )
    return tmp_path


def composed(directory: Path, *overrides: str) -> DictConfig:
    with initialize_config_dir(str(directory), version_base=None):
        return compose("config", overrides=list(overrides))


def built(directory: Path, *overrides: str) -> JointDetectionConfig:
    return JointDetectionConfig.from_config(composed(directory, *overrides))


@pytest.mark.parametrize("source", SOURCES)
def test_every_source(config_directory: Path, source: str) -> None:
    config: JointDetectionConfig = built(config_directory, f"source={source}")
    assert (config.source.detector is None) == (source == "rtmo")
    assert config.outputs == JointOutputs(is_embedding_produced=False, is_pose_produced=False)


def test_switching_the_source_replaces_its_section(config_directory: Path) -> None:
    assert list(composed(config_directory).source) == ["detector"]
    assert list(composed(config_directory, "source=rtmo").source) == ["bottom_up"]


def test_a_source_of_two_models_is_refused(config_directory: Path) -> None:
    detector: SourceSettings = built(config_directory).source
    bottom_up: SourceSettings = built(config_directory, "source=rtmo").source
    with pytest.raises(ValueError, match="exactly one of"):
        SourceSettings(detector=detector.detector, bottom_up=bottom_up.bottom_up)


@pytest.mark.parametrize("pose", [name for name in POSES if name not in ("none", "from_source")])
def test_detection_with_pose(config_directory: Path, pose: str) -> None:
    config: JointDetectionConfig = built(config_directory, f"pose={pose}")
    assert config.pose.backend is PoseBackend.TOP_DOWN
    assert config.outputs == JointOutputs(is_embedding_produced=False, is_pose_produced=True)


@pytest.mark.parametrize("embedding", [name for name in EMBEDDINGS if name != "none"])
def test_detection_with_embedding(config_directory: Path, embedding: str) -> None:
    config: JointDetectionConfig = built(config_directory, f"embedding={embedding}")
    assert config.embedding.encoder is not None
    assert config.outputs == JointOutputs(is_embedding_produced=True, is_pose_produced=False)


@pytest.mark.parametrize(("embedding", "is_l2_normalized"), [("osnet", True), ("clip_reid", True), ("dinov2", False)])
def test_embedding_scaling_is_read_from_the_config(
    config_directory: Path, embedding: str, is_l2_normalized: bool
) -> None:
    assert built(config_directory, f"embedding={embedding}").embedding.is_l2_normalized is is_l2_normalized
    switched: JointDetectionConfig = built(
        config_directory, f"embedding={embedding}", f"embedding.is_l2_normalized={not is_l2_normalized}"
    )
    assert switched.embedding.is_l2_normalized is not is_l2_normalized


def test_pose_from_a_joint_source(config_directory: Path) -> None:
    config: JointDetectionConfig = built(config_directory, "source=rtmo", "pose=from_source")
    assert config.outputs == JointOutputs(is_embedding_produced=False, is_pose_produced=True)


def test_preset_size_and_fields_are_overridden(config_directory: Path) -> None:
    config: JointDetectionConfig = built(
        config_directory,
        "config/detr/rf_detr@source=nano",
        "source.detector.execution.batch_size=2",
        "execution.parameters.queue_size=5",
    )
    assert config.source.detector is not None
    assert config.source.detector.weights.name == "rf-detr-nano"
    assert config.source.detector.execution.batch_size == 2
    assert config.execution.mode_parameters == PipelinedParameters(queue_size=5)


def test_execution_is_switched(config_directory: Path) -> None:
    assert built(config_directory, "execution=sequential").execution.mode is ExecutionMode.SEQUENTIAL


def test_optional_sections_take_defaults(config_directory: Path) -> None:
    cfg: DictConfig = composed(config_directory)
    config: JointDetectionConfig = JointDetectionConfig.from_config(OmegaConf.create({"source": cfg.source}))
    assert config == built(config_directory)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        (("pose=from_source",), "gives no poses"),
        (("pose=vitpose", "source.detector.post_processing.class_names=[car]"), "never finds|finds only"),
        (("~source.detector",), "exactly one of"),
        (("+source.backend=detector",), "source section has unknown keys"),
        (("+embedding.backend=none",), "embedding section has unknown keys"),
        (("pose=vitpose", "pose.backend=none"), "top_down section"),
        (("+embedding.is_l2_normalized=true",), "is_l2_normalized needs an encoder"),
        (("+pose.model=vitpose",), "model"),
        (("pose.backend=yolo",), "yolo"),
    ],
)
def test_impossible_combinations(config_directory: Path, overrides: tuple[str, ...], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        built(config_directory, *overrides)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        (("pose=vitpose", "pose.class_names=[pedestrian]"), "pedestrian"),
        (("source=rtmo", "pose=from_source", "pose.class_names=[dog]"), "PersonClass has no classes named"),
    ],
)
def test_unknown_class(config_directory: Path, overrides: tuple[str, ...], message: str) -> None:
    with pytest.raises(KeyError, match=message):
        built(config_directory, *overrides)


@pytest.mark.parametrize(
    "key", ["embedding", "embedding.encoder", "pose", "execution", "model_downloader", "use_policy", "source.bottom_up"]
)
def test_a_value_left_to_be_filled_in_is_refused(config_directory: Path, key: str) -> None:
    cfg: DictConfig = OmegaConf.create({"source": composed(config_directory).source})
    OmegaConf.update(cfg, key, "???")
    with pytest.raises(ValueError, match=f"{key.split('.')[-1]} is missing"):
        JointDetectionConfig.from_config(cfg)


def test_missing_source() -> None:
    with pytest.raises(KeyError, match="source"):
        JointDetectionConfig.from_config(OmegaConf.create({}))


def test_missing_package_names_the_extra(config_directory: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def find_other_spec(name: str) -> ModuleSpec | None:
        return None if name == "pose_estimation" else find_spec(name)

    monkeypatch.setattr(extra_module, "find_spec", find_other_spec)
    assert built(config_directory).pose.backend is PoseBackend.NONE
    with pytest.raises(ModuleNotFoundError, match=r"joint-detection\[pose\]"):
        built(config_directory, "pose=vitpose")


def test_unconfigured_packages_are_not_imported(config_directory: Path) -> None:
    OmegaConf.save(composed(config_directory), config_directory / "composed.yaml")
    program: str = """
import sys
from omegaconf import OmegaConf
from joint_detection import JointDetectionConfig
import joint_detection.detector, joint_detection.models.box_sources.detector
import joint_detection.execution.pipelined.executor
JointDetectionConfig.from_config(OmegaConf.load(sys.argv[1]))
loaded = {"pose_estimation", "image_encoding"} & set(sys.modules)
assert not loaded, loaded
"""
    subprocess.run([sys.executable, "-c", program, str(config_directory / "composed.yaml")], check=True)


@pytest.mark.parametrize(
    ("block", "outputs"),
    [
        (0, JointOutputs(is_embedding_produced=False, is_pose_produced=True)),
        (1, JointOutputs(is_embedding_produced=True, is_pose_produced=False)),
    ],
)
def test_readme_configurations(tmp_path: Path, block: int, outputs: JointOutputs) -> None:
    readme: str = (Path(__file__).parents[1] / "README.md").read_text(encoding="utf-8")
    (tmp_path / "config.yaml").write_text(readme.split("```yaml\n")[block + 1].split("```")[0], encoding="utf-8")
    config: JointDetectionConfig = built(tmp_path, "source=d_fine", "config/detr/d_fine@source=nano_coco")
    assert config.outputs == outputs


def test_pose_preset_is_chosen_by_name(config_directory: Path) -> None:
    config: JointDetectionConfig = built(
        config_directory, "pose=rtmpose", "config/top_down/rtmpose@pose=l_body7_384x288"
    )
    assert config.pose.top_down is not None
    assert config.pose.top_down.input_height == 384


def test_fast_presets_change_only_precision_and_flip_test(config_directory: Path) -> None:
    usual: DictConfig = composed(config_directory, "source=rf_detr", "embedding=osnet", "pose=vitpose")
    fast: DictConfig = composed(config_directory, "source=rf_detr_fast", "embedding=osnet_fast", "pose=vitpose_fast")
    assert JointDetectionConfig.from_config(fast) != JointDetectionConfig.from_config(usual)
    for section in ("source.detector", "embedding.encoder", "pose.top_down"):
        OmegaConf.update(usual, f"{section}.execution.precision", "float16")
    OmegaConf.update(usual, "pose.top_down.is_flip_test", False)
    assert fast == usual


def test_fast_presets_keep_the_choice_of_the_model(config_directory: Path) -> None:
    config: JointDetectionConfig = built(
        config_directory,
        "source=rf_detr_fast",
        "config/detr/rf_detr@source=nano",
        "pose=vitpose_fast",
        "config/top_down/vitpose@pose=base_simple",
    )
    assert config.source.detector is not None and config.pose.top_down is not None
    assert config.source.detector.weights.name == "rf-detr-nano"
    assert config.source.detector.execution.precision is Precision.FLOAT16
    assert config.pose.top_down.weights.name == "vitpose-base-simple"
    assert not config.pose.top_down.is_flip_test
