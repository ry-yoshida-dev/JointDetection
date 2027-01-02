# Changelog

All notable changes are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/); before 1.0.0, a minor version may break
the API.

## [Unreleased]

## [0.5.0] - 2027-01-02

### Changed

- ModelDownloader 0.8.0 is needed, and with it ObjectDetection 0.8.0, PoseEstimation 0.13.0 and ImageEncoding 0.7.0.

## [0.4.1] - 2026-12-29

### Fixed

- `JointDetector.detect_images` takes sequences without slices again, such as a `deque` of frames, which 0.4.0 stopped with a
  `TypeError`, and reads each image of a sequence that loads them on access once, not twice.

## [0.4.0] - 2026-12-29

### Added

- `JointDetectionTensors.concatenate`, which joins results, and `JointDetectionConfig.check_classes`.
- Presets `rf_detr_fast`, `osnet_fast` and `vitpose_fast`: float16, and no flip test for the pose. They halve the time of a
  frame on an Apple M4 for 0.6 keypoint AP.
- Preset `rtmpose_coreml`: RTMPose with Core ML in batches of one size, twice as fast a pipeline on an Apple M4 with the
  same accuracy.

### Changed

- Needs ObjectDetection 0.7.0, PoseEstimation 0.8.0, ImageEncoding 0.6.0, DictConfigHandler 0.3.1, ImageContainer 0.5.1,
  ImageTools 0.3.0, InferenceEngine 0.8.0 and ModelDownloader 0.6.0.
- Boxes are cropped for the embedding by `ImageEncoder.encode_box_tensors`. Frames
  in BGR order are converted to RGB for it, instead of being encoded with their channels swapped.
- **Breaking:** the preset `dinov2` encodes boxes whole, no longer only the center of a tall or wide one. Its embeddings differ
  from those of 0.3.0, with cosine similarities down to 0.34, so stored ones have to be computed again. Those of `osnet` are
  the same.
- **Breaking:** the source `rtmo` clips boxes to the image, and drops persons whose box is wholly outside it.
- Crops for the pose are made slightly differently, which moved keypoints by up to a tenth of a pixel in tests.
- Pipelined execution runs embedding and pose once on the detections of all frames that already wait for them, as many as
  fit in one call of the model, instead of once per frame. `execution.parameters.is_region_batched: false` runs them per
  frame as before.
- The source takes no more waiting frames together than its own `execution.batch_size`, since it would run on the rest in
  further calls anyway.
- **Breaking:** `BoxSource` and `RegionDescriber` have a `batch_size`, which implementations must give.
- **Breaking:** `BoxSource` has a `device`, which implementations must give.
- **Breaking:** `JointDetector.detect_images` and `iter_detect` refuse PIL images with more than 8 bits per sample, as
  ObjectDetection, PoseEstimation and ImageEncoding do. They were shifted or clipped to 8 bits, which turned a float image
  with values from 0 to 1 black.
- **Breaking:** a config value that is still `???` is refused. `embedding: ???` ran without embeddings, and
  `use_policy: ???` without the policy.
- `JointDetector.detect_images` works on as many images at a time as the `execution.batch_size` of the source, instead of
  padding all of them to one size and uploading them at once. A source with a batch size of 1 therefore gives the
  embedding and pose models the detections of one image at a time in sequential execution.
- An error that only running on several frames together causes is raised, after the results of these frames, instead of
  being hidden by running them one by one.

### Fixed

- Pipelined execution with a model on MPS no longer aborts the process. It runs the models one after another in the
  thread of the caller, since PyTorch cannot take MPS work from several threads.
- A pose model with the flip test takes half its `execution.batch_size` of detections in one call; pipelined execution
  gathered twice as many, so that frames waited for a second call.
- Results waiting for the caller of pipelined execution no longer keep their images on the device.
- Embedding or pose only for classes that a detector with the classes of its checkpoint never finds is refused by
  `JointDetectionConfig.build`, as it already was for a known class set, instead of giving empty rows.
- Images are uploaded once when one model names its device `cuda` and another `cuda:0`.
- A thread that cannot be started no longer leaves those started before it running.
- `detect_images` with pipelined execution and a `max_batch_size` above 1 gives the source no more images at once than its
  `execution.batch_size`. It counted groups of images as single ones, so that up to `max_batch_size` times as many were
  padded to one size and put on the device.
- `JointDetectionConfig.build` checks the use policy for every model before it downloads or loads the first. An embedding or
  pose model whose license does not permit the use was refused only after the source was downloaded and loaded. The
  license of an exported or local ONNX model is still checked when that model is opened.
- `detect_images` refuses an image with more than 8 bits per sample before any model runs, and names its position, instead of
  after processing the images before it.
- Tensor containers on a device and images on the host can be given together. They failed when they came into one batch.
- `iter_detect` copies RGB tensor frames as it reads them. Pipelined execution gave the results of later frames when the
  caller filled one tensor again for every frame.
- `detect_images` with pipelined execution gives the embedding and pose models no more images at once than the
  `execution.batch_size` of the source, or `queue_size` if that is larger. Up to `queue_size` times as many were copied and
  padded to one size.
- `JointDetectionTensors.to_batch` copies on the CPU too. Changing its keypoints, embeddings or masks changed the result
  it was made from.
- `detect_images` refuses an image without pixels before any model runs, and names its position.

## [0.3.0] - 2026-12-28

Needs InferenceEngine 0.6.0, ObjectDetection 0.5.0, PoseEstimation 0.7.0 and ImageEncoding 0.3.0.

## [0.2.0] - 2026-12-28

### Changed

- **Breaking:** `label_set` of `JointDetector`, box sources and detections is `class_set`, and `dataset_label_set` of
  the detector settings is `dataset_class_set`, as ObjectDetection renamed them.
- **Breaking:** the model sections are the new settings of ObjectDetection, PoseEstimation and ImageEncoding: weights are
  `weights.name`, `weights.license` and `weights.revision`, and how a model runs, such as `device`, `batch_size` and
  `runtime`, is in its `execution` section. `source.bottom_up` has no `backend`.
- **Breaking:** what a model cannot run with is refused when it is loaded, by `JointDetectionConfig.build`, instead of
  when the configuration is read.
- **Breaking:** `JointDetector.use_assessments` is `JointDetector.licenses`, the license of the weights of each loaded
  model, always set; `license_kit.UseAssessment.of(license, use)` gives the requirements of a use.
- **Breaking:** the `source` and `embedding` sections have no `backend`, which only repeated which model they hold. A section
  that still has it is refused as having an unknown key:

| Old | New |
| --- | --- |
| `source.backend: detector`, `source.backend: bottom_up` | None: leave the key out, and give exactly one of `detector` and `bottom_up` |
| `embedding.backend: encoder` | None: leave the key out |
| `embedding.backend: none` | `embedding.encoder: null`, or no `embedding` section |
| `SourceSettings(backend=...)`, `EmbeddingSettings(backend=...)` | the same without `backend` |
| `SourceBackend`, `SourceBackend.is_pose_given` | `config.source.bottom_up is not None` |
| `EmbeddingBackend` | `config.embedding.encoder is not None` |

- **Breaking:** the module `joint_detection.result` is `joint_detection.results`.

### Removed

- **Breaking:** the group `embedding: from_source` and `SourceBackend.is_embedding_given`: no source gives embeddings, so
  every configuration with it was refused.

### Added

- `embedding.is_l2_normalized`, whether the embeddings of an encoder are scaled to unit length, as the `osnet` and `clip_reid`
  groups do. ImageEncoding no longer has this setting. It is refused without an encoder.

## [0.1.0] - 2026-12-27

### Added

- `JointDetector`, which gives the detections of each frame with an optional embedding and pose of each, and
  `JointDetectionConfig`, which builds it from independent `source`, `embedding`, `pose` and `execution` Hydra groups.
- Pipelined execution, with one thread per configured model, and sequential execution with the same results.
