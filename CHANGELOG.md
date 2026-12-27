# Changelog

All notable changes are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/); before 1.0.0, a minor version may break
the API.

## [0.1.0] - Unreleased

### Added

- `JointDetector`, which gives the detections of each frame with an optional embedding and pose of each, and
  `JointDetectionConfig`, which builds it from independent `source`, `embedding`, `pose` and `execution` Hydra groups.
- Pipelined execution, with one thread per configured model, and sequential execution with the same results.
