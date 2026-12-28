# execution

## Overview

How the models of a configuration run over a stream of images. The results are the same for every mode, in frame order, up to the rounding that batching changes.

## Components

| Component | Description |
| --------- | ----------- |
| [mode.py](./mode.py) | `ExecutionMode`: sequential or pipelined. |
| [settings.py](./settings.py) | `ExecutionSettings`, the `execution` section: `mode` and its `parameters`. |
| [parameters.py](./parameters.py) | `ExecutionParameters`, the base of the parameters of each mode. |
| [executor.py](./executor.py) | `Executor`, the interface that runs models over image batches. |
| [sequential/](./sequential/README.md) | One model after another. |
| [pipelined/](./pipelined/README.md) | One thread per model. |
