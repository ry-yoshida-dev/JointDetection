# pipelined

## Overview

One thread for reading, one for the source and one for each region describer, joined by bounded first-in-first-out channels. A region describer runs once on the detections of all frames that already wait for it, up to the batch size of its model. An error reaches the caller after the results before it. Images waiting for the caller are not kept, only their results. Closing the generator stops and joins every thread; one that waits for a frame of the caller's iterable is joined when that frame arrives. With a model on MPS, which PyTorch cannot use from several threads, the parameters build the sequential executor instead.

## Components

| Component | Description |
| --------- | ----------- |
| [parameters.py](./parameters.py) | `PipelinedParameters`: queue and batch sizes. |
| [executor.py](./executor.py) | `PipelinedExecutor`: starts, feeds and stops the threads. |
| [channel.py](./channel.py) | `Channel`: a bounded queue that also carries the end, an error or a cancellation. |
| [region_lane.py](./region_lane.py) | `RegionLane`: the channels before and after one region describer. |
