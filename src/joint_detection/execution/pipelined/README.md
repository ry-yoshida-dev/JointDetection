# pipelined

## Overview

One thread for reading, one for the source and one for each region describer, joined by bounded first-in-first-out channels. An error reaches the caller after the results before it. Closing the generator stops and joins every thread; one that waits for a frame of the caller's iterable is joined when that frame arrives.

## Components

| Component | Description |
| --------- | ----------- |
| [parameters.py](./parameters.py) | `PipelinedParameters`: queue and batch sizes. |
| [executor.py](./executor.py) | `PipelinedExecutor`: starts, feeds and stops the threads. |
| [channel.py](./channel.py) | `Channel`: a bounded queue that also carries the end, an error or a cancellation. |
| [region_lane.py](./region_lane.py) | `RegionLane`: the channels before and after one region describer. |
