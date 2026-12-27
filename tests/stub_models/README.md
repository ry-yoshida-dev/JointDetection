# stub_models

## Overview

Models of known duration whose outputs follow the pixels, for testing execution without real models.

## Components

| Component | Description |
| --------- | ----------- |
| [box_source.py](./box_source.py) | `StubBoxSource`: as many boxes as the first pixel says, with embeddings and poses when joint. |
| [region_describer.py](./region_describer.py) | `StubRegionDescriber`: rows made of the first pixel and the box. |
