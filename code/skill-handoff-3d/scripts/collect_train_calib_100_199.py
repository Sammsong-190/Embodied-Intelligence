#!/usr/bin/env python3
"""Collect frozen indices 100..199 with synchronized public camera grids."""

import collect_train_calib_100 as collector


if __name__ == "__main__":
    collector.use_spatial_extension()
    collector.main()
