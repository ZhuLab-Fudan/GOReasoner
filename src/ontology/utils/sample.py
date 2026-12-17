#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Bootstrap sample loader for paired significance testing."""

from typing import List

__all__ = ["get_sample"]


def get_sample(sample_file: str, times: int = 10000) -> List[List[str]]:
    with open(sample_file, "r", encoding="utf-8") as fp:
        samples = [line.strip() for line in fp if line.strip()]
    length = len(samples) // times
    return [samples[i * length : (i + 1) * length] for i in range(times)]
