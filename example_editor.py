#!/usr/bin/env python3
"""A no-op editor for checking the interface without any model weights."""

import sys

from PIL import Image

source, instruction, destination = sys.argv[1:]
with Image.open(source) as image:
    image.save(destination)
