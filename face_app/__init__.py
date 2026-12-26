"""Local photo archive search with YuNet and SFace."""

import os

# OpenCV reads this setting when its image codecs are first loaded.
MAX_IMAGE_PIXELS = 64_000_000
os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", str(MAX_IMAGE_PIXELS))
