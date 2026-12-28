# SPDX-License-Identifier: LGPL-3.0-or-later
"""Host check for files from check_mpp_record.py. Requires PyAV and Pillow."""
from pathlib import Path
import sys

import av
from PIL import Image, ImageStat


def check(folder):
    with Image.open(folder / "bright.jpg") as jpeg:
        assert jpeg.size == (640, 480)
        assert abs(ImageStat.Stat(jpeg.convert("L")).mean[0] - 200) < 10
    for codec in ("h264", "h265"):
        with av.open(str(folder / (codec + ".mp4"))) as movie:
            stream = movie.streams.video[0]
            assert stream.codec_context.name == ("hevc" if codec == "h265" else "h264")
            values = []
            for i, frame in enumerate(movie.decode(video=0)):
                assert (frame.width, frame.height) == (640, 480)
                assert not frame.is_corrupt
                value = round(frame.to_ndarray(format="gray").mean(), 1)
                assert (value > 150 if i % 2 else value < 80), (codec, i, value)
                values.append(value)
            assert len(values) == 30
            print("PASS", codec, len(values), "frames", min(values), max(values))


if __name__ == "__main__":
    check(Path(sys.argv[1]))
