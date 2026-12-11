"""Render the BAD Gala wall from one existing public 25 fps MP4. Requires FFmpeg and numpy."""
import argparse
import json
import math
import subprocess
from pathlib import Path

import numpy as np


def smooth(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def render(source, destination):
    meta = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams",
        "-of", "json", str(source),
    ]))["streams"][0]
    w, h = meta["width"], meta["height"]
    mobile = h > w
    if (w, h) not in ((1920, 1080), (1080, 1920)) or (
        meta["nb_frames"], meta["avg_frame_rate"]) != ("393", "25/1"):
        raise ValueError("Expected one of the original BAD Gala 393-frame films")
    ff = ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-threads", "3", "-filter_threads", "1"]
    sizes = [(h, w), (h // 2, w // 2), (h // 2, w // 2)]
    length = w * h * 3 // 2

    def planes(data):
        arr = np.frombuffer(data, dtype=np.uint8)
        return [arr[:w*h].reshape(sizes[0]), arr[w*h:w*h*5//4].reshape(sizes[1]),
                arr[w*h*5//4:].reshape(sizes[2])]

    # Frames before the entrance provide the picture in its original position.
    # The full mid-shot supplies the wings. The last samples expose the wall
    # after the performer takes the picture. All plates use this same source.
    sample_nums = [60, 80, 210, 354, 362, 375]
    choose = "+".join(f"eq(n,{n})" for n in sample_nums)
    data = subprocess.check_output(ff + ["-i", str(source), "-an", "-vf",
        f"select='{choose}'", "-fps_mode", "passthrough", "-pix_fmt", "yuv420p",
        "-threads", "1", "-f", "rawvideo", "-"])
    if len(data) != length * len(sample_nums):
        raise ValueError("Sample decode failed")
    samples = {n: planes(memoryview(data)[i*length:(i+1)*length]) for i,n in enumerate(sample_nums)}

    # Distances are in full-resolution source pixels, including for the chroma planes.
    def grids(shape):
        yy, xx = np.ogrid[:shape[0], :shape[1]]
        dx = ((xx + .5) / shape[1] - .5) * w
        dy = ((yy + .5) / shape[0] - .5) * h
        return np.hypot(dx, dy).astype(np.float32), ((xx+.5)/shape[1]).astype(np.float32)
    full_grid, chroma_grid = grids(sizes[0]), grids(sizes[1])
    grids_all = [full_grid, chroma_grid, chroma_grid]
    corner = math.hypot((w-1)*.5, (h-1)*.5)

    def radius(n):
        if mobile:
            return (min(18.02748*(n+.5), 25.75355*(393-n))-.16) * (2160/1556 + 3840/2766)/4
        return min(n/125, (393-n)/87.5) * (corner+.75)

    def mix(back, front, alpha):
        return np.rint(back + (front.astype(np.float32) - back)*alpha).astype(np.uint8)

    def inside(n, distance, feather):
        return smooth((radius(n)-distance-4)/feather)

    open_wall, empty_wall = [], []
    for k,(distance, x) in enumerate(grids_all):
        # At frame 80 the incoming performer is on the far right, which is already
        # bare in frame 210. Feather both the sample edge and the hand-off.
        early = mix(samples[210][k], samples[80][k],
                    inside(80, distance, 52) * (1 - smooth((x-.61)/.085)))
        early = mix(early, samples[60][k], inside(60, distance, 52))
        late = early
        for n in (354, 362, 375):
            # By now the central wall is bare and the performer exits at far left.
            left = smooth((x-.29)/.10) if n == 354 else 1
            late = mix(late, samples[n][k], inside(n, distance, 45)*left)
        open_wall.append(early)
        empty_wall.append(late)

    destination.parent.mkdir(parents=True, exist_ok=True)
    decoder = subprocess.Popen(ff + ["-i", str(source), "-map", "0:v:0", "-an",
        "-pix_fmt", "yuv420p", "-threads", "1", "-f", "rawvideo", "-"], stdout=subprocess.PIPE)
    encoder = subprocess.Popen(ff + ["-y", "-f", "rawvideo", "-video_size", f"{w}x{h}",
        "-pixel_format", "yuv420p", "-framerate", "25", "-i", "pipe:0", "-i", str(source),
        "-map", "0:v:0", "-map", "1:a:0", "-map_metadata", "-1", "-map_chapters", "-1",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-g", "50", "-threads", "4",
        "-maxrate", "8500k", "-bufsize", "12M", "-pix_fmt", "yuv420p", "-color_range", "tv",
        "-colorspace", meta["color_space"], "-color_trc", meta["color_transfer"],
        "-color_primaries", meta["color_primaries"], "-c:a", "copy", "-movflags", "+faststart",
        "-video_track_timescale", "12800", "-movie_timescale", "44100", str(destination)],
        stdin=subprocess.PIPE)
    try:
        for n in range(393):
            frame = decoder.stdout.read(length)
            if len(frame) != length:
                raise ValueError(f"Missing source frame {n}")
            if radius(n) >= corner + .65:
                encoder.stdin.write(frame)
                continue
            wall = open_wall if n < 196 else empty_wall
            for i, part in enumerate(planes(frame)):
                if n in (0,392):
                    encoder.stdin.write(wall[i].data)
                else:
                    alpha = inside(n, grids_all[i][0], 68)
                    encoder.stdin.write(mix(wall[i], part, alpha).data)
        encoder.stdin.close()
        if encoder.wait() or decoder.wait():
            raise RuntimeError("FFmpeg failed to render wall")
    finally:
        for proc in (decoder, encoder):
            if proc.poll() is None:
                proc.kill()
                proc.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    render(args.source, args.destination)
