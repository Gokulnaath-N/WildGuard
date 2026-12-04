"""
Robust video frame reader. Falls back from OpenCV to ffmpeg pipe if a
video is watermarked / corrupted (handles the Getty-preview issue from
earlier in this project).
"""

import cv2
import subprocess
import numpy as np
from pathlib import Path
from loguru import logger


def _ffmpeg_available() -> bool:
    try:
        subprocess.run(['ffmpeg', '-version'], capture_output=True, check=True)
        return True
    except (FileNotFoundError, subprocess.CalledProcessError):
        return False


def read_frames_opencv(video_path: str):
    """Generator yielding BGR frames via OpenCV. Empty if it fails."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        return
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame is not None and frame.size > 0:
            yield frame
    cap.release()


def read_frames_ffmpeg(video_path: str, width: int = 640, height: int = 480):
    """Generator yielding BGR frames via raw ffmpeg pipe (handles watermarked/corrupt files)."""
    # First probe actual resolution
    probe_cmd = [
        'ffprobe', '-v', 'error', '-select_streams', 'v:0',
        '-show_entries', 'stream=width,height',
        '-of', 'csv=s=x:p=0', str(video_path)
    ]
    try:
        out = subprocess.run(probe_cmd, capture_output=True, text=True, timeout=15)
        if out.stdout.strip():
            w_str, h_str = out.stdout.strip().split('x')
            width, height = int(w_str), int(h_str)
    except Exception:
        pass  # fall back to defaults

    cmd = [
        'ffmpeg', '-i', str(video_path),
        '-f', 'image2pipe', '-pix_fmt', 'bgr24', '-vcodec', 'rawvideo', '-'
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=10**8)
    frame_size = width * height * 3

    while True:
        raw = proc.stdout.read(frame_size)
        if len(raw) < frame_size:
            break
        frame = np.frombuffer(raw, np.uint8).reshape((height, width, 3))
        yield frame

    proc.wait()


def robust_read_frames(video_path: str):
    """
    Try OpenCV first (fast). If it yields zero frames, fall back to
    ffmpeg pipe. Use this everywhere instead of raw cv2.VideoCapture.
    """
    count = 0
    for frame in read_frames_opencv(video_path):
        count += 1
        yield frame

    if count == 0:
        logger.warning(f"  OpenCV got 0 frames from {Path(video_path).name}, trying ffmpeg...")
        if _ffmpeg_available():
            for frame in read_frames_ffmpeg(video_path):
                count += 1
                yield frame

    if count == 0:
        logger.error(f"  ❌ Could not extract any frames from {video_path}")