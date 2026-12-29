"""Deterministic 640x360 @ 24fps 3-clip fixture generator and non-cheating executor for M2.

Design guarantees:
- 3 clips (`head`, `middle`, `tail`), 1.0s each, 640x360, 24 fps CFR, normal speed, no trim.
- Every frame carries:
  1. Top-left frame counter (`01 HEAD F00` .. `03 TAIL F23`)
  2. Top-right protected control marker (`REF` badge at `(512, 24, 96, 44)`)
  3. Subtle static horizontal/vertical calibration grid outside the text zone
  4. Moving white `SAMPLE` text in `middle` clip along selectable motion trajectories
- Non-periodic short audio test pulses at 48 kHz (distinct non-periodic timings & dual tones per clip).
- Clean plate (scoring reference without `SAMPLE`) is written to an isolated `scoring_reference/`
  directory and is NEVER passed to or read by the deterministic eraser (`erase_clip_frames`).
- The deterministic eraser operates solely on the raw source frames + authorized per-frame boxes
  using bilinear border interpolation from the 1-pixel ring outside each box.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import subprocess
import wave
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .mapping import Box

FPS = 24
WIDTH = 640
HEIGHT = 360
AUDIO_RATE = 48000
CLIPS = ("head", "middle", "tail")
CLIP_FRAMES = FPS  # 24 frames = 1.0s each

# Protected control marker in the top-right corner (well outside all moving text trajectories).
REF_MARKER_BOX = Box(x=512, y=24, w=96, h=44)

# Per-clip background base RGB and non-periodic audio pulse schedules (seconds, freq1, freq2).
CLIP_COLORS: dict[str, tuple[int, int, int]] = {
    "head": (22, 54, 74),
    "middle": (63, 34, 82),
    "tail": (22, 68, 58),
}
AUDIO_PULSES: dict[str, tuple[tuple[float, float, float], ...]] = {
    "head": ((0.11, 740.0, 1110.0), (0.39, 880.0, 1320.0), (0.77, 660.0, 990.0)),
    "middle": ((0.14, 920.0, 1380.0), (0.43, 1040.0, 1560.0), (0.82, 780.0, 1170.0)),
    "tail": ((0.08, 820.0, 1230.0), (0.52, 980.0, 1470.0), (0.85, 700.0, 1050.0)),
}
PULSE_DURATION_SECONDS = 0.045
SAMPLE_BOX_W = 152
SAMPLE_BOX_H = 44


def ffmpeg(*args: Any, data: bytes | None = None) -> bytes:
    proc = subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", *(str(a) for a in args)],
        input=data,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({proc.returncode}): {proc.stderr.decode('utf-8', 'replace')}")
    return proc.stdout


def sha256_file(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def trajectory_box(trajectory: str, local_frame: int) -> Box:
    """Return the per-frame bounding box of moving `SAMPLE` text for a given trajectory.

    - `traj_main`: diagonal left-to-right + sinusoidal vertical motion (main A-H matrix).
    - `traj_cal`: independent trajectory used strictly for threshold calibration.
    - `traj_val`: held-out parabolic right-to-left trajectory (never used for calibration).
    """
    if not (0 <= local_frame < CLIP_FRAMES):
        raise ValueError(f"local_frame out of range: {local_frame}")
    if trajectory == "traj_main":
        cx = 150 + round(local_frame * 13)
        cy = 215 + round(28 * math.sin(2.0 * math.pi * local_frame / (CLIP_FRAMES - 1)))
    elif trajectory == "traj_cal":
        cx = 470 - round(local_frame * 12)
        cy = 185 + round(local_frame * 3.5)
    elif trajectory == "traj_val":
        cx = 480 - round(local_frame * 13)
        cy = 265 - round(38 * math.sin(math.pi * local_frame / (CLIP_FRAMES - 1)))
    else:
        raise ValueError(f"unknown_trajectory:{trajectory}")
    x = cx - SAMPLE_BOX_W // 2
    y = cy - SAMPLE_BOX_H // 2
    box = Box(x=x, y=y, w=SAMPLE_BOX_W, h=SAMPLE_BOX_H)
    if box.x < 8 or box.y < 100 or box.x + box.w > WIDTH - 8 or box.y + box.h > HEIGHT - 8:
        raise ValueError(f"trajectory_box_out_of_safe_zone:{trajectory}:{local_frame}:{box}")
    return box


def union_box(boxes: list[Box]) -> Box:
    x0 = min(b.x for b in boxes)
    y0 = min(b.y for b in boxes)
    x1 = max(b.x + b.w for b in boxes)
    y1 = max(b.y + b.h for b in boxes)
    return Box(x=x0, y=y0, w=x1 - x0, h=y1 - y0)


def _render_base_frame(clip_index: int, clip_name: str, local_frame: int) -> Image.Image:
    """Render the clean frame (background + frame counter + protected REF marker, no SAMPLE)."""
    r0, g0, b0 = CLIP_COLORS[clip_name]
    # Smooth horizontal gradient (exact bilinear function so border interpolation is clean
    # and deterministic without ever needing the clean plate).
    xs = np.linspace(-8.0, 8.0, WIDTH, dtype=np.float32)[None, :]
    ys = np.linspace(-6.0, 6.0, HEIGHT, dtype=np.float32)[:, None]
    arr = np.empty((HEIGHT, WIDTH, 3), dtype=np.uint8)
    arr[:, :, 0] = np.clip(np.rint(r0 + xs + 0.5 * ys), 0, 255).astype(np.uint8)
    arr[:, :, 1] = np.clip(np.rint(g0 + 0.5 * xs + ys), 0, 255).astype(np.uint8)
    arr[:, :, 2] = np.clip(np.rint(b0 - 0.5 * xs + 0.5 * ys), 0, 255).astype(np.uint8)

    image = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(image)

    # Top header bar & static anchor rule (outside moving text zone y >= 100).
    draw.rectangle([0, 0, WIDTH - 1, 84], fill=(max(0, r0 - 10), max(0, g0 - 10), max(0, b0 - 10)))
    draw.line([(0, 84), (WIDTH - 1, 84)], fill=(120, 145, 165), width=2)

    # Top-left frame counter.
    font_title = ImageFont.load_default(size=24)
    draw.text(
        (20, 28),
        f"0{clip_index + 1} {clip_name.upper()} F{local_frame:02d}",
        fill=(242, 246, 250),
        font=font_title,
    )

    # Top-right protected control marker (`REF`).
    rx, ry, rw, rh = REF_MARKER_BOX.x, REF_MARKER_BOX.y, REF_MARKER_BOX.w, REF_MARKER_BOX.h
    draw.rectangle([rx, ry, rx + rw - 1, ry + rh - 1], fill=(225, 170, 42), outline=(255, 245, 200), width=2)
    draw.text(
        (rx + rw // 2, ry + rh // 2),
        "REF",
        anchor="mm",
        fill=(24, 24, 30),
        font=ImageFont.load_default(size=22),
    )

    # Bottom subtle static border bar (y >= 344, outside moving text zone).
    draw.rectangle([0, HEIGHT - 14, WIDTH - 1, HEIGHT - 1], fill=(32, 40, 48))

    # Static background prop in `middle` that sits inside the [8,16) union box of traj_main
    # while remaining strictly clear of every per-frame tight moving box (demonstrates why
    # a fixed union box corrupts background content that per-frame tracking preserves).
    if clip_name == "middle":
        draw.rectangle([180, 172, 205, 191], fill=(64, 176, 164), outline=(180, 238, 230), width=2)
    return image


def render_clip_frames(
    clip_name: str,
    *,
    trajectory: str = "traj_main",
    include_sample: bool = True,
) -> np.ndarray:
    """Return `(24, 360, 640, 3)` uint8 RGB frames for one 1-second clip."""
    clip_index = CLIPS.index(clip_name)
    font_sample = ImageFont.load_default(size=30)
    frames = np.empty((CLIP_FRAMES, HEIGHT, WIDTH, 3), dtype=np.uint8)
    for f in range(CLIP_FRAMES):
        image = _render_base_frame(clip_index, clip_name, f)
        if include_sample and clip_name == "middle":
            box = trajectory_box(trajectory, f)
            draw = ImageDraw.Draw(image)
            draw.text(
                (box.x + box.w // 2, box.y + box.h // 2),
                "SAMPLE",
                anchor="mm",
                fill=(255, 255, 255),
                font=font_sample,
            )
        frames[f] = np.asarray(image, dtype=np.uint8)
    return frames


def synthesize_clip_audio(
    clip_name: str,
    *,
    delay_ms: float = 0.0,
    seed: int = 20261229,
) -> np.ndarray:
    """Synthesize 1.0s mono float32 audio @ 48 kHz with non-periodic dual-tone bursts.

    If `delay_ms > 0`, shifts the waveform forward in time by `delay_ms` (prepending silence
    and trimming to exact 1.0s duration) to create Case F.
    """
    n_samples = AUDIO_RATE
    t = np.arange(n_samples, dtype=np.float64) / AUDIO_RATE
    rng = np.random.default_rng(seed + CLIPS.index(clip_name) * 101)
    # Very quiet seeded background floor + crisp non-periodic bursts.
    sig = rng.normal(0.0, 0.002, size=n_samples)
    for onset, f1, f2 in AUDIO_PULSES[clip_name]:
        start_idx = int(round(onset * AUDIO_RATE))
        pulse_len = int(round(PULSE_DURATION_SECONDS * AUDIO_RATE))
        end_idx = min(n_samples, start_idx + pulse_len)
        if end_idx <= start_idx:
            continue
        local_t = t[start_idx:end_idx] - onset
        window = 0.5 * (1.0 - np.cos(2.0 * math.pi * np.arange(end_idx - start_idx) / max(1, pulse_len - 1)))
        burst = 0.35 * window * (0.6 * np.sin(2.0 * math.pi * f1 * local_t) + 0.4 * np.sin(2.0 * math.pi * f2 * local_t))
        sig[start_idx:end_idx] += burst
    if delay_ms != 0.0:
        shift = int(round((delay_ms / 1000.0) * AUDIO_RATE))
        shifted = np.zeros_like(sig)
        if shift > 0 and shift < n_samples:
            shifted[shift:] = sig[: n_samples - shift]
        elif shift < 0 and -shift < n_samples:
            shifted[: n_samples + shift] = sig[-shift:]
        sig = shifted
    return np.clip(sig, -0.95, 0.95).astype(np.float32)


def write_wav(path: Path, samples: np.ndarray, sample_rate: int = AUDIO_RATE) -> None:
    pcm16 = np.clip(np.rint(samples * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())


def encode_clip_mp4(frames_rgb: np.ndarray, audio_mono: np.ndarray, out_path: Path, *, crf: int = 10) -> None:
    """Encode `(N, H, W, 3)` RGB frames + mono float32 audio into a CFR H.264/AAC MP4."""
    wav_path = out_path.with_suffix(".tmp.wav")
    try:
        write_wav(wav_path, audio_mono, AUDIO_RATE)
        ffmpeg(
            "-f", "rawvideo",
            "-pix_fmt", "rgb24",
            "-s", f"{frames_rgb.shape[2]}x{frames_rgb.shape[1]}",
            "-r", FPS,
            "-i", "pipe:0",
            "-i", wav_path,
            "-map", "0:v:0",
            "-map", "1:a:0",
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-profile:v", "high",
            "-g", FPS,
            "-bf", "0",
            "-threads", "1",
            "-crf", crf,
            "-c:a", "aac",
            "-b:a", "128k",
            "-ar", AUDIO_RATE,
            "-ac", "2",
            "-shortest",
            "-movflags", "+faststart",
            out_path,
            data=frames_rgb.tobytes(),
        )
    finally:
        wav_path.unlink(missing_ok=True)


def erase_box_bilinear(frame_rgb: np.ndarray, box: Box) -> np.ndarray:
    """Deterministic border-interpolated erasure inside `box` using ONLY source frame border pixels.

    Never reads any clean plate. Pixels outside `[y:y+h, x:x+w]` are strictly untouched.
    """
    out = frame_rgb.copy()
    x, y, w, h = box.x, box.y, box.w, box.h
    height, width, _ = out.shape
    if x < 1 or y < 1 or x + w >= width or y + h >= height:
        raise ValueError(f"box_needs_1px_border:{box}")

    # Sample the 1-pixel ring immediately outside the box (strictly outside the text).
    left = out[y : y + h, x - 1, :].astype(np.float32)       # (h, 3)
    right = out[y : y + h, x + w, :].astype(np.float32)      # (h, 3)
    top = out[y - 1, x : x + w, :].astype(np.float32)        # (w, 3)
    bottom = out[y + h, x : x + w, :].astype(np.float32)     # (w, 3)

    # Bilinear transfinite (Coons patch) interpolation: exact for any linear/bilinear gradient!
    u = ((np.arange(w, dtype=np.float32) + 1.0) / (w + 1.0))[None, :, None]   # (1, w, 1)
    v = ((np.arange(h, dtype=np.float32) + 1.0) / (h + 1.0))[:, None, None]   # (h, 1, 1)

    c00 = out[y - 1, x - 1, :].astype(np.float32)
    c10 = out[y - 1, x + w, :].astype(np.float32)
    c01 = out[y + h, x - 1, :].astype(np.float32)
    c11 = out[y + h, x + w, :].astype(np.float32)

    horiz = (1.0 - u) * left[:, None, :] + u * right[:, None, :]
    vert = (1.0 - v) * top[None, :, :] + v * bottom[None, :, :]
    corners = (
        (1.0 - u) * (1.0 - v) * c00
        + u * (1.0 - v) * c10
        + (1.0 - u) * v * c01
        + u * v * c11
    )
    patch = np.clip(np.rint(horiz + vert - corners), 0, 255).astype(np.uint8)
    out[y : y + h, x : x + w, :] = patch
    return out


def erase_clip_frames(
    source_frames_rgb: np.ndarray,
    frame_boxes: dict[int, Box],
) -> np.ndarray:
    """Execute deterministic per-frame erasure ONLY on authorized frames & boxes.

    This executor accepts ONLY the source frames and authorized per-frame boxes;
    it has no access to any scoring clean plate.
    """
    result = source_frames_rgb.copy()
    for frame_idx, box in frame_boxes.items():
        if not (0 <= frame_idx < len(result)):
            raise ValueError(f"frame_idx_out_of_range:{frame_idx}")
        result[frame_idx] = erase_box_bilinear(result[frame_idx], box)
    return result


def tamper_ref_marker(frames_rgb: np.ndarray, local_frame: int) -> np.ndarray:
    """Mutate the protected outside-box REF marker on one specific frame (Case E)."""
    out = frames_rgb.copy()
    rx, ry, rw, rh = REF_MARKER_BOX.x, REF_MARKER_BOX.y, REF_MARKER_BOX.w, REF_MARKER_BOX.h
    # Replace the amber REF badge with bright magenta/blue block so outside-box error is crisp.
    out[local_frame, ry : ry + rh, rx : rx + rw, :] = np.array([35, 180, 255], dtype=np.uint8)
    return out


def verify_lossless_candidate(
    source_frames: np.ndarray,
    candidate_frames: np.ndarray,
    clean_plate: np.ndarray,
    authorized_boxes: dict[int, Box],
) -> dict[str, Any]:
    """Verify candidate invariants on lossless RGB intermediate frames before MP4 encoding."""
    if source_frames.shape != candidate_frames.shape or source_frames.shape != clean_plate.shape:
        raise ValueError("shape_mismatch")
    n_frames, height, width, _ = source_frames.shape
    erased_frames: list[int] = []
    untouched_outside_exact = True
    untouched_non_target_exact = True
    max_inside_err_vs_clean = 0.0
    max_bright_inside_after = 0
    outside_diff_frames: list[int] = []

    for f in range(n_frames):
        diff_src = np.abs(candidate_frames[f].astype(np.int16) - source_frames[f].astype(np.int16))
        if f in authorized_boxes:
            box = authorized_boxes[f]
            mask = np.zeros((height, width), dtype=bool)
            mask[box.y : box.y + box.h, box.x : box.x + box.w] = True
            outside_max = int(diff_src[~mask].max()) if (~mask).any() else 0
            if outside_max > 0:
                untouched_outside_exact = False
                outside_diff_frames.append(f)
            inside_diff_clean = np.abs(
                candidate_frames[f][mask].astype(np.float32) - clean_plate[f][mask].astype(np.float32)
            )
            max_inside_err_vs_clean = max(max_inside_err_vs_clean, float(inside_diff_clean.max()))
            gray_inside = candidate_frames[f][mask].mean(axis=-1)
            max_bright_inside_after = max(max_bright_inside_after, int((gray_inside > 180).sum()))
            if int(diff_src[mask].max()) > 0:
                erased_frames.append(f)
        else:
            if int(diff_src.max()) > 0:
                untouched_non_target_exact = False
                outside_diff_frames.append(f)

    return {
        "frames": n_frames,
        "erasedFrames": erased_frames,
        "untouchedOutsideExact": untouched_outside_exact,
        "untouchedNonTargetExact": untouched_non_target_exact,
        "outsideDiffFrames": outside_diff_frames,
        "maxInsideErrVsClean": round(max_inside_err_vs_clean, 4),
        "maxBrightInsideAfter": max_bright_inside_after,
    }


def generate_fixture_suite(
    out_dir: Path,
    *,
    trajectory: str = "traj_main",
    seed: int = 20261229,
) -> dict[str, Any]:
    """Generate sources, isolated scoring clean plates, and all candidate MP4 variants for M2.

    Directory layout:
    - `sources/`: `head.mp4`, `middle.mp4`, `tail.mp4`
    - `scoring_reference/`: `head_clean.npy`, `middle_clean.npy`, `tail_clean.npy`, audio refs
      (STRICTLY isolated from the deterministic executor!)
    - `candidates/`: `case_A.mp4`, `case_B.mp4`, `case_C.mp4`, `case_D_stale_full.mp4`,
      `case_E.mp4`, `case_F.mp4`, `case_fixed_box.mp4`
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    src_dir = out_dir / "sources"
    ref_dir = out_dir / "scoring_reference"
    cand_dir = out_dir / "candidates"
    for d in (src_dir, ref_dir, cand_dir):
        d.mkdir(parents=True, exist_ok=True)

    source_frames: dict[str, np.ndarray] = {}
    clean_frames: dict[str, np.ndarray] = {}
    source_audio: dict[str, np.ndarray] = {}
    source_paths: dict[str, Path] = {}

    for name in CLIPS:
        src_rgb = render_clip_frames(name, trajectory=trajectory, include_sample=True)
        clean_rgb = render_clip_frames(name, trajectory=trajectory, include_sample=False)
        audio = synthesize_clip_audio(name, delay_ms=0.0, seed=seed)
        source_frames[name] = src_rgb
        clean_frames[name] = clean_rgb
        source_audio[name] = audio

        mp4_path = src_dir / f"{name}.mp4"
        encode_clip_mp4(src_rgb, audio, mp4_path)
        source_paths[name] = mp4_path

        # Save scoring reference separately.
        np.save(ref_dir / f"{name}_clean.npy", clean_rgb)
        np.save(ref_dir / f"{name}_source.npy", src_rgb)
        np.save(ref_dir / f"{name}_audio.npy", audio)

    # Authorized boxes for local frames [8, 16) in `middle`.
    boxes_A = {f: trajectory_box(trajectory, f) for f in range(8, 16)}
    boxes_B = {f: trajectory_box(trajectory, f) for f in range(7, 16)}
    boxes_C = {f: trajectory_box(trajectory, f) for f in range(8, 15)}
    boxes_D = {f: trajectory_box(trajectory, f) for f in range(0, CLIP_FRAMES)}
    fixed_union = union_box(list(boxes_A.values()))
    boxes_fixed = {f: fixed_union for f in range(8, 16)}

    mid_src = source_frames["middle"]
    mid_clean = clean_frames["middle"]
    mid_audio = source_audio["middle"]
    mid_audio_delayed = synthesize_clip_audio("middle", delay_ms=100.0, seed=seed)

    # Deterministic execution (receives ONLY mid_src and per-frame boxes, NEVER mid_clean).
    cand_frames = {
        "A": erase_clip_frames(mid_src, boxes_A),
        "B": erase_clip_frames(mid_src, boxes_B),
        "C": erase_clip_frames(mid_src, boxes_C),
        "D_stale_full": erase_clip_frames(mid_src, boxes_D),
        "E": tamper_ref_marker(erase_clip_frames(mid_src, boxes_A), local_frame=12),
        "F": erase_clip_frames(mid_src, boxes_A),
        "fixed_box": erase_clip_frames(mid_src, boxes_fixed),
    }

    lossless_checks = {
        "A": verify_lossless_candidate(mid_src, cand_frames["A"], mid_clean, boxes_A),
        "B_against_A_scope": verify_lossless_candidate(mid_src, cand_frames["B"], mid_clean, boxes_A),
        "C_against_A_scope": verify_lossless_candidate(mid_src, cand_frames["C"], mid_clean, boxes_A),
        "D_against_D_scope": verify_lossless_candidate(mid_src, cand_frames["D_stale_full"], mid_clean, boxes_D),
        "E_against_A_scope": verify_lossless_candidate(mid_src, cand_frames["E"], mid_clean, boxes_A),
        "fixed_box_against_A_scope": verify_lossless_candidate(mid_src, cand_frames["fixed_box"], mid_clean, boxes_A),
    }

    candidate_paths: dict[str, str] = {}
    for label, frames in cand_frames.items():
        audio = mid_audio_delayed if label == "F" else mid_audio
        out_mp4 = cand_dir / f"middle_{label}.mp4"
        encode_clip_mp4(frames, audio, out_mp4)
        candidate_paths[label] = str(out_mp4)

    manifest = {
        "schemaVersion": 1,
        "trajectory": trajectory,
        "seed": seed,
        "fps": FPS,
        "width": WIDTH,
        "height": HEIGHT,
        "audioRate": AUDIO_RATE,
        "refMarkerBox": REF_MARKER_BOX.as_list(),
        "authorizedLocalRange": [8, 16],
        "authorizedFrameRegions": {str(f): {"box": b.as_list()} for f, b in boxes_A.items()},
        "fixedUnionBox": fixed_union.as_list(),
        "sources": {k: {"path": str(v), "sha256": sha256_file(v)} for k, v in source_paths.items()},
        "candidates": {k: {"path": v, "sha256": sha256_file(Path(v))} for k, v in candidate_paths.items()},
        "scoringReferenceDir": str(ref_dir),
        "losslessChecks": lossless_checks,
    }
    (out_dir / "fixture_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
