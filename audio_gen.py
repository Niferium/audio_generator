import argparse
import hashlib
import shutil
import tempfile
import wave
from pathlib import Path

import numpy as np

MOSS_MODEL = "mlx-community/MOSS-SoundEffect-v2.0-4bit"  # or ...-bf16 for full precision
STABLE_MODEL = "mlx-community/stable-audio-3-medium"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def to_samples_channels(audio) -> np.ndarray:
    """Convert an mx.array / ndarray of unknown layout to float32 (samples, channels)."""
    try:
        import mlx.core as mx

        if isinstance(audio, mx.array):
            audio = audio.astype(mx.float32)
    except ImportError:
        pass

    arr = np.asarray(audio, dtype=np.float32)

    # Drop leading batch dims, e.g. (1, 1, samples) -> (1, samples)
    while arr.ndim > 2 and arr.shape[0] == 1:
        arr = arr[0]

    if arr.ndim == 1:
        arr = arr[:, None]
    elif arr.ndim == 2 and arr.shape[0] < arr.shape[1]:
        arr = arr.T  # (channels, samples) -> (samples, channels)

    return arr


def save_wav(path: Path, audio, sample_rate: int, normalize: bool = True) -> None:
    arr = to_samples_channels(audio)

    if normalize:
        peak = float(np.max(np.abs(arr))) or 1.0
        arr = arr / peak * 0.95  # leave a little headroom

    pcm = (np.clip(arr, -1.0, 1.0) * 32767.0).astype(np.int16)

    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(pcm.shape[1])
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes())

    secs = pcm.shape[0] / sample_rate
    print(f"Saved {path}  ({secs:.1f}s, {sample_rate} Hz, {pcm.shape[1]} ch)")


# --------------------------------------------------------------------------- #
# MOSS-SoundEffect v2.0
# --------------------------------------------------------------------------- #
def resolve_model_path(model: str) -> Path:
    """Return a local folder for `model` (an existing path or a Hugging Face repo id)."""
    p = Path(model).expanduser()
    if p.exists():
        return p.resolve()

    from huggingface_hub import snapshot_download

    print(f"Resolving {model} via the Hugging Face cache (downloads if missing) ...")
    return Path(snapshot_download(repo_id=model))


def ensure_moss_layout(local: Path) -> Path:
    """moss-sfx-mlx looks for <model_dir>/mlx/dit.safetensors. Make sure that exists."""
    if (local / "mlx" / "dit.safetensors").exists():
        return local

    found = sorted(local.rglob("dit.safetensors"))
    if not found:
        print(f"\nNo dit.safetensors found under {local}. Files present:")
        for f in sorted(local.rglob("*")):
            if f.is_file() or f.is_symlink():
                print("   ", f.relative_to(local))
        print(
            "\nThe package may expect weights converted with scripts/convert_weights.py "
            "from its GitHub repo. Trying anyway ...\n"
        )
        return local

    # Weights exist but not under mlx/: build a wrapper folder with the expected layout.
    src_dir = found[0].parent
    key = hashlib.md5(str(local).encode()).hexdigest()[:10]
    wrapper = Path(tempfile.gettempdir()) / "moss_sfx_layout" / key
    if wrapper.exists():
        shutil.rmtree(wrapper)
    wrapper.mkdir(parents=True)

    for item in local.iterdir():
        if item.name != "mlx":
            (wrapper / item.name).symlink_to(item.resolve())
    (wrapper / "mlx").symlink_to(src_dir.resolve())

    print(f"Remapped layout: {wrapper}/mlx -> {src_dir}")
    return wrapper


def generate_sfx(args) -> None:
    from moss_sfx_mlx.pipeline_mlx import MossSoundEffectPipeline

    seconds = min(args.seconds, 30)  # model limit
    if args.seconds > 30:
        print("MOSS v2.0 is limited to 30 s; clamping.")

    local = ensure_moss_layout(resolve_model_path(args.model))
    print(f"Loading {local} ...")
    pipe = MossSoundEffectPipeline.from_pretrained(str(local))

    print(f"Generating {seconds}s of audio ({args.steps} steps) ...")
    audio = pipe(
        prompt=args.prompt,
        seconds=seconds,
        num_inference_steps=args.steps,
        cfg_scale=args.cfg,
        seed=args.seed,
    )
    save_wav(Path(args.out), audio, sample_rate=48000)


# --------------------------------------------------------------------------- #
# Stable Audio 3 medium
# --------------------------------------------------------------------------- #
def generate_music(args) -> None:
    from mlx_audio.music import load

    print(f"Loading {args.model} ...")
    model = load(args.model)

    print(f"Generating {args.seconds}s of audio ({args.steps} steps) ...")
    chunks, sample_rate = [], None
    for result in model.generate(
        text=args.prompt,
        duration=args.seconds,
        steps=args.steps,
        seed=args.seed,
    ):
        chunks.append(to_samples_channels(result.audio))
        sample_rate = result.sample_rate

    if not chunks:
        raise RuntimeError("Model returned no audio.")

    audio = np.concatenate(chunks, axis=0) if len(chunks) > 1 else chunks[0]
    save_wav(Path(args.out), audio, sample_rate=sample_rate)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(description="Local SFX / music generation with MLX")
    sub = parser.add_subparsers(dest="mode", required=True)

    p_sfx = sub.add_parser("sfx", help="Ambience / sound effects (MOSS-SoundEffect v2.0)")
    p_sfx.add_argument("--prompt", required=True)
    p_sfx.add_argument("--seconds", type=float, default=10, help="max 30")
    p_sfx.add_argument("--steps", type=int, default=100)
    p_sfx.add_argument("--cfg", type=float, default=4.0)
    p_sfx.add_argument("--seed", type=int, default=0)
    p_sfx.add_argument("--model", default=MOSS_MODEL)
    p_sfx.add_argument("--out", default="sfx.wav")
    p_sfx.set_defaults(func=generate_sfx)

    p_music = sub.add_parser("music", help="Music (Stable Audio 3 medium)")
    p_music.add_argument("--prompt", required=True)
    p_music.add_argument("--seconds", type=float, default=30, help="max 380")
    p_music.add_argument("--steps", type=int, default=8)
    p_music.add_argument("--seed", type=int, default=11)
    p_music.add_argument("--model", default=STABLE_MODEL)
    p_music.add_argument("--out", default="music.wav")
    p_music.set_defaults(func=generate_music)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()