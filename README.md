# audio_generator
###
Local audio generation on Apple Silicon (MLX).

  sfx   -> MOSS-SoundEffect v2.0 (ambience / foley, 48 kHz mono, up to 30 s)
  music -> Stable Audio 3 medium (music + SFX, 44.1 kHz stereo, up to 380 s)

Setup (moss-sfx-mlx is not on PyPI; install it from GitHub):
    pip install -U mlx-audio numpy huggingface_hub
    pip install git+https://github.com/xocialize/moss-soundeffect-mlx
    pip install ftfy regex sentencepiece transformers safetensors

Or

Quick mode: 
    pip install -U -r requirements.txt

--model accepts either a Hugging Face repo id (resolved through the local HF
cache, downloaded if missing) or a path to a local model folder.

Examples:
    python audio_gen.py sfx \
        --prompt "strong wind gusts on an open rooftop, distant traffic far below, faint metal rattle" \
        --seconds 30 --out rooftop.wav

    python audio_gen.py sfx \
        --prompt "quiet open-plan office, soft keyboard typing, distant phone ring, air conditioning hum" \
        --seconds 20 --out office.wav

    python audio_gen.py music \
        --prompt "Slow cinematic ambient pad, deep strings, subtle tension, 60 BPM" \
        --seconds 60 --out score.wav
###