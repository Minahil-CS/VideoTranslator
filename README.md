# VideoTranslator

An automated Python pipeline that transcribes video audio using **OpenAI Whisper**, translates speech segments using **Hugging Face MarianMT**, generates `.srt` subtitle files, and exports processed videos with **MoviePy** and **FFmpeg**—complete with a fallback when ImageMagick is unavailable.

## Features
- **Speech-to-Text Transcription:** Extracts speech segments with timestamps from `.mp4`, `.mov`, and `.mkv` files using Whisper.
- **Neural Translation:** Translates transcribed segments using MarianMT (`Helsinki-NLP/opus-mt-zh-en` by default; configurable in `translator.py`).
- **Subtitle Export:** Saves time-aligned `.srt` subtitle files in `captions/`.
- **Resilient Video Export:** Uses `imageio-ffmpeg` fallback if `ffmpeg` is not on system `PATH`, and gracefully exports the video while preserving `.srt` captions if ImageMagick is not installed.

## Project Structure
```text
VideoTranslator/
├── translator.py
├── requirements.txt
├── .gitignore
├── videos/       # Place input videos here
├── captions/     # Generated .srt subtitle files
└── output/       # Exported videos