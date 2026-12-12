import os
import shutil
import whisper
import pysrt
import imageio_ffmpeg
from transformers import MarianMTModel, MarianTokenizer
from moviepy.editor import VideoFileClip, TextClip, CompositeVideoClip

# Ensure FFmpeg is available on PATH
if not shutil.which("ffmpeg"):
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    os.environ["PATH"] = os.path.dirname(ffmpeg_exe) + os.pathsep + os.environ.get("PATH", "")

# Configure ImageMagick only if magick.exe actually exists
IMAGEMAGICK_PATH = r"C:\Program Files\ImageMagick-7.1.2-Q16-HDRI\magick.exe"
HAS_IMAGEMAGICK = os.path.exists(IMAGEMAGICK_PATH)
if HAS_IMAGEMAGICK:
    from moviepy.config import change_settings
    change_settings({"IMAGEMAGICK_BINARY": IMAGEMAGICK_PATH})

# ================= CONFIG =================
VIDEO_FOLDER = "videos"
OUTPUT_FOLDER = "output"
CAPTIONS_FOLDER = "captions"
WHISPER_MODEL_NAME = "base"
TRANSLATION_MODEL_NAME = "Helsinki-NLP/opus-mt-zh-en"


# ================= FUNCTIONS =================

def transcribe_video(video_path, model):
    print(f"[INFO] Transcribing: {video_path}")
    return model.transcribe(video_path, language="zh")


def translate_text(text, tokenizer, model):
    if not text.strip():
        return ""
    inputs = tokenizer([text], return_tensors="pt", padding=True)
    translated = model.generate(**inputs)
    return tokenizer.decode(translated[0], skip_special_tokens=True)


def create_srt(transcription, srt_path, tokenizer, model):
    print(f"[INFO] Creating subtitles: {srt_path}")
    subs = pysrt.SubRipFile()

    for i, segment in enumerate(transcription["segments"]):
        start = segment["start"]
        end = segment["end"]
        text = segment["text"]

        translated_text = translate_text(text, tokenizer, model)

        subs.append(pysrt.SubRipItem(
            index=i + 1,
            start=pysrt.SubRipTime(seconds=start),
            end=pysrt.SubRipTime(seconds=end),
            text=translated_text
        ))

    subs.save(srt_path, encoding="utf-8")


def burn_subtitles(video_path, srt_path, output_path):
    video = VideoFileClip(video_path)

    try:
        if not HAS_IMAGEMAGICK:
            raise FileNotFoundError("ImageMagick not installed; skipping burned-in TextClip.")

        print("[INFO] Burning subtitles into video...")
        subs = pysrt.open(srt_path, encoding="utf-8")
        clips = [video]

        for sub in subs:
            if not sub.text.strip():
                continue
            txt_clip = (
                TextClip(
                    sub.text,
                    fontsize=28,
                    color="white",
                    method="caption"
                )
                .set_start(sub.start.ordinal / 1000)
                .set_end(sub.end.ordinal / 1000)
                .set_position(("center", "bottom"))
            )
            clips.append(txt_clip)

        final = CompositeVideoClip(clips)
        final.write_videofile(output_path, codec="libx264", audio_codec="aac")
        final.close()

    except Exception as e:
        print(f"[WARN] {e}")
        print("[INFO] Exporting video without burned-in captions (SRT file is saved)...")
        video.write_videofile(output_path, codec="libx264", audio_codec="aac")

    finally:
        video.close()


# ================= MAIN =================

def main():
    print("🚀 Script started")

    os.makedirs(VIDEO_FOLDER, exist_ok=True)
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    os.makedirs(CAPTIONS_FOLDER, exist_ok=True)

    print("📂 Checking videos folder...")

    print("⏳ Loading Whisper model...")
    whisper_model = whisper.load_model(WHISPER_MODEL_NAME)
    print("✅ Whisper loaded")

    print("⏳ Loading translation model...")
    tokenizer = MarianTokenizer.from_pretrained(TRANSLATION_MODEL_NAME)
    translation_model = MarianMTModel.from_pretrained(TRANSLATION_MODEL_NAME)
    print("✅ Translation model loaded")

    for video_file in os.listdir(VIDEO_FOLDER):
        print(f"📄 Found: {video_file}")

        if video_file.lower().endswith((".mp4", ".mov", ".mkv")):
            print(f"🎬 Processing: {video_file}")

            video_path = os.path.abspath(os.path.join(VIDEO_FOLDER, video_file))
            output_path = os.path.abspath(os.path.join(OUTPUT_FOLDER, f"translated_{video_file}"))
            srt_path = os.path.abspath(os.path.join(
                CAPTIONS_FOLDER,
                f"{os.path.splitext(video_file)[0]}.srt"
            ))

            try:
                transcription = transcribe_video(video_path, whisper_model)
                create_srt(transcription, srt_path, tokenizer, translation_model)
                burn_subtitles(video_path, srt_path, output_path)
                print(f"✅ DONE: {video_file}")

            except Exception as e:
                print(f"❌ ERROR in {video_file}: {e}")


# ================= ENTRY =================

if __name__ == "__main__":
    main()