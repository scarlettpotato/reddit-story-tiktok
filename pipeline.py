"""
Pipeline: Reddit prompt collection -> prompt ranking -> multi-story generation
(best of N) -> iterative story refinement -> narration/subtitles ->
scene planning -> scene image generation -> images overlaid on a looped
template video.

The template video (satisfying clips) stays as the background. The generated
scene images are overlaid on top of it, one after another, across the length
of the narration, and subtitles are burned on top of everything.

Configure TEMPLATE_VIDEO below to point to your satisfying-clips video.
"""

import json
import re
import subprocess
from pathlib import Path

from ollama import chat

from fetch_reddit_posts import top_posts_last_n_hours
from rank_prompts import evaluate_prompt, calculate_score, MIN_SCORE, MODEL
from kokoro_tts import text_to_speech
from whisper_stt import transcribe_audio
from captions import generate_srt
from story_refiner import refine_story
from scene_planner import (
    call_ollama,
    parse_and_validate,
    DEFAULT_MODEL as SCENE_MODEL,
)
from generate_scenes import generate_scenes


# ============================================================
# CONFIGURATION
# ============================================================

SUBREDDIT = "writingprompts"
LOOKBACK_HOURS = 24
TOP_N_POSTS = 5

TEMPLATE_VIDEO = Path("assets/satisfying_clips.mp4")
OUTPUT_DIR = Path("output")
STORY_FILE = OUTPUT_DIR / "story_output.txt"
REVIEW_FILE = OUTPUT_DIR / "story_review.json"
AUDIO_FILE = OUTPUT_DIR / "output.wav"
CAPTIONS_FILE = OUTPUT_DIR / "captions.srt"
FINAL_VIDEO = OUTPUT_DIR / "final_video.mp4"

# Folder where generate_scenes() writes its images.
SCENES_DIR = OUTPUT_DIR / "scenes"

# Scene plan written by the planner and read by generate_scenes().
SCENES_FILE = OUTPUT_DIR / "scenes.json"
RAW_SCENES_FILE = OUTPUT_DIR / "raw_scenes_response.json"

# Same speed assumption the planner uses for scene durations.
WORDS_PER_SECOND = 2.5
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}

# Image overlay layout (relative to the template video size).
IMAGE_WIDTH_RATIO = 0.85          # image width as a fraction of video width
IMAGE_X = "(W-w)/2"               # FFmpeg expressions: W/H = video, w/h = image
IMAGE_Y = "(H-h)/2"

# Set to True to burn subtitles into the video.
BURN_SUBTITLES = True

# Story generation (Step 3)
STORY_MODEL = "gemma4:e4b"
NUM_STORY_CANDIDATES = 3
STORY_JUDGE_MODEL = "qwen3:8b"  # use a different model for a more independent judge
TARGET_WORDS = (400, 480)

STORY_SYSTEM_PROMPT = """
You are a short-form fiction writer creating narrated stories for a
short-form video.

Write an original short story based on the given writing prompt.

Requirements:
- Aim for a concise story suitable for a short-form narrated with 300-400 words. Aim for 365.
- Hook the listener in the first sentence.
- Build tension or intrigue, then deliver a clear, satisfying ending
  (a twist, punchline, or emotional payoff).
- Use natural, spoken-style prose suitable for voice narration.
- Keep paragraphs short.
- Do not restate or reference the prompt itself in the story.
- Include a meaningful title.
- Do NOT add "*" (asterisks) on the story to avoid unnecessary/unrelated words to the narration

Return ONLY the story text. No preamble, no explanation, no markdown.
"""

STORY_JUDGE_PROMPT = """
You are a strict judge of short-form narrated fiction.

Score the story from 1 to 10 on each criterion:
- hook: how strong the first sentence is
- tension: how well it builds tension or intrigue
- ending: how satisfying the twist/punchline/emotional payoff is
- narration: how natural it sounds when read aloud
- prompt_fit: how creatively and faithfully it uses the writing prompt

Return ONLY JSON in this exact shape:
{"hook": 0, "tension": 0, "ending": 0, "narration": 0, "prompt_fit": 0}
"""


# ============================================================
# STEP 1: COLLECT REDDIT PROMPTS
# ============================================================

def fetch_candidate_prompts(
    subreddit=SUBREDDIT,
    hours=LOOKBACK_HOURS,
    top_n=TOP_N_POSTS
):
    posts = top_posts_last_n_hours(
        subreddit=subreddit,
        hours=hours,
        top_n=top_n
    )

    candidates = []

    for post in posts:
        candidates.append({
            "id": post.get("id"),
            "author": post.get("author"),
            "reddit_score": post.get("score", 0),
            "prompt": post.get("title")
        })

    return candidates


# ============================================================
# STEP 2: RANK PROMPTS
# ============================================================

def rank_candidates(candidates):
    ranked = []

    for candidate in candidates:
        print(f"Evaluating: {candidate['prompt']}")

        evaluation = evaluate_prompt(candidate["prompt"])
        overall_score = calculate_score(evaluation)

        ranked.append({
            **candidate,
            **evaluation,
            "overall_score": overall_score
        })

    filtered = [
        candidate for candidate in ranked
        if candidate["overall_score"] >= MIN_SCORE
    ]

    filtered.sort(
        key=lambda candidate: candidate["overall_score"],
        reverse=True
    )

    return filtered


# ============================================================
# STEP 3: GENERATE MULTIPLE STORIES AND PICK THE BEST
# ============================================================

def generate_story(prompt):
    response = chat(
        model=STORY_MODEL,
        messages=[
            {"role": "system", "content": STORY_SYSTEM_PROMPT},
            {"role": "user", "content": f"Writing prompt:\n\n{prompt}"}
        ],
        options={"temperature": 0.9}
    )

    return response.message.content.strip()


def judge_story(prompt, story):
    """Return an overall score (0-10) for a story."""
    response = chat(
        model=STORY_JUDGE_MODEL,
        messages=[
            {"role": "system", "content": STORY_JUDGE_PROMPT},
            {
                "role": "user",
                "content": f"Writing prompt:\n{prompt}\n\nStory:\n{story}"
            }
        ],
        format="json",
        options={"temperature": 0.2}
    )

    try:
        scores = json.loads(response.message.content)
        values = [
            float(scores[key])
            for key in ("hook", "tension", "ending", "narration", "prompt_fit")
        ]
        overall = sum(values) / len(values)
    except (json.JSONDecodeError, KeyError, ValueError, TypeError):
        return 0.0

    # Small penalty for missing the target length
    words = len(story.split())
    if not (TARGET_WORDS[0] <= words <= TARGET_WORDS[1]):
        overall -= 0.5

    return round(overall, 2)


def generate_best_story(prompt, n=NUM_STORY_CANDIDATES):
    candidates = []

    for i in range(1, n + 1):
        print(f"\nGenerating story candidate {i}/{n}...")
        story = generate_story(prompt)

        if not story:
            print("  Empty story, skipping.")
            continue

        score = judge_story(prompt, story)
        print(f"  Words: {len(story.split())} | Score: {score}/10")

        candidates.append({"story": story, "score": score})

    if not candidates:
        return None

    best = max(candidates, key=lambda c: c["score"])
    print(f"\nPicked best candidate with score {best['score']}/10")

    return best["story"]


# ============================================================
# STEP 5: GENERATE NARRATION AND SUBTITLES
# ============================================================

def build_narration_text(prompt, story):
    # The Reddit prompt is intentionally NOT narrated; only the story is read.
    return story


def generate_narration_and_captions(story):
    print("\nGenerating voice narration...")

    text_to_speech(story, str(AUDIO_FILE))

    print("Transcribing narration for subtitle timestamps...")

    transcribed_audio = transcribe_audio(str(AUDIO_FILE))

    print("Generating subtitles...")

    generate_srt(transcribed_audio, str(CAPTIONS_FILE), story=story)


# ============================================================
# STEP 6: PLAN AND GENERATE SCENES
# ============================================================

def create_scenes(story):
    """
    Plan scenes from the approved story (saved to SCENES_FILE), then
    generate one image per scene.

    Uses scene_planner's own functions directly, which skips its argparse
    defaults and root-folder file paths.
    """
    print(f"\nPlanning scenes with {SCENE_MODEL}...")

    raw_response = call_ollama(story, SCENE_MODEL)
    RAW_SCENES_FILE.write_text(raw_response, encoding="utf-8")

    plan = parse_and_validate(raw_response)

    SCENES_FILE.write_text(
        json.dumps(plan, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    total = sum(scene["duration_seconds"] for scene in plan["scenes"])
    print(f"Planned {len(plan['scenes'])} scenes (~{total:.0f}s estimated)")

    print("\nGenerating scene images...")
    generate_scenes(SCENES_FILE, SCENES_DIR)


# ============================================================
# STEP 7: OVERLAY SCENE IMAGES ON THE TEMPLATE VIDEO
# ============================================================

def natural_sort_key(path):
    """Sort scene_2.png before scene_10.png."""
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", path.name)
    ]


def find_scene_images():
    if not SCENES_DIR.exists():
        raise FileNotFoundError(
            f"Scenes folder not found: {SCENES_DIR}\n"
            "Update SCENES_DIR in pipeline.py to where generate_scenes() "
            "saves its images."
        )

    images = sorted(
        (p for p in SCENES_DIR.iterdir()
         if p.suffix.lower() in IMAGE_EXTENSIONS),
        key=natural_sort_key
    )

    if not images:
        raise FileNotFoundError(f"No scene images found in {SCENES_DIR}")

    return images


def ffprobe(args):
    result = subprocess.run(
        ["ffprobe", "-v", "error", *args],
        capture_output=True,
        text=True,
        check=True
    )
    return result.stdout.strip()


def get_audio_duration(path):
    return float(ffprobe([
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(path)
    ]))


def get_video_size(path):
    value = ffprobe([
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height",
        "-of", "csv=s=x:p=0",
        str(path)
    ])
    width, height = value.split("x")
    return int(width), int(height)


def escape_subtitle_filter_path(path):
    """
    Escape a path for FFmpeg's subtitles filter.
    This handles common Windows drive-letter and backslash cases.
    """
    value = str(path.resolve()).replace("\\", "/")
    value = value.replace(":", r"\:")
    value = value.replace("'", r"\'")
    value = value.replace(",", r"\,")
    value = value.replace("[", r"\[")
    value = value.replace("]", r"\]")
    return value


def build_scene_timings(image_count, duration, intro_words=0):
    """
    Return a (start, end) pair per image, using the planner's scene
    durations scaled to the real narration length. Falls back to equal
    slices if the scene plan is missing or its scene count doesn't match
    the number of images.
    """
    durations = None

    if SCENES_FILE.exists():
        plan = json.loads(SCENES_FILE.read_text(encoding="utf-8"))
        durations = [float(s["duration_seconds"]) for s in plan["scenes"]]

        if len(durations) != image_count:
            print(
                f"Warning: {len(durations)} planned scenes but "
                f"{image_count} images; using equal timing."
            )
            durations = None

    if durations is None:
        durations = [1.0] * image_count
    elif intro_words:
        # The Reddit prompt is read before the story, so the first scene
        # stays on screen through it.
        durations[0] += intro_words / WORDS_PER_SECOND

    scale = duration / sum(durations)

    timings = []
    cursor = 0.0

    for scene_duration in durations:
        length = scene_duration * scale
        timings.append((cursor, cursor + length))
        cursor += length

    return timings


def assemble_video(intro_words=0):
    if not TEMPLATE_VIDEO.exists():
        raise FileNotFoundError(
            f"Video template not found: {TEMPLATE_VIDEO}\n"
            "Update TEMPLATE_VIDEO in pipeline.py."
        )

    if not AUDIO_FILE.exists():
        raise FileNotFoundError(f"Narration audio not found: {AUDIO_FILE}")

    if BURN_SUBTITLES and not CAPTIONS_FILE.exists():
        raise FileNotFoundError(f"Subtitle file not found: {CAPTIONS_FILE}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    images = find_scene_images()
    duration = get_audio_duration(AUDIO_FILE)
    video_w, _ = get_video_size(TEMPLATE_VIDEO)

    # Even width so libx264 / yuv420p stays happy.
    image_w = int(video_w * IMAGE_WIDTH_RATIO) // 2 * 2

    # Each image is shown for its planned scene duration, scaled to the
    # real narration length.
    timings = build_scene_timings(len(images), duration, intro_words)

    # ---- Inputs: looped template, narration, then each image ----
    command = [
        "ffmpeg",
        "-y",
        "-stream_loop", "-1",
        "-i", str(TEMPLATE_VIDEO),
        "-i", str(AUDIO_FILE),
    ]

    for image in images:
        command += ["-loop", "1", "-i", str(image)]

    # ---- Filter graph: scale images, overlay each in its time slot ----
    parts = []

    for i in range(len(images)):
        parts.append(f"[{i + 2}:v]scale={image_w}:-2[img{i}]")

    previous = "0:v"

    for i, (start, end) in enumerate(timings):
        # Last image stays until the very end.
        if i == len(timings) - 1:
            end = duration + 1
        label = f"v{i}"

        parts.append(
            f"[{previous}][img{i}]overlay=x={IMAGE_X}:y={IMAGE_Y}:"
            f"enable='between(t,{start:.3f},{end:.3f})'[{label}]"
        )
        previous = label

    if BURN_SUBTITLES:
        subtitle_path = escape_subtitle_filter_path(CAPTIONS_FILE)
        parts.append(f"[{previous}]subtitles='{subtitle_path}'[vout]")
    else:
        parts.append(f"[{previous}]null[vout]")

    command += [
        "-filter_complex", ";".join(parts),
        "-map", "[vout]",
        "-map", "1:a:0",
        "-t", f"{duration:.3f}",
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "20",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "192k",
        "-movflags", "+faststart",
        str(FINAL_VIDEO)
    ]

    print(
        f"\nAssembling video: {len(images)} scene images over the template "
        f"({duration:.1f}s total)..."
    )
    subprocess.run(command, check=True)

    print(f"Final video saved to: {FINAL_VIDEO}")


# ============================================================
# MAIN PIPELINE
# ============================================================

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Step 1: Collect prompts
    print(f"Fetching top r/{SUBREDDIT} posts from the last "
          f"{LOOKBACK_HOURS} hours...\n")

    candidates = fetch_candidate_prompts()

    if not candidates:
        print("No posts found. Stopping pipeline.")
        return

    # Step 2: Rank prompts
    print(f"Fetched {len(candidates)} prompts. Ranking with {MODEL}...\n")

    ranked = rank_candidates(candidates)

    print("\n" + "=" * 70)
    print("RANKED WRITING PROMPTS")
    print("=" * 70)

    for rank, candidate in enumerate(ranked, start=1):
        print(
            f"\n#{rank} - Score: {candidate['overall_score']}/10 "
            f"(Reddit score: {candidate['reddit_score']})"
        )
        print(f"Prompt: {candidate['prompt']}")
        print(f"Post ID: {candidate['id']} - by u/{candidate['author']}")

    if not ranked:
        print("\nNo candidates met the minimum prompt score.")
        return

    top = ranked[0]

    print(f"\nSelected prompt: {top['prompt']}")

    # Step 3: Generate multiple stories and pick the best one
    print("\n" + "=" * 70)
    print(f"GENERATING {NUM_STORY_CANDIDATES} STORY CANDIDATES")
    print("=" * 70)

    initial_story = generate_best_story(top["prompt"])

    if not initial_story:
        print("Story generation returned empty text. Stopping pipeline.")
        return

    # Step 4: Judge, critique, and rewrite until approved
    print("\n" + "=" * 70)
    print("REVIEWING AND REFINING STORY")
    print("=" * 70)

    refinement = refine_story(
        prompt=top["prompt"],
        initial_story=initial_story
    )

    # Save the review report, including failed results.
    with REVIEW_FILE.open("w", encoding="utf-8") as file:
        json.dump(refinement, file, indent=4, ensure_ascii=False)

    if not refinement.get("approved", False):
        print(
            "\nStory did not pass the judging criteria. "
            "The pipeline will stop before narration and video assembly."
        )
        print(f"Review report saved to: {REVIEW_FILE}")
        return

    approved_story = refinement["final_story"]

    # Save approved story and Reddit source details.
    with STORY_FILE.open("w", encoding="utf-8") as file:
        file.write(f"Prompt: {top['prompt']}\n")
        file.write(
            f"Source post ID: {top['id']} (u/{top['author']})\n\n"
        )
        file.write(approved_story)

    print(f"\nApproved story saved to: {STORY_FILE}")

    # Step 5: Generate narration and subtitles
    print("\n" + "=" * 70)
    print("GENERATING NARRATION AND SUBTITLES")
    print("=" * 70)

    narration_text = build_narration_text(top["prompt"], approved_story)
    generate_narration_and_captions(narration_text)

    # Step 6: Plan scenes and generate their images
    print("\n" + "=" * 70)
    print("PLANNING SCENES AND GENERATING IMAGES")
    print("=" * 70)

    create_scenes(approved_story)

    # Step 7: Overlay the scene images on the template video
    print("\n" + "=" * 70)
    print("ASSEMBLING FINAL VIDEO")
    print("=" * 70)

    # Words read aloud before the story starts (the Reddit prompt).
    intro_words = len(narration_text.split()) - len(approved_story.split())

    assemble_video(intro_words=max(0, intro_words))

    print("\nPipeline completed successfully!")


if __name__ == "__main__":
    main()
