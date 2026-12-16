import re
from difflib import SequenceMatcher


def format_timestamp(seconds):
    """Convert seconds into SRT timestamp format."""

    milliseconds = int(round(seconds * 1000))

    hours = milliseconds // 3_600_000
    milliseconds %= 3_600_000

    minutes = milliseconds // 60_000
    milliseconds %= 60_000

    seconds = milliseconds // 1_000
    milliseconds %= 1_000

    return f"{hours:02}:{minutes:02}:{seconds:02},{milliseconds:03}"


def _norm(word):
    return re.sub(r"[^a-z0-9]", "", word.lower())


def _story_tokens(text):
    """Whitespace tokens keeping original punctuation/case; symbol-only
    tokens (dashes, ellipses) are glued to the previous word."""
    tokens = []
    for tok in text.replace("\u2014", "\u2014 ").split():
        if _norm(tok) or not tokens:
            tokens.append(tok)
        else:
            tokens[-1] += tok
    return tokens


def align_segments_to_story(whisper_results, story):
    """
    Return one text string per segment, using the story's own wording.
    Whisper's words are aligned to the story's words, so mishearings
    (e.g. "lich" -> "lick") never reach the subtitles. Segment timing is
    left untouched.
    """
    whisper_words = []  # (segment_index, normalized word)
    for i, segment in enumerate(whisper_results):
        for w in segment["text"].split():
            if _norm(w):
                whisper_words.append((i, _norm(w)))

    story_words = _story_tokens(story)
    story_norm = [_norm(w) for w in story_words]
    assigned = [[] for _ in whisper_results]

    if not whisper_words:
        return [seg["text"].strip() for seg in whisper_results]

    matcher = SequenceMatcher(
        None, [w for _, w in whisper_words], story_norm, autojunk=False
    )

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                assigned[whisper_words[i1 + k][0]].append(story_words[j1 + k])
        elif tag == "replace":
            n_w, n_s = i2 - i1, j2 - j1
            for k in range(n_s):
                src = i1 + min(n_w - 1, k * n_w // n_s)
                assigned[whisper_words[src][0]].append(story_words[j1 + k])
        elif tag == "insert":
            # Story words Whisper missed: attach to the previous segment.
            src = max(0, min(i1, len(whisper_words)) - 1)
            for j in range(j1, j2):
                assigned[whisper_words[src][0]].append(story_words[j])
        # "delete": extra Whisper words not in the story are dropped.

    return [" ".join(words) for words in assigned]


def generate_srt(whisper_results, output_file, story=None):
    """
    Generate an SRT subtitle file from Whisper results.

    If `story` is given, the subtitle text comes from the story and Whisper
    is used only for timing.
    """

    if story:
        texts = align_segments_to_story(whisper_results, story)
    else:
        texts = [segment["text"] for segment in whisper_results]

    index = 0

    with open(output_file, "w", encoding="utf-8") as file:

        for segment, text in zip(whisper_results, texts):

            if not text.strip():
                continue

            index += 1

            start = format_timestamp(segment["start"])
            end = format_timestamp(segment["end"])

            file.write(f"{index}\n")
            file.write(f"{start} --> {end}\n")
            file.write(f"{text.strip()}\n\n")

    print(f"Captions saved to {output_file}")
