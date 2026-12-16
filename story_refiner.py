
import argparse
import json
import re
import sys
import urllib.request
import urllib.error
from pathlib import Path
from datetime import datetime


# ============================================================
# CONFIGURATION
# ============================================================

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "gemma4:e4b"

MAX_REVISIONS = 3
MIN_SCORE = 7
MIN_AVERAGE = 7.5

CRITERIA = [
    "hook",
    "coherence",
    "emotional_impact",
    "originality",
    "clarity",
    "short_form_suitability"
]


# ============================================================
# OLLAMA API
# ============================================================

def ask_ollama(system_prompt, user_prompt, temperature=0.7):

    payload = {
        "model": MODEL,
        "stream": False,
        "think": False,
        "format": "json",
        "options": {
            "temperature": temperature
        },
        "messages": [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ]
    }

    data = json.dumps(payload).encode("utf-8")

    request = urllib.request.Request(
        OLLAMA_URL,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            result = json.loads(response.read().decode("utf-8"))

        content = result["message"]["content"]

        # Remove accidental markdown formatting
        content = re.sub(r"```(?:json)?", "", content).strip()
        content = content.removesuffix("```").strip()

        return json.loads(content)

    except urllib.error.URLError as e:
        raise RuntimeError(
            f"Could not connect to Ollama. Is it running?\n{e}"
        )

    except (KeyError, json.JSONDecodeError) as e:
        raise RuntimeError(
            f"Could not parse Ollama response: {e}"
        )


# ============================================================
# STORY JUDGE
# ============================================================

def judge_story(prompt, story, revision):

    system_prompt = """
You are a professional short-form fiction editor and story critic.

Your responsibility is to objectively evaluate stories intended
for narrated short-form videos.

You must be critical, consistent, and honest.

Do not give high scores simply because a story is grammatically
correct or follows the original prompt.

Evaluate these six criteria:

1. hook:
   Does the opening immediately capture attention?

2. coherence:
   Is the plot logically consistent? Are events connected?
   Does the ending make sense?

3. emotional_impact:
   Does the story evoke an emotion or create a memorable moment?

4. originality:
   Does the story offer an interesting or unexpected perspective?
   Avoid generic and overused storytelling tropes.

5. clarity:
   Is the writing natural, understandable, and suitable for
   spoken narration?

6. short_form_suitability:
   Is the pacing appropriate for a short narrated video?
   Does the story maintain interest without unnecessary filler?

SCORING:

1-3: Poor
4-5: Below average
6: Acceptable but needs improvement
7-8: Good
9: Excellent
10: Exceptional

Be especially critical of weak hooks, predictable endings,
plot holes, unnecessary exposition, and unnatural dialogue.

Return ONLY valid JSON using this structure:

{
    "scores": {
        "hook": 1,
        "coherence": 1,
        "emotional_impact": 1,
        "originality": 1,
        "clarity": 1,
        "short_form_suitability": 1
    },
    "strengths": [
        "Strength of the story"
    ],
    "weaknesses": [
        "Weakness of the story"
    ],
    "critique": "Detailed explanation of your evaluation",
    "improvements": [
        "Specific actionable improvement"
    ]
}

All scores must be integers between 1 and 10.
Do not rewrite the story.
"""

    user_prompt = f"""
ORIGINAL REDDIT PROMPT:
{prompt}

CURRENT STORY:
{story}

REVISION NUMBER:
{revision}

Evaluate this story according to the judging criteria.
"""

    result = ask_ollama(
        system_prompt,
        user_prompt,
        temperature=0.2
    )

    scores = result.get("scores", {})

    # Validate judge output
    for criterion in CRITERIA:
        if criterion not in scores:
            raise ValueError(f"Judge omitted score: {criterion}")

        score = scores[criterion]

        if not isinstance(score, (int, float)):
            raise ValueError(f"Invalid score for {criterion}")

        if not 1 <= score <= 10:
            raise ValueError(f"Score out of range: {criterion}")

    return result


# ============================================================
# SCORING
# ============================================================

def calculate_results(evaluation):

    scores = evaluation["scores"]

    average = sum(
        scores[c] for c in CRITERIA
    ) / len(CRITERIA)

    lowest_score = min(
        scores[c] for c in CRITERIA
    )

    passed = (
        average >= MIN_AVERAGE
        and lowest_score >= MIN_SCORE
    )

    return {
        "average": round(average, 2),
        "lowest_score": lowest_score,
        "passed": passed
    }


# ============================================================
# STORY REWRITER
# ============================================================

def rewrite_story(prompt, story, evaluation, revision):

    system_prompt = """
You are an experienced fiction writer specializing in
engaging short-form narrated stories.

Your task is to improve an existing story based on feedback
from an independent story judge.

IMPORTANT INSTRUCTIONS:

1. Preserve the original premise and core concept.
2. Address the judge's identified weaknesses.
3. Improve the opening hook whenever necessary.
4. Maintain logical consistency throughout the story.
5. Make emotional moments feel natural, not forced.
6. Avoid unnecessary exposition and filler.
7. Avoid generic storytelling and predictable conclusions.
8. Use natural language suitable for voice narration.
9. Preserve strong elements identified by the judge.
10. Do not include introductions, explanations, titles,
    or commentary outside the story itself.

Do not blindly follow every criticism if it would damage
an existing strength of the story.

Produce a complete rewritten story.

Return ONLY valid JSON:

{
    "story": "The complete rewritten story"
}
"""

    user_prompt = f"""
ORIGINAL REDDIT PROMPT:
{prompt}

PREVIOUS STORY:
{story}

JUDGE SCORES:
{json.dumps(evaluation["scores"], indent=2)}

JUDGE STRENGTHS:
{json.dumps(evaluation["strengths"], indent=2)}

JUDGE WEAKNESSES:
{json.dumps(evaluation["weaknesses"], indent=2)}

DETAILED CRITIQUE:
{evaluation["critique"]}

SUGGESTED IMPROVEMENTS:
{json.dumps(evaluation["improvements"], indent=2)}

REVISION NUMBER:
{revision}

Rewrite the complete story to address the feedback.
"""

    result = ask_ollama(
        system_prompt,
        user_prompt,
        temperature=0.7
    )

    rewritten = result.get("story", "").strip()

    if not rewritten:
        raise ValueError("Rewriter returned an empty story.")

    return rewritten


# ============================================================
# MAIN PIPELINE
# ============================================================

def refine_story(prompt, initial_story):

    story = initial_story
    history = []

    best_story = story
    best_evaluation = None
    best_average = 0

    print("\nStarting story refinement...")
    print(f"Model: {MODEL}")
    print(f"Maximum rewrites: {MAX_REVISIONS}")

    for revision in range(MAX_REVISIONS + 1):

        print("\n" + "=" * 55)
        print(f"STORY EVALUATION - ATTEMPT {revision + 1}")
        print("=" * 55)

        evaluation = judge_story(
            prompt,
            story,
            revision
        )

        results = calculate_results(evaluation)

        average = results["average"]

        print("\nScores:")

        for criterion in CRITERIA:
            score = evaluation["scores"][criterion]
            print(f"  {criterion}: {score}/10")

        print(f"\nAverage score: {average}/10")
        print(f"Passed: {results['passed']}")

        print("\nCritique:")
        print(evaluation["critique"])

        history.append({
            "attempt": revision + 1,
            "story": story,
            "evaluation": evaluation,
            "results": results
        })

        # Keep track of the best version
        if average > best_average:
            best_average = average
            best_story = story
            best_evaluation = evaluation

        # Story passed
        if results["passed"]:

            print("\nSTORY APPROVED!")

            return {
                "approved": True,
                "final_story": story,
                "final_evaluation": evaluation,
                "history": history
            }

        # No more revisions
        if revision == MAX_REVISIONS:
            break

        print("\nStory failed. Rewriting...")
        
        story = rewrite_story(
            prompt,
            story,
            evaluation,
            revision + 1
        )

        print("Rewrite completed.")

    print("\nMaximum revisions reached.")
    print("No story passed all judging criteria.")

    return {
        "approved": False,
        "final_story": best_story,
        "final_evaluation": best_evaluation,
        "history": history
    }


# ============================================================
# SAVE RESULTS
# ============================================================

def save_results(result, output_dir):

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save the best story
    story_path = output_dir / "final_story.txt"

    story_path.write_text(
        result["final_story"],
        encoding="utf-8"
    )

    # Save the complete evaluation history
    report_path = output_dir / "story_review.json"

    report = {
        "approved": result["approved"],
        "model": MODEL,
        "timestamp": datetime.now().isoformat(),
        "final_evaluation": result["final_evaluation"],
        "history": result["history"]
    }

    report_path.write_text(
        json.dumps(report, indent=4, ensure_ascii=False),
        encoding="utf-8"
    )

    print("\n" + "=" * 55)
    print("RESULTS SAVED")
    print("=" * 55)

    print(f"Story: {story_path}")
    print(f"Report: {report_path}")
    print(f"Approved: {result['approved']}")


# ============================================================
# ENTRY POINT
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Iterative AI Story Judge and Rewriter"
    )

    parser.add_argument(
        "--prompt",
        required=True,
        help="Path to the original Reddit prompt"
    )

    parser.add_argument(
        "--story",
        required=True,
        help="Path to the initially generated story"
    )

    parser.add_argument(
        "--output",
        default="output/story_review",
        help="Directory for refinement results"
    )

    args = parser.parse_args()

    prompt = Path(args.prompt).read_text(encoding="utf-8")
    story = Path(args.story).read_text(encoding="utf-8")

    if not prompt.strip() or not story.strip():
        raise ValueError("Prompt and story files cannot be empty.")

    result = refine_story(prompt, story)

    save_results(result, args.output)

    # Exit code 2 means human intervention is needed
    if not result["approved"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
