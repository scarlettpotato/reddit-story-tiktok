"""
generate_scenes.py

Generates one image per scene from a scenes.json file (made by
scene_planner.py) using SDXL-Turbo on CPU.

Long scene prompts are handled with Compel, so the 77-token CLIP limit
does not truncate them.

Usage:
    python generate_scenes.py
    python generate_scenes.py --scenes output/scenes.json --output-dir output/scenes
"""

import argparse
import json
import time
from pathlib import Path

import torch
from compel import Compel, ReturnedEmbeddingsType
from diffusers import AutoPipelineForText2Image

MODEL = "stabilityai/sdxl-turbo"  # swap to "stabilityai/sd-turbo" if RAM runs out

DEFAULT_SCENES_FILE = Path("output/scenes.json")
DEFAULT_OUTPUT_DIR = Path("output/scenes")


def load_scenes(scenes_path: Path) -> list:
    data = json.loads(Path(scenes_path).read_text(encoding="utf-8"))

    scenes = data.get("scenes")
    if not scenes:
        raise RuntimeError(f"No scenes found in {scenes_path}")

    return scenes


def build_encoder(pipe):
    """
    Return a function that turns a prompt into embeddings without the
    77-token truncation. Handles SDXL-Turbo (two text encoders) and
    SD-Turbo (one text encoder).
    """
    if getattr(pipe, "tokenizer_2", None) is not None:
        compel = Compel(
            tokenizer=[pipe.tokenizer, pipe.tokenizer_2],
            text_encoder=[pipe.text_encoder, pipe.text_encoder_2],
            returned_embeddings_type=(
                ReturnedEmbeddingsType.PENULTIMATE_HIDDEN_STATES_NON_NORMALIZED
            ),
            requires_pooled=[False, True],
            truncate_long_prompts=False,
        )

        def encode(prompt):
            conditioning, pooled = compel(prompt)
            return {
                "prompt_embeds": conditioning,
                "pooled_prompt_embeds": pooled,
            }
    else:
        compel = Compel(
            tokenizer=pipe.tokenizer,
            text_encoder=pipe.text_encoder,
            truncate_long_prompts=False,
        )

        def encode(prompt):
            return {"prompt_embeds": compel(prompt)}

    return encode


def generate_scenes(
    scenes_path=DEFAULT_SCENES_FILE,
    output_dir=DEFAULT_OUTPUT_DIR,
    width=512,
    height=512,
    steps=2,
    seed=0,
):
    scenes_path = Path(scenes_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    scenes = load_scenes(scenes_path)

    # Remove images from a previous run so leftovers can't be picked up
    # when the video is assembled.
    for old_image in output_dir.glob("scene_*.png"):
        old_image.unlink()

    print(f"Loading {MODEL}...")
    pipe = AutoPipelineForText2Image.from_pretrained(
        MODEL,
        torch_dtype=torch.float32
    ).to("cpu")

    encode = build_encoder(pipe)

    start_time = time.perf_counter()

    for index, scene in enumerate(scenes, start=1):
        scene_id = int(scene.get("scene_id", index))
        prompt = scene.get("image_prompt")

        if not prompt:
            print(f"Scene {scene_id}: no image_prompt found, skipping.")
            continue

        print(f"\nScene {scene_id}/{len(scenes)}: generating image...")
        print(f"Prompt: {prompt}")

        # A different, repeatable seed per scene.
        generator = torch.Generator("cpu").manual_seed(seed + index)

        image = pipe(
            **encode(prompt),
            num_inference_steps=steps,
            guidance_scale=0.0,  # Turbo models need guidance at 0
            width=width,
            height=height,
            generator=generator,
        ).images[0]

        output_path = output_dir / f"scene_{scene_id:03d}.png"
        image.save(output_path)
        print(f"Saved: {output_path}")

    elapsed_time = time.perf_counter() - start_time

    print("\nAll scenes processed.")
    print(f"Total runtime: {elapsed_time:.2f} seconds")
    print(f"Total runtime: {elapsed_time / 60:.2f} minutes")


def main():
    parser = argparse.ArgumentParser(
        description="Generate images for each scene in a scenes.json file."
    )
    parser.add_argument("--scenes", default=str(DEFAULT_SCENES_FILE))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    generate_scenes(
        scenes_path=args.scenes,
        output_dir=args.output_dir,
        width=args.width,
        height=args.height,
        steps=args.steps,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()