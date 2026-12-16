
> **Note:** This project was intentionally developed as an experiment in **AI code generation and vibe coding**. The goal was to explore how effectively AI tools could assist with designing, implementing, debugging, and iterating on a complete end-to-end application, while using the project as a practical test of AI-assisted software development.


# Reddit Story → Short-Form Video Pipeline

An automated Python pipeline that turns writing prompts from Reddit into short-form narrated videos for platforms such as TikTok and YouTube Shorts.

The project uses local AI models for story generation and evaluation, text-to-speech for narration, speech-to-text for caption timing, and FFmpeg for video assembly.

## Project Pipeline

```text
Reddit Writing Prompt
        ↓
Prompt Collection
        ↓
Prompt Evaluation & Ranking
        ↓
Story Generation
        ↓
Story Planning / Scene Breakdown
        ↓
AI-Generated Scene Images
        ↓
Text-to-Speech Narration
        ↓
Speech-to-Text / Timestamps
        ↓
Captions
        ↓
FFmpeg Video Assembly
        ↓
Short-Form Video
```

## Features

* Collects writing prompts for story generation
* Evaluates prompts based on:

  * Hook potential
  * Narrative quality
  * Emotional impact
  * Clarity
  * Novelty
  * Short-form video potential
  * Platform suitability
* Generates original stories using a local LLM through Ollama
* Converts stories into scenes suitable for visual generation
* Generates narration using text-to-speech
* Generates timestamps for captions
* Creates burned-in captions
* Combines narration, visuals, and captions into a 9:16 video using FFmpeg

## AI Models

The project currently uses:

* **Ollama** for local LLM inference
* **Qwen3 8B** for prompt evaluation and story generation
* **Kokoro TTS** for narration
* **Whisper / faster-whisper** for speech transcription and timestamps

The exact models and components may change as the project is refined.

## Requirements

* Python 3.10+
* Ollama
* FFmpeg
* Git
* Sufficient system resources for running local AI models

### Python Dependencies

Install the required packages with:

```bash
pip install -r requirements.txt
```

## Ollama Setup

Install Ollama and download the required model:

```bash
ollama pull qwen3:8b
```

Verify that Ollama is running:

```bash
ollama list
```

## Project Structure

```text
reddit-story-tiktok/
│
├── src/
│   ├── ...
│
├── data/
│   ├── ...
│
├── output/
│   ├── ...
│
├── logs/
│   ├── ...
│
├── pipeline.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Running the Pipeline

Activate the virtual environment:

### Windows

```bash
.venv\Scripts\activate
```

Then run the pipeline:

```bash
python pipeline.py
```

The generated files are placed in the appropriate `output/` directories.

## Video Format

The target format is vertical short-form video:

* Resolution: **1080 × 1920**
* Aspect ratio: **9:16**
* Duration: approximately **60–120 seconds**
* Narrated story
* Scene-based visuals
* Burned-in captions

## Project Goal

The primary goal of this project is to build a practical AI-powered content generation pipeline and use it as a portfolio project demonstrating skills in:

* Python automation
* Generative AI
* Local LLMs
* AI-assisted content generation
* Text-to-speech
* Speech-to-text
* Video processing
* Prompt engineering
* Pipeline automation

Content publishing and monetization are secondary goals.

## Current Status

The core pipeline is functional, with the main components connected from story generation through video rendering.

Current development is focused on improving **story quality and cohesion**, particularly:

* Stronger story structure
* More coherent progression between scenes
* Better prose
* More consistent character and setting details
* Better scene planning
* More engaging short-form storytelling

## Disclaimer

This project is intended primarily as a technical and portfolio project. Automated content generation and publishing should comply with the terms and policies of the platforms and services being used.
