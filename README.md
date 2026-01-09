AestheTech: Prompt-to-Music Generation

Live Demo: https://huggingface.co/spaces/madhavlata/aesthetech-music-gen

1. Project Overview

AestheTech is a generative AI application that creates original music clips from natural language text prompts. It is a tool for mood-based creative music and soundscape generation, allowing a user to describe an abstract feeling, genre, or scene (e.g., "a calm meditation soundscape" or "energetic 80s synth-pop") and receive a novel, AI-generated audio clip in return.

This project is the final practical prototype (Deliverable 2) for the DES646: AI/ML for Designers course, submitted by Team AestheTech.

The system is built in Python and leverages a state-of-the-art text-to-music model, facebook/musicgen-small (300M parameters), deployed via the gradio library on a Hugging Face Space.

2. Team Members

Madhav Lata (220597)

Punam Singh (220835)

Shiuli Kumar (221010)

Yeleena Vimal (221229)

3. Features

Text-to-Music Generation: Core functionality to synthesize music from text.

User-Controlled Duration: A slider allows the user to set the desired audio length (from 2 to 30 seconds).

Simple Web Interface: A clean, intuitive UI automatically built with gradio.

Example Prompts: Provides users with a starting point to understand the model's capabilities (e.g., "Calm meditation music," "Energetic workout beat").

Zero-Cost Deployment: The entire application is hosted and runs on the free tier of Hugging Face Spaces.

4. How It Works: Technical Pipeline

The entire application is contained in a single app.py script. The pipeline executes as follows:

Interface (Gradio): A user enters a prompt (string) and duration_seconds (int) into the Gradio UI and clicks "Submit."

API Call (Gradio): Gradio packages these inputs and calls the main generate_music function.

Initialization: The script loads the facebook/musicgen-small model and its AutoProcessor from transformers onto the available hardware (ideally a GPU, cuda:0).

Input Processing: The processor tokenizes the text prompt into a format the T5 text encoder (part of MusicGen) can understand.

Parameter Calculation: A key step is converting the user's duration_seconds into the model's max_new_tokens parameter. We identified the model's token rate as 50 Hz, so the formula is max_new_tokens = int(duration_seconds * 50).

AI Inference: The model.generate() function is called.

**inputs: The tokenized prompt.

do_sample=True: Enables creative, non-deterministic outputs.

guidance_scale=3: A tuned parameter that balances prompt adherence with musical creativity.

max_new_tokens: The calculated length of the audio.

Post-Processing: The model's output (a 32-bit float PyTorch tensor) is converted:

Moved from GPU to CPU (.cpu()).

Converted to a NumPy array (.numpy()).

Normalized and cast to a 16-bit PCM format (.astype(np.int16)), which is the standard for .wav files.

Return Output: The function returns the audio as a (sampling_rate, numpy_array) tuple.

Frontend Display (Gradio): Gradio automatically interprets this tuple and renders a playable audio component in the UI for the user.

5. Deployment & Installation

This project is designed to be deployed on Hugging Face Spaces.

A. Key Files

app.py: The main Python script containing all backend logic and the Gradio interface.

requirements.txt: A list of all Python dependencies required to run the app.

B. Dependencies (requirements.txt)

torch
transformers
gradio
scipy
numpy


C. Deployment to Hugging Face Spaces (Recommended)

Create a free Hugging Face account.

Create a new Space.

Select the Gradio SDK.

CRITICAL: Under "Hardware," select a GPU (e.g., "T4 - small"). The "CPU basic" hardware is too slow to run this 300M parameter model and will result in 3-5+ minute loading times or timeouts.

Upload your app.py and requirements.txt files to the Space.

The Space will automatically build the environment and launch the app.

D. Running Locally (for Development)

Ensure you have Python 3.8+ and git installed.

Clone this repository (or just download the files).

Create a virtual environment:

python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate


Install the dependencies:

pip install -r requirements.txt


Run the application:

python app.py


The script will output a local URL (e.g., http://127.0.0.1:7860). Open this URL in your web browser.
(Note: This requires a powerful local machine, preferably with a NVIDIA GPU and CUDA installed.)