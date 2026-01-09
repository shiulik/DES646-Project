# This file MUST be named app.py and hosted on Hugging Face Spaces

# 1. Install all necessary libraries
# (Hugging Face Spaces will automatically do this from requirements.txt, 
# or you can just let it install based on the imports)
# Make sure your Space's requirements.txt includes:
# gradio
# torch
# transformers

import gradio as gr
import torch
from transformers import AutoProcessor, AutoModelForTextToWaveform
import scipy.io.wavfile as wavfile
import numpy as np

# 2. Load the pre-trained AI model
# We use "musicgen-small" as it's the most efficient for free-tier hardware.
# This will be downloaded by the Hugging Face Space the first time it runs.
print("Loading model... This might take a few minutes on first boot.")
processor = AutoProcessor.from_pretrained("facebook/musicgen-small")
model = AutoModelForTextToWaveform.from_pretrained("facebook/musicgen-small")

# Use GPU (CUDA) if available in the Space, otherwise CPU
device = "cuda:0" if torch.cuda.is_available() else "cpu"
model.to(device)
print(f"Model loaded and running on {device}.")

# 3. Define the generation function
def generate_music(prompt, duration_seconds):
    """
    This function takes a text prompt and duration, and returns generated audio.
    """
    try:
        print(f"Received prompt: {prompt}, Duration: {duration_seconds}s")
        
        # Process the text prompt
        inputs = processor(
            text=[prompt],
            padding=True,
            return_tensors="pt"
        ).to(device)
        
        # Calculate max new tokens based on duration
        # The model generates at 50 tokens/second (for 24kHz audio)
        # We limit duration to 30s to avoid overloading free hardware.
        max_duration = 30
        if duration_seconds > max_duration:
            duration_seconds = max_duration
            
        max_new_tokens = int(duration_seconds * 50) 

        # Generate the audio waveform
        audio_values = model.generate(
            **inputs, 
            do_sample=True, 
            guidance_scale=3, 
            max_new_tokens=max_new_tokens
        )
        
        # Get the audio waveform as a NumPy array
        sampling_rate = model.config.audio_encoder.sampling_rate
        audio_numpy = audio_values.cpu().numpy().squeeze()
        
        # Ensure it's 1D
        if audio_numpy.ndim > 1:
            audio_numpy = audio_numpy[0]
            
        # Normalize the audio to 16-bit PCM range
        audio_numpy = (audio_numpy * 32767).astype(np.int16)

        print(f"Generation complete. Sample rate: {sampling_rate}, Shape: {audio_numpy.shape}")
        
        # Return the audio (sampling_rate, numpy_array)
        return (sampling_rate, audio_numpy)

    except Exception as e:
        print(f"Error generating audio: {e}")
        return (None, None) # Return empty on error

# 4. Create the Gradio Interface
# This builds the web UI and the API endpoint automatically.
title = "AestheTech: Prompt-to-Music Generation"
description = """
From DES646 Project by Team AestheTech. 
Enter a text prompt to generate a music clip using the MusicGen-Small model. 
This is a true generative AI, not limited by keywords.
"""

# Define the inputs and outputs
prompt_input = gr.Textbox(
    label="Your Creative Prompt", 
    placeholder="e.g., 'An energetic 80s synth-pop beat with a catchy melody'"
)
duration_input = gr.Slider(
    minimum=2, 
    maximum=30, 
    value=10, 
    step=1, 
    label="Generation Duration (seconds)"
)
audio_output = gr.Audio(label="Generated Music", type="numpy")

# Launch the interface
iface = gr.Interface(
    fn=generate_music,
    inputs=[prompt_input, duration_input],
    outputs=[audio_output],
    title=title,
    description=description,
    allow_flagging="never",
    examples=[
        ["Calm meditation music with a flowing river soundscape", 15],
        ["Energetic workout beat, 120 bpm", 10],
        ["Spooky, eerie drone with a distant bell", 12],
    ]
)

if __name__ == "__main__":
    iface.launch()
