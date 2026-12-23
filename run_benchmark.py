import os
import csv
import torch
import librosa
import numpy as np
import soundfile as sf
from transformers import ClapModel, ClapProcessor
from run_single_test import generate_with_dynamic_cfg, device

TEST_PROMPTS = [
    "A warm acoustic guitar fingerpicking melody with soft rain in the background",
    "Solo grand piano playing a slow melancholic jazz ballad in a quiet room",
    "Crisp footsteps walking on dry autumn leaves in a forest",
    "Heavy thunderstorm with rolling thunder and pouring rain on a tin roof",
    "Electronic synthwave bassline with punchy analog drum machine beats",
    "A cello playing deep sustained notes with natural concert hall reverb",
    "Ocean waves crashing gently onto a sandy beach with seagulls calling",
    "Busy coffee shop ambience with espresso machine steam and soft chatter",
    "Fast acoustic drum solo with crisp snare and shimmering hi-hat cymbals",
    "Ambient drone pad with warm analog tape saturation and subtle vinyl crackle",
]

STRATEGIES = [
    "constant_low",
    "constant_high",
    "linear_decay",
    "cosine_decay",
    "inverse_increase",
]

print("Loading CLAP evaluation model...")
clap_id = "laion/clap-htsat-unfused"
clap_processor = ClapProcessor.from_pretrained(clap_id)
clap_model = ClapModel.from_pretrained(clap_id).to(device)
clap_model.eval()

@torch.no_grad()
def compute_clap_score(audio_16k, prompt):

    audio_48k = librosa.resample(audio_16k, orig_sr=16000, target_sr=48000)
    inputs = clap_processor(text=[prompt], audios=[audio_48k], return_tensors="pt", sampling_rate=48000, padding=True).to(device)
    outputs = clap_model(**inputs)

    audio_emb = outputs.audio_embeds / outputs.audio_embeds.norm(dim=-1, keepdim=True)
    text_emb = outputs.text_embeds / outputs.text_embeds.norm(dim=-1, keepdim=True)
    return (audio_emb @ text_emb.T).item()

def compute_acoustic_metrics(audio_16k, sr=16000):

    flatness = float(np.mean(librosa.feature.spectral_flatness(y=audio_16k)))

    stft = np.abs(librosa.stft(audio_16k)) ** 2
    freqs = librosa.fft_frequencies(sr=sr)
    high_band = stft[(freqs >= 4000) & (freqs <= 8000), :].sum()
    total_energy = stft.sum() + 1e-8
    high_freq_ratio = float(high_band / total_energy)
    return flatness, high_freq_ratio


os.makedirs("outputs", exist_ok=True)
rows = []

for idx, prompt in enumerate(TEST_PROMPTS):
    print(f"\n[{idx+1}/{len(TEST_PROMPTS)}] Prompt: {prompt}")
    for strat in STRATEGIES:
        wav = generate_with_dynamic_cfg(
            prompt=prompt,
            num_inference_steps=50,
            audio_length_in_s=6.0,
            seed=100 + idx,
            schedule_type=strat,
        )
        out_path = f"outputs/p{idx}_{strat}.wav"
        sf.write(out_path, wav, samplerate=16000)
        
        clap_s = compute_clap_score(wav, prompt)
        flatness, hf_ratio = compute_acoustic_metrics(wav)
        
        rows.append({
            "prompt_id": idx,
            "prompt": prompt,
            "strategy": strat,
            "clap_score": round(clap_s, 4),
            "spectral_flatness": round(flatness, 6),
            "high_freq_ratio": round(hf_ratio, 4),
        })
        print(f"  -> {strat:16s} | CLAP: {clap_s:.4f} | HF_Ratio: {hf_ratio:.4f}")

with open("results.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print("\nAll experiments finished! Saved to results.csv.")