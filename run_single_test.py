import math
import torch
import soundfile as sf
from diffusers import AudioLDM2Pipeline
from transformers import GPT2LMHeadModel

device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Using device: {device}")

repo_id = "cvssp/audioldm2"
lm = GPT2LMHeadModel.from_pretrained(repo_id, subfolder="language_model", local_files_only=True)
pipe = AudioLDM2Pipeline.from_pretrained(
    repo_id,
    language_model=lm,
    torch_dtype=torch.float32,
    local_files_only=True,
).to(device)


def get_dynamic_cfg(step_idx, total_steps, schedule_type="cosine_decay", w_min=1.5, w_max=6.0):
    p = step_idx / max(total_steps - 1, 1)
    if schedule_type == "constant_low":
        return w_min
    elif schedule_type == "constant_high":
        return w_max
    elif schedule_type == "linear_decay":
        return w_max - (w_max - w_min) * p
    elif schedule_type == "cosine_decay":
        return w_min + 0.5 * (w_max - w_min) * (1 + math.cos(math.pi * p))
    elif schedule_type == "inverse_increase":
        return w_min + (w_max - w_min) * p
    else:
        raise ValueError(f"Unknown schedule_type: {schedule_type}")


@torch.no_grad()
def generate_with_dynamic_cfg(
    prompt,
    negative_prompt="low quality, distortion",
    num_inference_steps=50,
    audio_length_in_s=6.0,
    seed=2026,
    schedule_type="cosine_decay",
    w_min=1.5,
    w_max=6.0,
):
    generator = torch.Generator(device=device).manual_seed(seed)
    prompt_embeds, attention_mask, generated_prompt_embeds = pipe.encode_prompt(
        prompt=prompt,
        device=device,
        num_waveforms_per_prompt=1,
        do_classifier_free_guidance=True,
        negative_prompt=negative_prompt,
    )
    pipe.scheduler.set_timesteps(num_inference_steps, device=device)

    # 时长修复关键：不要再手动 // pipe.vae_scale_factor，prepare_latents 内部会自动换算
    height = int(round(audio_length_in_s * 100))
    latents = pipe.prepare_latents(
        batch_size=1,
        num_channels_latents=pipe.unet.config.in_channels,
        height=height,
        dtype=prompt_embeds.dtype,
        device=device,
        generator=generator,
    )

    for i, t in enumerate(pipe.scheduler.timesteps):
        w = get_dynamic_cfg(i, num_inference_steps, schedule_type, w_min, w_max)
        latent_input = pipe.scheduler.scale_model_input(torch.cat([latents] * 2), t)
        noise_pred = pipe.unet(
            latent_input,
            t,
            encoder_hidden_states=generated_prompt_embeds,
            encoder_hidden_states_1=prompt_embeds,
            encoder_attention_mask_1=attention_mask,
            return_dict=False,
        )[0]
        uncond, text = noise_pred.chunk(2)
        noise_pred = uncond + w * (text - uncond)
        latents = pipe.scheduler.step(noise_pred, t, latents, return_dict=False)[0]

    latents = (1 / pipe.vae.config.scaling_factor) * latents
    mel = pipe.vae.decode(latents).sample
    audio = pipe.mel_spectrogram_to_waveform(mel)[0].cpu().numpy()
    return audio


if __name__ == "__main__":
    test_prompt = "A clear acoustic guitar playing a warm fingerpicking melody with heavy rain in the background"
    strategies = [
        "constant_low",
        "constant_high",
        "linear_decay",
        "cosine_decay",
        "inverse_increase",
    ]
    for mode in strategies:
        print(f"正在生成: {mode} ...")
        wav = generate_with_dynamic_cfg(
            prompt=test_prompt,
            negative_prompt="low quality, distorted, clipping, harsh",
            audio_length_in_s=6.0,
            seed=2026,
            schedule_type=mode,
            w_min=1.5,
            w_max=6.0,
        )
        out_name = f"gr_{mode}.wav"
        sf.write(out_name, wav, samplerate=16000)
        print(f"  -> 已保存: {out_name} (实际时长: {len(wav)/16000:.2f} 秒)")
