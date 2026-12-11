import pandas as pd
import torch
import librosa
import time

import lalm_omni_clean as base


def predire_fewshot(fichier_audio, prompt, exemples, processor, model):
    conversation = []
    audios = []
    sr = processor.feature_extractor.sampling_rate

    for exemple in exemples.itertuples():
        path = base.AUDIO_DIR / exemple.filename

        conversation.append({
            "role": "user",
            "content": [
                {"type": "audio", "audio": str(path)},
                {"type": "text", "text": prompt},
            ],
        })

        conversation.append({
            "role": "assistant",
            "content": [
                {"type": "text", "text": exemple.label}
            ],
        })

        audio, _ = librosa.load(path, sr=sr)
        audios.append(audio)

    conversation.extend(
        base.preparer_conversation(fichier_audio, prompt)
    )

    audio, _ = librosa.load(fichier_audio, sr=sr)
    audios.append(audio)

    texte = processor.apply_chat_template(
        conversation,
        add_generation_prompt=True,
        tokenize=False,
    )

    inputs = processor(
        text=texte,
        audio=audios,
        return_tensors="pt",
        padding=True,
    ).to("cuda:0").to(torch.bfloat16)

    torch.cuda.synchronize()
    debut = time.perf_counter()

    with torch.inference_mode():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=5,
            do_sample=False,
            eos_token_id=processor.tokenizer.eos_token_id,
            pad_token_id=processor.tokenizer.pad_token_id,
            use_cache=True,
        )

    torch.cuda.synchronize()
    latence = time.perf_counter() - debut

    generated_ids = generated_ids[:, inputs.input_ids.size(1):]

    reponse = processor.batch_decode(
        generated_ids,
        skip_special_tokens=True,
    )[0]

    return reponse, latence


def main():
    exemples = pd.read_csv(
        base.PROJECT_ROOT / "configs/omni_fewshot_examples.csv"
    )

    df = pd.read_csv(base.SPLITS_PATH)
    val = df[df["split"] == "val"]

    prompt = base.PROMPT_PATH.read_text(encoding="utf-8")

    processor = base.Qwen2_5OmniProcessor.from_pretrained(
        base.MODEL_ID,
        revision=base.REVISION,
        local_files_only=True,
    )

    model = base.Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        base.MODEL_ID,
        revision=base.REVISION,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map="auto",
        max_memory={0: "36GiB", "cpu": "24GiB"},
        attn_implementation="sdpa",
    )
    model.eval()

    exemple_test = val[val["label"] == "anger"].iloc[0]

    for shot in [1, 2, 3]:
        demonstrations = exemples[exemples["shot"] <= shot]

        print(f"\nTest {shot}-shot par classe", flush=True)
        print(f"Demonstrations : {len(demonstrations)}")

        torch.cuda.reset_peak_memory_stats()

        raw, latency = predire_fewshot(
            base.AUDIO_DIR / exemple_test["filename"],
            prompt,
            demonstrations,
            processor,
            model,
        )

        print("Emotion réelle :", exemple_test["label"])
        print("Réponse brute :", repr(raw))
        print("Validation :", base.verifier_reponse(raw))
        print(f"Latence : {latency:.2f} s")
        print(
            "Pic mémoire GPU :",
            round(torch.cuda.max_memory_allocated() / 1024**3, 2),
            "GiB"
        )


if __name__ == "__main__":
    main()
