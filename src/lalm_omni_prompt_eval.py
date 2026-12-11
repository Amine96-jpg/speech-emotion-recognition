import argparse
import pandas as pd
import torch

from sklearn.metrics import accuracy_score, f1_score
import lalm_omni_clean as base

LABELS = ["anger", "disgust", "fear", "happy", "neutral", "sad"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-class", type=int, default=30)
    args = parser.parse_args()

    df = pd.read_csv(base.SPLITS_PATH)
    val = df[df["split"] == "val"].copy()

    val = pd.concat([
        val[val["label"] == label].sample(
            n=min(args.per_class, len(val[val["label"] == label])),
            random_state=42
        )
        for label in LABELS
    ]).sort_values("filename").reset_index(drop=True)

    print("Distribution validation :")
    print(val["label"].value_counts())

    prompt_dir = base.PROJECT_ROOT / "configs" / "omni_prompts"

    output_dir = base.RESULTS_DIR / "prompt_experiments"
    output_dir.mkdir(parents=True, exist_ok=True)

    for filename in val["filename"]:
        if not (base.AUDIO_DIR / filename).is_file():
            raise FileNotFoundError(filename)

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

    metrics = []

    for prompt_id in ["p0", "p1", "p2", "p3"]:
        prompt = (prompt_dir / f"{prompt_id}.txt").read_text(
            encoding="utf-8"
        )

        print(f"\nEvaluation du prompt {prompt_id}", flush=True)

        base.predire(
            base.AUDIO_DIR / val.iloc[0]["filename"],
            prompt, processor, model
        )

        rows = []

        for i, row in enumerate(val.itertuples(), start=1):
            raw, latency = base.predire(
                base.AUDIO_DIR / row.filename,
                prompt, processor, model
            )

            result = base.verifier_reponse(raw)
            valid = bool(result["sortie_valide"])
            pred = result["etiquette"] if valid else "invalid"

            rows.append({
                "filename": row.filename,
                "vraie_emotion": row.label,
                "reponse_brute": raw,
                "prediction": pred,
                "sortie_valide": valid,
                "latence_s": latency,
            })

            if i % 30 == 0 or i == len(val):
                print(f"{prompt_id}: {i}/{len(val)}", flush=True)

        res = pd.DataFrame(rows)

        res.to_csv(
            output_dir / f"{prompt_id}_val_{args.per_class}.csv",
            index=False
        )

        score = {
            "prompt": prompt_id,
            "n": len(res),
            "accuracy": accuracy_score(
                res["vraie_emotion"], res["prediction"]
            ),
            "macro_f1": f1_score(
                res["vraie_emotion"], res["prediction"],
                labels=LABELS,
                average="macro",
                zero_division=0
            ),
            "validity": res["sortie_valide"].mean(),
            "neutral_rate": (res["prediction"] == "neutral").mean(),
            "mean_latency_s": res["latence_s"].mean(),
        }

        metrics.append(score)
        print(score, flush=True)

        pd.DataFrame(metrics).to_csv(
            output_dir / f"prompt_metrics_val_{args.per_class}.csv",
            index=False
        )

    print("\nRESULTATS FINAUX")
    print(pd.DataFrame(metrics).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
