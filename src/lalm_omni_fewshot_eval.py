import pandas as pd
import torch

from sklearn.metrics import accuracy_score, f1_score
from lalm_omni_fewshot import predire_fewshot
import lalm_omni_clean as base

LABELS = ["anger", "disgust", "fear", "happy", "neutral", "sad"]


def main():
    output_dir = base.RESULTS_DIR / "fewshot_experiments"
    output_dir.mkdir(parents=True, exist_ok=True)

    baseline = pd.read_csv(
        base.RESULTS_DIR / "prompt_experiments/p0_val_30.csv"
    )

    exemples = pd.read_csv(
        base.PROJECT_ROOT / "configs/omni_fewshot_examples.csv"
    )

    prompt = base.PROMPT_PATH.read_text(encoding="utf-8")

    df = pd.read_csv(base.SPLITS_PATH)

    assert len(baseline) == 180
    assert baseline["filename"].is_unique
    assert set(baseline["filename"]).issubset(
        set(df[df["split"] == "val"]["filename"])
    )
    assert set(exemples["filename"]).issubset(
        set(df[df["split"] == "train"]["filename"])
    )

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

    def calculer_metrics(res, shot):
        return {
            "shot_per_class": shot,
            "n_examples": shot * 6,
            "n": len(res),
            "accuracy": accuracy_score(
                res["vraie_emotion"], res["prediction"]
            ),
            "macro_f1": f1_score(
                res["vraie_emotion"],
                res["prediction"],
                labels=LABELS,
                average="macro",
                zero_division=0
            ),
            "validity": res["sortie_valide"].mean(),
            "neutral_rate": (res["prediction"] == "neutral").mean(),
            "mean_latency_s": res["latence_s"].mean(),
        }

    metrics.append(calculer_metrics(baseline, 0))

    for shot in [1, 2, 3]:
        demonstrations = exemples[exemples["shot"] <= shot]

        print(f"\nEvaluation {shot}-shot par classe", flush=True)

        predire_fewshot(
            base.AUDIO_DIR / baseline.iloc[0]["filename"],
            prompt, demonstrations, processor, model
        )

        rows = []

        for i, row in enumerate(baseline.itertuples(), start=1):
            raw, latency = predire_fewshot(
                base.AUDIO_DIR / row.filename,
                prompt,
                demonstrations,
                processor,
                model,
            )

            result = base.verifier_reponse(raw)
            valid = bool(result["sortie_valide"])
            pred = result["etiquette"] if valid else "invalid"

            rows.append({
                "filename": row.filename,
                "vraie_emotion": row.vraie_emotion,
                "reponse_brute": raw,
                "prediction": pred,
                "sortie_valide": valid,
                "latence_s": latency,
            })

            if i % 30 == 0 or i == len(baseline):
                print(f"{shot}-shot : {i}/{len(baseline)}", flush=True)

        res = pd.DataFrame(rows)

        res.to_csv(
            output_dir / f"fewshot_{shot}_val.csv",
            index=False
        )

        score = calculer_metrics(res, shot)
        metrics.append(score)
        print(score, flush=True)

        pd.DataFrame(metrics).to_csv(
            output_dir / "fewshot_metrics_val.csv",
            index=False
        )

    print("\nRESULTATS FINAUX")
    print(pd.DataFrame(metrics).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
