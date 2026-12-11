#!/usr/bin/env python
# coding: utf-8
import torch
import pandas as pd
import random
import numpy as np
import argparse

from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

from transformers import Wav2Vec2Processor, AutoModelForAudioClassification, TrainingArguments, Trainer, EarlyStoppingCallback
from torch.utils.data import Dataset, DataLoader
import torchaudio

import soundfile

import wandb

import sys
from pathlib import Path

try:
    base_dir = Path(__file__).resolve().parent
except NameError:
    base_dir = Path.cwd()

sys.path.append(str(base_dir.parent))

from configs.labels import LABEL_TO_ID, ID_TO_LABEL, NUM_LABELS
from src.noise_utils import add_noise_at_snr

import matplotlib.pyplot as plt
import seaborn as sns


def get_args():
    parser = argparse.ArgumentParser(description="Wav2Vec2")

    # Training
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_noise_train", action="store_true", default=False)
    parser.add_argument("--model_path", type=str, default="../models/Wav2Vec2/best_noise_model")
    parser.add_argument("--no_train", action="store_true", default=False)
    parser.add_argument("--snr", type=int, default=10)
    parser.add_argument("--test_snr_only", action="store_true", default=False)

    # WandB
    parser.add_argument("--wandb_project", type=str, default="emotion-recognition")
    parser.add_argument("--wandb_run_name", type=str, default="Wav2Vec2")
    parser.add_argument("--no_wandb", action="store_true", default=False)

    return parser.parse_args()



class CremaDDatasetTrain(Dataset):
    def __init__(self, df, df_noise, processor, no_noise_train=False):
        self.df = df.reset_index(drop=True)
        self.df_noise = df_noise
        self.processor = processor
        self.no_noise_train = no_noise_train

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        filepath = row["filepath"]
        label = LABEL_TO_ID[row["label"]]

        waveform, _ = soundfile.read(filepath)
        if not self.no_noise_train:
            random_noise = random.randint(0, len(self.df_noise) -1)
            filepath_noise = self.df_noise.iloc[random_noise]["filepath"]
            waveform_noise, _ = soundfile.read(filepath_noise)
    
            random_strength = random.random()
    
            waveform += waveform_noise * random_strength

        out = self.processor(
        waveform, 
        sampling_rate=self.processor.feature_extractor.sampling_rate, 
        max_length=16000 * 3, 
        truncation=True
        )

        return {
            "input_values": out["input_values"][0],
            "labels": label
        }

class CremaDDatasetTest(Dataset):
    def __init__(self, df, processor, snr=10):
        self.df = df.reset_index(drop=True)
        self.processor = processor
        self.snr = snr

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        speech_filepath = row["speech_filepath"]
        noise_filepath = row["noise_filepath"]
        label = LABEL_TO_ID[row["label"]]

        waveform_speech, _ = soundfile.read(speech_filepath)

        waveform_noise, _ = soundfile.read(noise_filepath)
        waveform = add_noise_at_snr(waveform_speech, waveform_noise, snr_db=self.snr)

        out = self.processor(
        waveform, 
        sampling_rate=self.processor.feature_extractor.sampling_rate, 
        max_length=16000 * 3, 
        truncation=True
        )

        return {
            "input_values": out["input_values"][0],
            "labels": label
        }

class RavdessDatasetTest(Dataset):
    def __init__(self, df, processor):
        self.df = df.reset_index(drop=True)
        self.processor = processor

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        filepath = row["filepath"]
        label = LABEL_TO_ID[row["label"]]

        waveform, _ = soundfile.read(filepath)

        out = self.processor(
        waveform, 
        sampling_rate=self.processor.feature_extractor.sampling_rate, 
        max_length=16000 * 3, 
        truncation=True
        )

        return {
            "input_values": out["input_values"][0],
            "labels": label
        }

def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)

    acc = accuracy_score(labels, predictions)
    f1 = f1_score(labels, predictions, average="macro")

    return {
        "accuracy": acc,
        "f1": f1
    }


def test_metrics(predictions_output, test_case, no_noise_train):
    noise_train = ""
    if no_noise_train : 
        noise_train = "entraîné sans bruit"
    else : 
        noise_train = "entraîné avec bruit"
        
    print(noise_train)
    print(test_case)
    print("Test Metrics:", predictions_output.metrics)
    
    logits = predictions_output.predictions
    true_labels = predictions_output.label_ids
    
    pred_labels = np.argmax(logits, axis=1)
    
    labels = list(ID_TO_LABEL.keys())
    target_names = list(ID_TO_LABEL.values())
    if test_case == "ravdess_song":
        labels = [label for label in labels if label != 1]
        target_names = [name for name in target_names if name != "disgust"]
        
    print("\nClassification Report:")
    print(classification_report(
        true_labels, 
        pred_labels, 
        labels=labels,
        target_names=target_names,
        zero_division=0,
        )
    )
   
    cm = confusion_matrix(true_labels, pred_labels)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm, 
        annot=True, 
        fmt="d",
        xticklabels=list(ID_TO_LABEL.values()),
        yticklabels=list(ID_TO_LABEL.values())
    )
    plt.xlabel("Prédiction", fontsize=12)
    plt.ylabel("Réalité", fontsize=12)
        
    if test_case == "seen" : 
        plt.title(f"Matrice de confusion - Wav2Vec2 {noise_train} CremaD sur du bruit vu", fontsize=14)
    elif test_case == "unseen" : 
        plt.title(f"Matrice de confusion - Wav2Vec2 {noise_train} CremaD sur du bruit non-vu", fontsize=14)
    elif test_case == "no_noise" : 
        plt.title(f"Matrice de confusion - Wav2Vec2 {noise_train} CremaD sans bruit", fontsize=14)
    elif test_case == "ravdess_speech" : 
        plt.title(f"Matrice de confusion - Wav2Vec2 {noise_train} Ravdess sur paroles", fontsize=14)
    elif test_case == "ravdess_song" : 
        plt.title(f"Matrice de confusion - Wav2Vec2 {noise_train} Ravdess sur chant", fontsize=14)
    else :
        plt.title(f"Matrice de confusion - Wav2Vec2 avec {test_case} CremaD sur du bruit non-vu", fontsize=14)
            
    plt.tight_layout()
    noise_train = noise_train.replace(" ", "_")
    plt.savefig(f"../results/wav2vec2/confusion_matrix_wav2vec2_{noise_train}_{test_case}.png", dpi=300)
    plt.show()


def main():
    args = get_args()
    best_model_dir = Path(args.model_path)
    use_wandb = not args.no_wandb and not args.no_train

    # Seeds
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Processor
    MODEL_ID = "jonatasgrosman/wav2vec2-large-xlsr-53-english"
    processor = Wav2Vec2Processor.from_pretrained(MODEL_ID)

    # Datasets
    df_crema_d = pd.read_csv("../data/crema_d_splits.csv")
    df_noise = pd.read_csv("../data/noise_splits.csv")
    df_test_seen = pd.read_csv("../data/pairings/test_seen_pairs.csv")
    df_test_unseen = pd.read_csv("../data/pairings/test_unseen_pairs.csv")
    df_test_no_noise = df_test_seen.copy()
    df_test_no_noise["snr_db"] = None
    df_ravdess = pd.read_csv("../data/ravdess_meta.csv")
    
    df_crema_d_train = df_crema_d[df_crema_d['split'] == 'train']
    df_crema_d_val = df_crema_d[df_crema_d['split'] == 'val']
    
    df_noise_train = df_noise[df_noise['split'] == 'train']
    df_noise_val = df_noise[df_noise['split'] == 'val']

    df_ravdess_speech = df_ravdess[df_ravdess['vocal_channel'] == 'speech']
    df_ravdess_song = df_ravdess[df_ravdess['vocal_channel'] == 'song']

    train_dataset = CremaDDatasetTrain(df_crema_d_train, df_noise_train, processor, args.no_noise_train)
    val_dataset = CremaDDatasetTrain(df_crema_d_val, df_noise_val, processor, args.no_noise_train)
    test_unseen_dataset = CremaDDatasetTest(df_test_unseen, processor, args.snr)
    test_seen_dataset = CremaDDatasetTest(df_test_seen, processor)
    test_no_noise_dataset = CremaDDatasetTest(df_test_no_noise, processor)
    test_ravdess_speech_dataset = RavdessDatasetTest(df_ravdess_speech, processor)
    test_ravdess_song_dataset = RavdessDatasetTest(df_ravdess_song, processor)
    
           # Model
    model = AutoModelForAudioClassification.from_pretrained(
        MODEL_ID,
        num_labels=NUM_LABELS,
        id2label=ID_TO_LABEL,
        label2id=LABEL_TO_ID
    )
    model.freeze_feature_encoder()
    model.to(device)

    # Callbacks
    early_stop_cb = EarlyStoppingCallback(early_stopping_patience = 3)

    # Initiliaze WandB
    if use_wandb:
        wandb.init(
            project=args.wandb_project,
            name=args.wandb_run_name,
            config=vars(args)
        )
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir = "../models/Wav2Vec2",
    
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        lr_scheduler_type="cosine",
        warmup_steps=500,
        weight_decay = args.weight_decay,
    
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=4,
    
        bf16=True, 
        
        eval_strategy="epoch",
        save_strategy="best",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True,
        logging_steps=50,
        report_to="wandb" if use_wandb else "none",
        run_name=args.wandb_run_name,
    )
    
    if not args.no_train:
        # Trainer
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            compute_metrics=compute_metrics,
            callbacks = [early_stop_cb],
        )
        trainer.train()

        best_model_dir.mkdir(parents=True, exist_ok=True)
        trainer.save_model(str(best_model_dir))
        processor.save_pretrained(str(best_model_dir))
    else : 
        if not best_model_dir.exists():
            raise FileNotFoundError(
                f"Modèle introuvable : {best_model_dir}. Lance d'abord l'entraînement ou précise --model_path."
            )

        model = AutoModelForAudioClassification.from_pretrained(str(best_model_dir))
        model.to(device)

        trainer = Trainer(
            model=model,
            args=training_args,
            compute_metrics=compute_metrics,
            eval_dataset=val_dataset,
        )

    # Test
    if not args.test_snr_only : 
        if not args.no_noise_train : 
            predictions_output = trainer.predict(test_seen_dataset)
            test_metrics(predictions_output, "seen", args.no_noise_train)
        predictions_output = trainer.predict(test_no_noise_dataset)
        test_metrics(predictions_output, "no_noise", args.no_noise_train)
        predictions_output = trainer.predict(test_ravdess_speech_dataset)
        test_metrics(predictions_output, "ravdess_speech", args.no_noise_train)
        predictions_output = trainer.predict(test_ravdess_song_dataset)
        test_metrics(predictions_output, "ravdess_song", args.no_noise_train)
        predictions_output = trainer.predict(test_unseen_dataset)
        test_metrics(predictions_output, "unseen", args.no_noise_train)
    else : 
        predictions_output = trainer.predict(test_unseen_dataset)
        test_metrics(predictions_output, f"snr={args.snr}db", args.no_noise_train)

    if use_wandb:
        wandb.finish()
    print("\nDone!")


if __name__ == "__main__":
    main()
