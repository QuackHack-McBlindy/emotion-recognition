#!/usr/bin/env python3
"""
Speech Emotion Recognition from a WAV file using a fine-tuned Whisper model.
Model is automatically downloaded.
"""

import argparse
import torch
import librosa
import numpy as np
from transformers import AutoModelForAudioClassification, AutoFeatureExtractor

def preprocess_audio(file_path, feature_extractor, max_duration=30.0):
    """
    Load and preprocess audio: resample to 16 kHz, pad/truncate to max_duration seconds.
    """

    audio, sr = librosa.load(file_path, sr=16000)

    max_length = int(feature_extractor.sampling_rate * max_duration)

    if len(audio) > max_length:
        audio = audio[:max_length]
    else:
        audio = np.pad(audio, (0, max_length - len(audio)))

    inputs = feature_extractor(
        audio,
        sampling_rate=feature_extractor.sampling_rate,
        return_tensors="pt",
    )
    return inputs

def predict_emotion(file_path, model, feature_extractor, id2label, device, max_duration=30.0):
    """Run inference and return predicted emotion label."""
    inputs = preprocess_audio(file_path, feature_extractor, max_duration)

    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)

    logits = outputs.logits
    predicted_id = torch.argmax(logits, dim=-1).item()
    predicted_label = id2label[predicted_id]
    return predicted_label

def main():
    parser = argparse.ArgumentParser(description="Predict emotion from a WAV file using a fine-tuned Whisper model.")
    parser.add_argument("audio_file", help="Path to the input WAV file.")
    parser.add_argument("--max_duration", type=float, default=30.0,
                        help="Maximum duration in seconds to consider (audio is truncated/padded to this).")
    parser.add_argument("--device", default=None,
                        help="Device to use: 'cuda', 'cpu', or leave empty for auto-detection.")
    args = parser.parse_args()

    model_id = "firdhokk/speech-emotion-recognition-with-openai-whisper-large-v3"

    print(f"Loading model from {model_id} ...")
    model = AutoModelForAudioClassification.from_pretrained(model_id)
    feature_extractor = AutoFeatureExtractor.from_pretrained(model_id, do_normalize=True)

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    print(f"Using device: {device}")

    id2label = model.config.id2label

    print(f"Processing audio file: {args.audio_file}")
    try:
        emotion = predict_emotion(args.audio_file, model, feature_extractor, id2label, device, args.max_duration)
        print(f"Predicted emotion: {emotion}")
    except Exception as e:
        print(f"Error during inference: {e}")
        return 1
    return 0

if __name__ == "__main__":
    exit(main())
