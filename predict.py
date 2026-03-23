import os
import wave
import numpy as np
import torch
import torch.nn.functional as F
import torchaudio
from PIL import Image
from torchvision.transforms import Compose, Resize, ToTensor, Normalize

from load_models import load_distilbert, load_efficientnet, load_wav2vec, load_i3d
from fusion import FusionModule

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

distilbert_model, distilbert_tokenizer = None, None
efficientnet_model = None
wav2vec_model, wav2vec_processor = None, None
i3d_model = None
fusion = FusionModule()

transform = Compose([
    Resize((224, 224)),
    ToTensor(),
    Normalize(mean=[0.45, 0.45, 0.45], std=[0.225, 0.225, 0.225]),
])

def _ensure_text():
    global distilbert_model, distilbert_tokenizer
    if distilbert_model is None:
        distilbert_model, distilbert_tokenizer = load_distilbert()
        distilbert_model.to(device)

def _ensure_image():
    global efficientnet_model
    if efficientnet_model is None:
        efficientnet_model = load_efficientnet()
        efficientnet_model.to(device)

def _ensure_audio():
    global wav2vec_model, wav2vec_processor
    if wav2vec_model is None:
        wav2vec_model, wav2vec_processor = load_wav2vec()
        wav2vec_model.to(device)

def _ensure_video():
    global i3d_model
    if i3d_model is None:
        i3d_model = load_i3d()
        i3d_model.to(device)

def get_text_score(text):
    _ensure_text()
    inputs = distilbert_tokenizer(text, return_tensors="pt", truncation=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = distilbert_model(**inputs)
    probs = F.softmax(outputs.logits, dim=-1)
    return float(probs[0][1].item())

def get_image_score(image_path):
    _ensure_image()
    img = Image.open(image_path).convert("RGB")
    x = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        out = efficientnet_model(x)
    probs = F.softmax(out, dim=-1)
    return float(probs[0][1].item())

def _load_audio_fallback_wav(audio_path):
    with wave.open(audio_path, "rb") as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())

    if sampwidth != 2:
        raise RuntimeError("Only 16-bit PCM WAV fallback is supported.")

    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if n_channels > 1:
        audio = audio.reshape(-1, n_channels).mean(axis=1)
    return audio, sr

def get_audio_score(audio_path):
    _ensure_audio()

    try:
        waveform, sr = torchaudio.load(audio_path)
        if waveform.dim() == 2 and waveform.size(0) > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        audio_np = waveform.squeeze(0).cpu().numpy()
    except Exception:
        audio_np, sr = _load_audio_fallback_wav(audio_path)

    if sr != 16000:
        try:
            wav_t = torch.tensor(audio_np).unsqueeze(0)
            wav_t = torchaudio.functional.resample(wav_t, sr, 16000)
            audio_np = wav_t.squeeze(0).numpy()
            sr = 16000
        except Exception:
            pass

    inputs = wav2vec_processor(audio_np, sampling_rate=sr, return_tensors="pt", padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = wav2vec_model(**inputs)

    probs = F.softmax(outputs.logits, dim=-1)
    return float(probs[0][1].item())

def get_video_score(video_path):
    _ensure_video()
    return 0.5

def _get_reason(score, modality, threshold=0.6):
    """Generate explanation for a modality score."""
    if score > threshold:
        confidence = (score - threshold) / (1.0 - threshold)
        return f"High suspicion detected ({score:.2f})"
    elif score > 0.4:
        return f"Moderate suspicion ({score:.2f})"
    else:
        return f"Low suspicion ({score:.2f})"

def predict(inputs):
    """
    Predict scam likelihood with structured explainability.
    
    Args:
        inputs: dict with optional keys: 'text', 'image', 'audio', 'video'
    
    Returns:
        dict with:
            - final_score: overall scam likelihood (0-1)
            - classification: "Likely Scam" or "Likely Genuine"
            - confidence: confidence in classification (0-1)
            - per_modality: dict with score + reason for each modality
            - top_suspicious_modality: modality with highest scam score
    """
    results = {}
    scores_available = []
    
    # Text
    if inputs.get("text"):
        try:
            text_score = get_text_score(inputs["text"])
            results["text"] = {
                "score": text_score,
                "reason": _get_reason(text_score, "text")
            }
            scores_available.append(text_score)
        except Exception as e:
            print(f"Error processing text: {e}")
            results["text"] = {
                "score": 0.5,
                "reason": "Error processing text"
            }
    else:
        results["text"] = {
            "score": None,
            "reason": "No text provided"
        }
    
    # Image
    if inputs.get("image"):
        try:
            image_score = get_image_score(inputs["image"])
            results["image"] = {
                "score": image_score,
                "reason": _get_reason(image_score, "image")
            }
            scores_available.append(image_score)
        except Exception as e:
            print(f"Error processing image: {e}")
            results["image"] = {
                "score": 0.5,
                "reason": "Error processing image"
            }
    else:
        results["image"] = {
            "score": None,
            "reason": "No image provided"
        }
    
    # Audio
    if inputs.get("audio"):
        try:
            audio_score = get_audio_score(inputs["audio"])
            results["audio"] = {
                "score": audio_score,
                "reason": _get_reason(audio_score, "audio")
            }
            scores_available.append(audio_score)
        except Exception as e:
            print(f"Error processing audio: {e}")
            results["audio"] = {
                "score": 0.5,
                "reason": "Error processing audio"
            }
    else:
        results["audio"] = {
            "score": None,
            "reason": "No audio provided"
        }
    
    # Video
    if inputs.get("video"):
        try:
            video_score = get_video_score(inputs["video"])
            results["video"] = {
                "score": video_score,
                "reason": _get_reason(video_score, "video")
            }
            scores_available.append(video_score)
        except Exception as e:
            print(f"Error processing video: {e}")
            results["video"] = {
                "score": 0.5,
                "reason": "Error processing video"
            }
    else:
        results["video"] = {
            "score": None,
            "reason": "No video provided"
        }
    
    # Calculate final score only from available modalities
    if scores_available:
        final_score = np.mean(scores_available)
    else:
        final_score = 0.5  # Default if no modalities provided
    
    # Find top suspicious modality
    available_scores = {
        k: v["score"] 
        for k, v in results.items() 
        if v["score"] is not None
    }
    top_modality = max(available_scores, key=available_scores.get) if available_scores else None
    
    return {
        "final_score": float(final_score),
        "classification": "Likely Scam" if final_score > 0.5 else "Likely Genuine",
        "confidence": abs(final_score - 0.5) * 2,  # 0-1 confidence
        "per_modality": results,
        "top_suspicious_modality": top_modality,
        "top_suspicious_score": available_scores.get(top_modality) if top_modality else None
    }