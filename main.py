from predict import predict
import json

def analyze_content(text=None, image_path=None, audio_path=None, video_path=None):
    inputs = {
        'text': text,
        'image': image_path,
        'audio': audio_path,
        'video': video_path
    }
    
    result = predict(inputs)
    
    return {
        'scam_likelihood': result['final_score'],
        'classification': result['classification'],
        'confidence': result['confidence'],
        'per_modality_analysis': result['per_modality'],
        'top_suspicious_modality': result['top_suspicious_modality'],
        'top_suspicious_score': result['top_suspicious_score']
    }

