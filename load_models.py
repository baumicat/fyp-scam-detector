import torch
import torch.nn as nn
from transformers import Wav2Vec2ForSequenceClassification, AutoFeatureExtractor
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from pytorchvideo.models.hub import i3d_r50
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

def load_distilbert():
    try:
        tokenizer = AutoTokenizer.from_pretrained('models/distilbert')
        model = AutoModelForSequenceClassification.from_pretrained(
            'models/distilbert',
            use_safetensors=True  
        )
        model.eval()
        print("DistilBERT loaded from models/distilbert (SafeTensors)")
        return model, tokenizer
    except Exception as e:
        print(f"Error loading DistilBERT: {e}")
        raise

def load_efficientnet():

    try:
        model = efficientnet_b0(weights=None)
        num_classes = 2
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        
        # Load fine-tuned weights
        state_dict = torch.load('models/efficientnet_b0/complete_model.pth', map_location='cpu')
        model.load_state_dict(state_dict, strict=False)
        model.eval()
        print("EfficientNet loaded from models/efficientnet_b0/complete_model.pth")
        return model
    except Exception as e:
        print(f"Error loading EfficientNet: {e}")
        raise

def load_wav2vec():

    try:
        feature_extractor = AutoFeatureExtractor.from_pretrained('models/wav2vec2')
        model = Wav2Vec2ForSequenceClassification.from_pretrained(
            'models/wav2vec2',
            use_safetensors=True 
        )
        model.eval()
        print("Wav2Vec2 loaded from models/wav2vec2")
        return model, feature_extractor
    except Exception as e:
        print(f"Error loading Wav2Vec2: {e}")
        raise

def load_i3d():

    try:
        model = i3d_r50(model_num_class=2)
        
        ckpt = torch.load('models/i3d/i3d.pth', map_location='cpu')
        if isinstance(ckpt, dict) and 'state_dict' in ckpt:
            ckpt = ckpt['state_dict']
        
        if isinstance(ckpt, dict):
            ckpt = {k.replace('module.', ''): v for k, v in ckpt.items()}
        
        model.load_state_dict(ckpt, strict=True)
        model.eval()
        print("I3D loaded from models/i3d/i3d.pth")
        return model
    except Exception as e:
        print(f"Error loading I3D: {e}")
        raise

