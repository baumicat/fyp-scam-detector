import torch
import torch.nn as nn
import torch.nn.functional as F

class FusionModule(nn.Module):
    def __init__(self, weights=None):
        super(FusionModule, self).__init__()
        # Initialize weights for each modality, or set to equal weights
        if weights is None:
            self.weights = nn.Parameter(torch.ones(4) / 4)
        else:
            self.weights = nn.Parameter(torch.tensor(weights))
    
    def forward(self, scores):
        # scores: [text_score, image_score, audio_score, video_score]
        scores_tensor = torch.tensor(scores).float()
        normalized_scores = F.softmax(scores_tensor, dim=0)
        weighted_scores = normalized_scores * self.weights
        final_score = weighted_scores.sum().item()
        return final_score
    
    def get_explanations(self, scores, threshold=0.6):
        explanations = []
        modalities = ['text', 'image', 'audio', 'video']
        for i, (score, modality) in enumerate(zip(scores, modalities)):
            if score > threshold:
                explanations.append(f"{modality}: High suspicion ({score:.2f})")
        return explanations
