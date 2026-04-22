import torch
import torchvision.transforms as T
from torchvision.models import resnet50, ResNet50_Weights
from PIL import Image
import numpy as np

class FeatureExtractor:
    def __init__(self):
        """Initialize a pre-trained ResNet50 for extracting person embeddings."""
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load a pretrained ResNet50 model
        self.model = resnet50(weights=ResNet50_Weights.DEFAULT)
        
        # Remove the classification head (fc layer) to output 2048-dim feature embeddings instead of class logits
        self.model = torch.nn.Sequential(*(list(self.model.children())[:-1]))
        self.model = self.model.to(self.device)
        self.model.eval()
        
        # Standard ImageNet normalization + Resize to common ReID aspect ratio (256x128)
        self.transform = T.Compose([
            T.Resize((256, 128)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225])
        ])

    def extract(self, image_np):
        """
        Extract features from a cropped numpy image of a person.
        Args:
            image_np: np.array of the cropped image (BGR from OpenCV).
        Returns:
            np.array (1D): L2-normalized 2048-d embedding vector.
        """
        if image_np is None or image_np.size == 0:
            return None
            
        # Convert BGR (cv2 format) to RGB
        img_rgb = image_np[..., ::-1].copy()
        pil_img = Image.fromarray(img_rgb)
        
        # Apply transforms and add batch dimension
        input_tensor = self.transform(pil_img).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            features = self.model(input_tensor)
            
        # Squeeze output (1, 2048, 1, 1) to (2048,)
        features = features.squeeze().cpu().numpy()
        
        # L2 normalization for robust cosine similarity
        norm = np.linalg.norm(features)
        if norm > 0:
            features = features / norm
            
        return features
