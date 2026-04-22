from ultralytics import YOLO

class PersonDetector:
    def __init__(self, model_name="yolov8n.pt"):
        """Initialize the YOLOv8 model for person detection."""
        # Using yolov8n.pt (nano) for speed in real-time tracking
        self.model = YOLO(model_name)
    
    def detect(self, image):
        """
        Run detection on a single image frame.
        Filters specifically for the 'person' class (index 0 in COCO).
        
        Returns:
            bboxes (list of np.array): List of [x1, y1, x2, y2] bounding boxes.
            confidences (list of float): Corresponding confidence scores.
        """
        # Run inference, suppress verbose printing, only predict class 0
        results = self.model(image, classes=[0], verbose=False)
        
        bboxes = []
        confidences = []
        
        for r in results:
            boxes = r.boxes
            for box in boxes:
                bboxes.append(box.xyxy[0].cpu().numpy())
                confidences.append(box.conf[0].cpu().item())
                
        return bboxes, confidences
