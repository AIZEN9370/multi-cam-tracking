import networkx as nx
import numpy as np
import time
from utils import calculate_cosine_similarity

class IdentityGraph:
    def __init__(self, similarity_threshold=0.65):
        # A directed graph to track movement of identities over time
        self.graph = nx.DiGraph()
        self.similarity_threshold = similarity_threshold
        
        # Global registry of known identities
        # { person_id: { 'embedding': np.array, 'last_seen': float, 'camera_id': str, 'last_node': str } }
        self.identities = {} 
        self.next_person_id = 1
        
    def _generate_node_id(self, camera_id, timestamp, local_id):
        return f"{camera_id}_{timestamp}_{local_id}"

    def update(self, camera_id, timestamp, embeddings, boxes):
        """
        Updates the graph with new detections from a specific camera.
        Assigns consistent global person_ids across all cameras.
        """
        assigned_ids = []
        
        for i, embedding in enumerate(embeddings):
            if embedding is None:
                assigned_ids.append("Unknown")
                continue
                
            best_match_id = None
            best_sim = -1
            
            # Compare with all known identities
            for person_id, data in self.identities.items():
                sim = calculate_cosine_similarity(embedding, data['embedding'])
                if sim > self.similarity_threshold and sim > best_sim:
                    best_sim = sim
                    best_match_id = person_id
            
            node_id = self._generate_node_id(camera_id, timestamp, i)
            
            if best_match_id is not None:
                # Update existing identity with EMA (Exponential Moving Average) for dynamic appearance tracking
                alpha = 0.8
                updated_emb = alpha * self.identities[best_match_id]['embedding'] + (1 - alpha) * embedding
                updated_emb = updated_emb / np.linalg.norm(updated_emb)
                
                prev_node = self.identities[best_match_id]['last_node']
                
                self.identities[best_match_id]['embedding'] = updated_emb
                self.identities[best_match_id]['last_seen'] = timestamp
                self.identities[best_match_id]['camera_id'] = camera_id
                self.identities[best_match_id]['last_node'] = node_id
                
                # Add node and link to previous occurrence
                self.graph.add_node(node_id, person_id=best_match_id, camera_id=camera_id, timestamp=timestamp)
                if prev_node:
                    self.graph.add_edge(prev_node, node_id, weight=best_sim)
                    
                assigned_ids.append(best_match_id)
            else:
                # Create a completely new identity
                new_id = f"P{self.next_person_id:03d}"
                self.next_person_id += 1
                
                self.identities[new_id] = {
                    'embedding': embedding,
                    'last_seen': timestamp,
                    'camera_id': camera_id,
                    'last_node': node_id
                }
                self.graph.add_node(node_id, person_id=new_id, camera_id=camera_id, timestamp=timestamp)
                assigned_ids.append(new_id)
                
        return assigned_ids

class MultiCameraTracker:
    def __init__(self, similarity_threshold=0.65):
        self.identity_graph = IdentityGraph(similarity_threshold)
        
    def process_frame(self, camera_id, image, bboxes, feature_extractor):
        """
        Process a frame for a given camera, update the tracking graph, and return IDs.
        """
        timestamp = time.time()
        embeddings = []
        for box in bboxes:
            x1, y1, x2, y2 = map(int, box)
            h, w = image.shape[:2]
            y1 = max(0, y1)
            y2 = min(h, y2)
            x1 = max(0, x1)
            x2 = min(w, x2)
            
            crop = image[y1:y2, x1:x2]
            if crop.size > 0:
                emb = feature_extractor.extract(crop)
                embeddings.append(emb)
            else:
                embeddings.append(None)
                
        assigned_ids = self.identity_graph.update(camera_id, timestamp, embeddings, bboxes)
        return assigned_ids, timestamp
