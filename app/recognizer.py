import os
import cv2
import numpy as np
import onnxruntime

class FaceIntelligence:
    def __init__(self, arcface_path='models/buffalo_l/w600k_r50.onnx', ga_path='models/buffalo_l/genderage.onnx'):
        # On many systems, CUDA might not be configured correctly, so we default to CPU if failed.
        try:
            self.arcface = onnxruntime.InferenceSession(arcface_path, providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
        except Exception:
            self.arcface = onnxruntime.InferenceSession(arcface_path, providers=['CPUExecutionProvider'])
            
        # Load Gender-Age
        if os.path.exists(ga_path):
            try:
                self.ga = onnxruntime.InferenceSession(ga_path, providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
            except Exception:
                self.ga = onnxruntime.InferenceSession(ga_path, providers=['CPUExecutionProvider'])
        else:
            self.ga = None
            
        self.arc_input = self.arcface.get_inputs()[0].name
        self.arc_output = self.arcface.get_outputs()[0].name
        self.input_size = (112, 112)

    def preprocess(self, img, size=(112, 112)):
        img = cv2.resize(img, size)
        img = (img.astype(np.float32) - 127.5) / 128.0
        img = np.transpose(img, (2, 0, 1))
        return np.expand_dims(img, axis=0)

    def analyze(self, face_img):
        """Returns embedding, gender, age"""
        if face_img is None or face_img.size == 0:
            return None, "Unknown", 0
        
        # 1. Embedding (Always 112x112 for Buffalo_L/ArcFace)
        blob_112 = self.preprocess(face_img, (112, 112))
        embedding = self.arcface.run([self.arc_output], {self.arc_input: blob_112})[0].flatten()
        embedding = embedding / (np.linalg.norm(embedding) + 1e-10)
        
        # 2. Gender & Age
        gender, age = "Unknown", 0
        if self.ga:
            try:
                # Many High-Acc GA models (ViT/ResNet50) expect 224x224
                blob_224 = self.preprocess(face_img, (224, 224))
                ga_input_name = self.ga.get_inputs()[0].name
                outputs = self.ga.run(None, {ga_input_name: blob_224})
                
                # Check output shapes
                if len(outputs) >= 2:
                    g_idx = np.argmax(outputs[0])
                    gender = "Male" if g_idx == 1 else "Female"
                    age = int(outputs[1].flatten()[0] * 100)
                else:
                    # Single output models usually concatenate results
                    pass
            except Exception as e:
                print(f"GA Analysis skipped: {e}")
            
        return embedding, gender, age

    @staticmethod
    def compare_embeddings(emb1, emb2):
        return np.dot(emb1, emb2)

def compute_similarity_batch(embedding, db_embeddings):
    """
    Called by VisitorManager to match a face against database.
    embedding: 1x512 normalized
    db_embeddings: List of (visitor_id, 1x512 normalized)
    """
    if not db_embeddings:
        return None, 0.0
    
    ids = [x[0] for x in db_embeddings]
    embs = np.stack([x[1] for x in db_embeddings])
    
    similarities = np.dot(embs, embedding)
    best_idx = np.argmax(similarities)
    return ids[best_idx], similarities[best_idx]
