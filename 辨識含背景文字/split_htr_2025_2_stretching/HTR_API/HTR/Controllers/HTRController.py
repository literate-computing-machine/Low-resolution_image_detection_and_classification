from HTR.Models.recognition import predict, MyEnsemble
import torch
import torch.nn as nn
from flask import jsonify
import os
import sys
import numpy as np
from PIL import Image
import time


def load_model_with_MyEnsemble(path, device):
    sys.modules['__main__'].MyEnsemble = MyEnsemble
    model = torch.load(path, map_location=device, weights_only=False)
    return model

def create_dummy_input(device):
    dummy_input = torch.zeros(1, 3, 64, 64, device=device)
    return dummy_input


def warmup_model(model, device, num_runs=3):
    dummy_input = create_dummy_input(device)
    model.eval()
    with torch.no_grad():
        for _ in range(num_runs):
            _ = model(dummy_input)
    
    if device.type == 'cuda':
        torch.cuda.synchronize()


class HTR:
    # 單例實例
    _instance = None
    # 標記模型是否已加載
    _model_loaded = False
    # 標記模型是否已預熱
    _model_warmed_up = False
    # 共享模型
    _shared_model = None
    
    @classmethod
    def get_instance(cls, output_path=None):
        if cls._instance is None:
            cls._instance = cls(output_path)
        elif output_path is not None:
            cls._instance.output_path = output_path
        return cls._instance
    
    def __init__(self, output_path=None):
        if HTR._instance is not None:
            return
            
        self.output_path = output_path
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.model_path = os.path.join(base_dir, "model", "ensamble_stacking.pth")
        self.class_path = os.path.join(base_dir, "file", "classes.txt")
        self.truth_path = os.path.join(base_dir, "file", "truth.txt")
        
        if not HTR._model_loaded:
            try:
                start_time = time.time()
                self.model = self._load_model()
                load_time = time.time() - start_time
                # print(f"模型加載耗時: {load_time:.4f} 秒")
                HTR._shared_model = self.model 
                HTR._model_loaded = True
                if not HTR._model_warmed_up:
                    warmup_model(self.model, self.device)
                    HTR._model_warmed_up = True
            except Exception as e:
                print(f"Model load error: {str(e)}")
                raise
        else:
            self.model = HTR._shared_model

    def _load_model(self):
        try:
            model = load_model_with_MyEnsemble(self.model_path, self.device)
            print("Model loaded.")
            return model
        except Exception as e:
            print(f"Model load error: {str(e)}")
            raise

    def recognize(self, output_path):
        self.output_path = output_path
        start_time = time.time()
        evaluations, predictions = predict(self.model, output_path, self.class_path, self.truth_path)
        end_time = time.time()
        print(f"HTR耗時: {end_time - start_time:.2f} 秒")
        
        return evaluations, predictions
