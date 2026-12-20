import sys, torch
sys.path.insert(0, "/home/ubuntu/BioRSC/backbone/scFoundation/model")
from load import load_model_frommmf

model, config = load_model_frommmf("/home/ubuntu/bior/scfoundation_hf/models.ckpt")
print("config:", config)
n = sum(p.numel() for p in model.parameters())
print("params:", n / 1e6, "M")
print("dtype:", next(model.parameters()).dtype)
print("OK")
