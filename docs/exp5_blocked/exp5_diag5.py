import torch
sd = torch.load("/home/ubuntu/bior/scgpt_ckpt/best_model.pt", map_location="cpu")
b = sd["transformer_encoder.layers.0.self_attn.Wqkv.bias"]
print("layer0 in_proj_bias: absmax", b.abs().max().item(), "norm", b.norm().item())
allzero = all(sd[f"transformer_encoder.layers.{i}.self_attn.Wqkv.bias"].abs().max().item() == 0.0 for i in range(12))
print("all 12 layer in_proj_bias exactly zero:", allzero)
b1 = sd["transformer_encoder.layers.0.linear1.bias"]
print("layer0 linear1.bias absmax", b1.abs().max().item())
o = sd["cls_decoder.out_layer.weight"]
print("cls out_layer std", o.std().item(), "xavier(177,512) init std ~", (2.0/(177+512))**0.5/3**0.5)
