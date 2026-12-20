import numpy as np

d = np.load("/home/ubuntu/bior/work/norman_gate1.npz", allow_pickle=True)
for k in ["delta", "means", "ctrl_mean"]:
    a = d[k]
    print(k, a.shape, a.dtype, "min", float(a.min()), "max", float(a.max()),
          "mean", float(a.mean()), "rms", float(np.sqrt((a ** 2).mean())))
print("delta sd", float(d["delta"].std()))
print("ctrl_mean range", float(d["ctrl_mean"].min()), float(d["ctrl_mean"].max()))
print("first row delta[:5]", d["delta"][0][:5])
print("gene_symbols[:5]", d["gene_symbols"][:5])

# check normalized matrix scale
import scipy.sparse as sp
X = sp.load_npz("/home/ubuntu/bior/work/norman_norm.npz")
print("X", X.shape, X.nnz, "data max", float(X.data.max()), "data mean", float(X.data.mean()))
