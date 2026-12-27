import sys, time
sys.path.insert(0, '/home/ubuntu/bior/work/up5_geneformer_pkg')
from geneformer import EmbExtractor

t0 = time.time()
embex = EmbExtractor(model_type="Pretrained", num_classes=0, emb_mode="cell", cell_emb_style="mean_pool",
                     max_ncells=None, emb_layer=-1, forward_batch_size=16, model_version="V2")
embs = embex.extract_embs("/home/ubuntu/bior/geneformer_hf/Geneformer-V2-104M",
                          "/home/ubuntu/bior/work/up5_norman_3650_official.dataset",
                          "/home/ubuntu/bior/work/",
                          "up5_official_cell_embs")
print("EMBED DONE %.1fs" % (time.time() - t0), flush=True)
print(type(embs), flush=True)
