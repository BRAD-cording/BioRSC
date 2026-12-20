import gzip, pandas as pd, collections
p = "/home/ubuntu/bior/data/norman/"
with gzip.open(p + "GSE133344_filtered_matrix.mtx.gz", "rt") as f:
    for _ in range(3):
        print("mtx:", f.readline().strip())
with gzip.open(p + "GSE133344_filtered_genes.tsv.gz", "rt") as f:
    print("genes head:")
    for _ in range(3):
        print("  ", f.readline().strip())
with gzip.open(p + "GSE133344_filtered_barcodes.tsv.gz", "rt") as f:
    print("barcodes head:", f.readline().strip(), f.readline().strip())
ci = pd.read_csv(p + "GSE133344_filtered_cell_identities.csv.gz")
print("cell identities shape:", ci.shape, list(ci.columns))
print(ci.head(3).to_string())
vc = ci["guide_identity"].value_counts()
print("unique guide identities:", len(vc))
print(vc.head(15).to_string())
print(vc.tail(5).to_string())
print("NegCtrl rows:", ci["guide_identity"].str.contains("NegCtrl").sum())
print(ci["good_coverage"].value_counts().to_string())
