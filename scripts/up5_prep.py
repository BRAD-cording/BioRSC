import os, sys, json, time, gzip
from itertools import islice
from datetime import datetime, timezone
os.environ.setdefault("OMP_NUM_THREADS", "8")
import numpy as np, pandas as pd, scipy.sparse as sp

W = '/home/ubuntu/bior/work/'
G = '/home/ubuntu/bior/geneformer_hf/'
D = '/home/ubuntu/bior/data/norman/'
GATE = '/home/ubuntu/BioRSC/gates/up5_c4_official_anchor.json'
T0 = time.time()

def now():
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')

gate = {
    'prefix': 'up5', 'task': 'C4 official-pipeline Geneformer anchor (BioRSC)',
    'status': 'in_progress',
    'attempt_log': [],
    'official_input_source': None,
    'diff_vs_current': [],
    'accuracy': {},
    'verdict': {'official_pipeline_replicates': 'inconclusive', 'protocol_artifact_explains': 'inconclusive'},
}

def save():
    gate['updated_utc'] = now()
    gate['elapsed_sec'] = round(time.time() - T0, 1)
    tmp = GATE + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(gate, f, indent=1)
    os.replace(tmp, GATE)

def log(stage, what, result=None, error=None, persist=True):
    e = {'utc': now(), 'stage': stage, 'what': what}
    if result is not None:
        e['result'] = result
    if error is not None:
        e['error'] = str(error)[:1500]
    gate['attempt_log'].append(e)
    if persist:
        save()
    print('LOG', stage, str(result)[:220], str(error)[:220], flush=True)

save()
log('start', 'up5_prep run2 started (official Geneformer input prep)')

# ---------- stage 1a: selections ----------
d0 = np.load(W + 'stepB_scf_embeddings.npz', allow_pickle=True)
sel = d0['idx'].astype(np.int64)
gate['label_arrays'] = {'source': 'stepB_scf_embeddings.npz', 'n_cells': int(len(sel)),
                        'n_pert': int((d0['types'].astype(str) == 'pert').sum())}
log('sel', 'loaded 3650-cell subset idx', {'n': int(len(sel)), 'min': int(sel.min()), 'max': int(sel.max())})

selcols = np.sort(sel + 1)  # 1-based mtx column ids
orig_perm = np.argsort(sel + 1)  # sorted-position -> original row index in sel order
nr = nc = None
rows_l, cols_l, vals_l = [], [], []
with gzip.open(D + 'GSE133344_filtered_matrix.mtx.gz', 'rt') as f:
    header = None
    for line in f:
        if not line.startswith('%'):
            header = line
            break
    nr, nc, nnz = map(int, header.split())
    off = 0
    CH = 4_000_000
    while off < nnz:
        lines = list(islice(f, CH))
        if not lines:
            break
        arr = np.fromstring(''.join(lines), sep=' ', dtype=np.float64).reshape(-1, 3)
        off += arr.shape[0]
        c1 = arr[:, 1].astype(np.int64)
        pos = np.searchsorted(selcols, c1)
        valid = pos < len(selcols)
        valid[valid] &= (selcols[pos[valid]] == c1[valid])
        if valid.any():
            rows_l.append((arr[valid, 0] - 1).astype(np.int32))
            cols_l.append(orig_perm[pos[valid]].astype(np.int32))
            vals_l.append(arr[valid, 2].astype(np.float32))
        if (off // CH) % 10 == 0:
            print('mtx progress', off, 'of', nnz, flush=True)
print('mtx done', off, 'nnz_selected', sum(len(v) for v in vals_l), f'{time.time()-T0:.0f}s', flush=True)

rows = np.concatenate(rows_l); cols = np.concatenate(cols_l); vals = np.concatenate(vals_l)
del rows_l, cols_l, vals_l
counts = sp.csr_matrix((vals, (cols, rows)), shape=(len(sel), nr), dtype=np.float32)
del rows, cols, vals
tot = np.asarray(counts.sum(axis=1)).ravel().astype(np.float32)
log('mtx', 'raw counts extracted for selected cells', {'shape': list(counts.shape), 'nnz': int(counts.nnz),
                                                       'total_min': float(tot.min()), 'total_max': float(tot.max())})

# ---------- stage 1b: sanity vs norman_norm ----------
Xn = sp.load_npz(W + 'norman_norm.npz')
Xsel = Xn[sel]
del Xn
rec = counts.copy()
rec.data = np.log1p(rec.data * 1e4 / tot[np.repeat(np.arange(counts.shape[0]), np.diff(counts.indptr))])
diff = rec - Xsel
maxdiff = float(np.max(np.abs(diff.data))) if diff.nnz else 0.0
log('sanity', 'raw-counts recompute vs norman_norm[sel]', {'max_abs_diff': maxdiff,
    'nnz_raw': int(counts.nnz), 'nnz_norm': int(Xsel.nnz), 'same_nnz': bool(counts.nnz == Xsel.nnz)})
del rec, diff, Xsel
assert maxdiff < 1e-3, 'raw counts do not match norman_norm[sel]; ordering bug'

# ---------- stage 1c: build h5ad for official tokenizer ----------
import anndata as ad
genes = pd.read_csv(D + 'GSE133344_filtered_genes.tsv.gz', sep='\t', header=None)
barcodes = pd.read_csv(D + 'GSE133344_filtered_barcodes.tsv.gz', header=None)[0].astype(str).values
var = pd.DataFrame({'ensembl_id': genes[1].astype(str).str.upper().values,
                    'symbol': genes[1].astype(str).values,
                    'ensg': genes[0].astype(str).values},
                   index=pd.Index(genes[0].astype(str).values, name='gene_ids'))
obs = pd.DataFrame({'n_counts': tot.astype(np.float32)}, index=pd.Index(barcodes[sel], name='cell_barcode'))
adata = ad.AnnData(X=counts.astype(np.float32), obs=obs, var=var)
h5 = W + 'up5_norman_3650.h5ad'
adata.write_h5ad(h5)
log('h5ad', 'wrote up5_norman_3650.h5ad (raw counts, var.ensembl_id=symbol upper, obs.n_counts)',
    {'path': h5, 'shape': list(adata.shape), 'size_mb': round(os.path.getsize(h5) / 1e6, 1)})
del adata

# ---------- stage 1d: official tokenizer ----------
sys.path.insert(0, G)
sys.path.append(W + 'up5_deps')
import geneformer
from geneformer import TranscriptomeTokenizer
log('import', 'imported official geneformer from source tree', {'path': geneformer.__file__})

tk = TranscriptomeTokenizer(custom_attr_name_dict=None, nproc=8, model_version='V2')
log('tokenizer', 'official TranscriptomeTokenizer defaults', {
    'model_input_size': tk.model_input_size, 'special_token': tk.special_token,
    'model_version': tk.model_version, 'collapse_gene_ids': tk.collapse_gene_ids,
    'use_h5ad_index': tk.use_h5ad_index, 'chunk_size': tk.chunk_size})
t1 = time.time()
tk.tokenize_data(data_directory=W, output_directory=W, output_prefix='up5_norman_3650_official',
                 file_format='h5ad', input_identifier='up5_norman_3650')
ds_path = W + 'up5_norman_3650_official.dataset'
log('tokenize', 'official tokenize_data finished', {'sec': round(time.time() - t1, 1), 'dataset': ds_path})

from datasets import load_from_disk
ds = load_from_disk(ds_path)
lens = np.array([len(x) for x in ds['input_ids']])
log('tokenized_check', 'tokenized dataset summary', {'n': len(ds), 'len_min': int(lens.min()), 'len_max': int(lens.max()),
    'len_mean': round(float(lens.mean()), 1), 'first3': [int(x) for x in ds['input_ids'][0][:3]],
    'last2': [int(x) for x in ds['input_ids'][0][-2:]], 'columns': list(ds.column_names)})
gate['tokenized_dataset'] = {'path': ds_path, 'n': len(ds), 'len_min': int(lens.min()), 'len_max': int(lens.max()),
                             'len_mean': float(lens.mean())}

# ---------- stage 1e: token-level diff vs our unofficial path ----------
import pickle
td = pickle.load(open(G + 'geneformer/token_dictionary_gc104M.pkl', 'rb'))
gn = pickle.load(open(G + 'geneformer/gene_name_id_dict_gc104M.pkl', 'rb'))
gm = pickle.load(open(G + 'geneformer/gene_median_dictionary_gc104M.pkl', 'rb'))
em = pickle.load(open(G + 'geneformer/ensembl_mapping_dict_gc104M.pkl', 'rb'))
sym2tok = {}
sym2med = {}
for s, e in gn.items():
    t = td.get(e)
    if t is not None:
        sym2tok[s] = t
        sym2med[s] = float(gm.get(e, 1.0))
Xn = sp.load_npz(W + 'norman_norm.npz')
gene_syms = genes[1].astype(str).values
CLS, EOS = td['<cls>'], td['<eos>']

def old_tokens(i):
    s, e = Xn.indptr[i], Xn.indptr[i + 1]
    cols_ = Xn.indices[s:e]; vals_ = np.expm1(Xn.data[s:e]) / 1e4
    total = vals_.sum()
    toks = []; norms = []
    for c, v in zip(cols_, vals_):
        t = sym2tok.get(gene_syms[c])
        if t is None:
            continue
        toks.append(t); norms.append(v / max(total, 1e-9) / sym2med[gene_syms[c]])
    order = np.argsort(-np.array(norms))
    toks = np.array(toks)[order][:4094]
    return np.concatenate([[CLS], toks, [EOS]])

rng = np.random.RandomState(0)
samp = rng.choice(len(sel), size=min(200, len(sel)), replace=False)
J_all, J_top100, identical, same_len = [], [], 0, 0
for k in samp:
    ot = old_tokens(int(sel[k]))
    nt = np.asarray(ds['input_ids'][int(k)])
    if len(ot) == len(nt):
        same_len += 1
    if np.array_equal(ot, nt):
        identical += 1
    so, sn = set(ot[1:-1].tolist()), set(nt[1:-1].tolist())
    J_all.append(len(so & sn) / max(1, len(so | sn)))
    J_top100.append(len(set(ot[1:101].tolist()) & set(nt[1:101].tolist())) / 100.0)
log('diff_tokens', 'official vs old token sets on 200 sampled cells', {
    'same_len_frac': same_len / len(samp), 'identical_frac': identical / len(samp),
    'jaccard_all_mean': round(float(np.mean(J_all)), 4), 'top100_overlap_mean': round(float(np.mean(J_top100)), 4)})
gate['token_diff_sample'] = {'n_sampled': int(len(samp)), 'same_len_frac': same_len / len(samp),
                             'identical_frac': identical / len(samp), 'jaccard_all_mean': float(np.mean(J_all)),
                             'top100_overlap_mean': float(np.mean(J_top100))}
del Xn
save()
print('PREP DONE', round(time.time() - T0, 1), flush=True)
