"""Task 9: compositional explanations (Mu & Andreas) for units of the fine-tuned Qwen classifier.

This is a standalone adaptation of nli/code/analyze.py (sentence-level search). The search itself
(beam search over AND / OR / AND NOT / NEIGHBORS of concepts, scored by IoU) is copied unchanged.
What changed compared with the LSTM version:
  * Activations come from extract_qwen_acts.py (last decoder layer's MLP of the fine-tuned Qwen at
    the last token) instead of the LSTM's penultimate ReLU layer.
  * Binarization: the LSTM units are ReLU outputs, so "active" meant > 0. Qwen's MLP outputs are
    signed and dense (almost never exactly 0), so a unit is called active when it is in its own
    top --alpha fraction of values over the dev set (default 10%).
  * Units: the LSTM run analysed units 100..199. Here we analyse --n_top units that are most
    correlated with the gold label plus --n_random random units (both marked in the output).
  * No onmt / PyTorch dependency: the word vocabulary is built from the .feats file, and the
    per-pair token / PoS arrays are padded exactly like the original batches of 32 lines so the
    sentence features (pre:/hyp: words, PoS tags, overlap) are built the same way.

Usage:
    python explain_qwen.py --acts mlp_out --alpha 0.10 --n_top 20 --n_random 20 --parallel 4
"""
import argparse
import multiprocessing as mp
import os
import time
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

try:
    from tqdm import tqdm
except ImportError:                                    # tqdm is optional
    def tqdm(it=None, total=None, desc=None, **kw):
        class _P:
            def update(self, n=1): pass
            def __enter__(self): return self
            def __exit__(self, *a): return False
            @staticmethod
            def write(s): print(s, flush=True)
        return _P() if it is None else it
    tqdm.write = staticmethod(lambda s: print(s, flush=True))


# --------------------------------------------------------------------------------------------
# Formula classes (copied from nli/code/formula.py, without the pyparsing parser)
# --------------------------------------------------------------------------------------------
class F:
    def __init__(self):
        self.mask = None


class Leaf(F):
    def __init__(self, val):
        super().__init__()
        self.val = val

    def __str__(self):
        return str(self.val)

    def to_str(self, namer, sort=False):
        return namer(self.val)

    def __len__(self):
        return 1

    def __hash__(self):
        return hash(str(self))

    def __repr__(self):
        return f"Leaf({str(self)})"


class UnaryNode(F):
    op = None

    def __init__(self, val):
        super().__init__()
        self.val = val

    def __str__(self):
        return f"({self.op} {self.val})"

    def to_str(self, namer, sort=False):
        return f"({self.op} {self.val.to_str(namer)})"

    def __len__(self):
        return 1 + len(self.val)

    def __hash__(self):
        return hash(str(self))


class BinaryNode(F):
    op = None

    def __init__(self, left, right):
        super().__init__()
        self.left = left
        self.right = right

    def __str__(self):
        return f"({self.left} {self.op} {self.right})"

    def to_str(self, namer, sort=False):
        ln = self.left.to_str(namer, sort=sort)
        rn = self.right.to_str(namer, sort=sort)
        if not sort or (ln < rn):
            return f"({ln} {self.op} {rn})"
        return f"({rn} {self.op} {ln})"

    def __len__(self):
        return len(self.left) + len(self.right)

    def __hash__(self):
        return hash(str(self))


class Not(UnaryNode):
    op = "NOT"


class Neighbors(UnaryNode):
    op = "NEIGHBORS"


class Or(BinaryNode):
    op = "OR"


class And(BinaryNode):
    op = "AND"


# --------------------------------------------------------------------------------------------
# Settings (same values as nli/code/settings.py unless stated)
# --------------------------------------------------------------------------------------------
BEAM_SIZE = 10
MAX_FORMULA_LENGTH = 5
COMPLEXITY_PENALTY = 1.00
EMBEDDING_NEIGHBORHOOD_SIZE = 5
N_SENTENCE_FEATS = 2000
MIN_ACTS = 500
PAD_IDX = 1
UNK_TOKEN = "UNK"
LABELS = ["entailment", "neutral", "contradiction"]
GLOBALS = {}


# --------------------------------------------------------------------------------------------
# Dataset (copied from nli/code/data/analysis.py, non-onmt branch)
# --------------------------------------------------------------------------------------------
class AnalysisDataset:
    def __init__(self, text_raw, fields):
        self.words, self.fs, self.mfs, self.lengths = [], [], [], []
        self.fields = fields
        self.stoi = fields["stoi"]
        self.itos = fields["itos"]
        self.pos_stoi = {}

        first_line = text_raw[0]
        (self.cs, self.cnames, self.ctypes, self.ocnames, self.ccnames,
         self.mcnames) = self.compute_cat_names(first_line)
        self.text = text_raw[1:]

        self.cnames2fis = {cn: set() for cn in self.cnames}
        self.parse_docs()
        self.fis2cnames = {}
        for cname, fis in self.cnames2fis.items():
            for fi in fis:
                self.fis2cnames[fi] = cname
        self.citos = dict(zip(self.cs, self.cnames))
        self.cstoi = dict(zip(self.cnames, self.cs))
        self.cis2fis = {self.cstoi[cn]: fis for cn, fis in self.cnames2fis.items()}
        self.fis2cis = {}
        for ci, fis in self.cis2fis.items():
            for fi in fis:
                self.fis2cis[fi] = ci
        self.n_cs = len(self.cnames)
        self.n_fs = len(self.fstoi)
        self.cfis, self.ofis, self.mfis = [], [], []
        for cname, fis in self.cnames2fis.items():
            ctype = self.ctypes[cname]
            if ctype == "open":
                self.ofis.extend(fis)
            elif ctype == "multi":
                self.mfis.extend(fis)
            else:
                self.cfis.extend(fis)
        for ws, fs, mfs in self.docs:
            self.words.append(np.array(ws))
            self.fs.append(np.array(fs))
            self.mfs.append(mfs)
            self.lengths.append(len(ws))

    def parse_docs(self):
        self.docs = []
        self.fstoi = {UNK_TOKEN: 0}
        self.fitos = {0: UNK_TOKEN}
        self.idx2multi, self.multi2idx = {}, {}
        for line in self.text:
            line = line.strip()
            doc_words, doc_feats, doc_multifeats = [], [], []
            for tok in line.split(" "):
                word, *feats = tok.split("|")
                word_n = self.stoi.get(word.lower(), self.stoi["UNK"])
                feats = dict(zip(self.cnames, feats))
                feats_p, multifeats_p = [], []
                for fn, f in feats.items():
                    if self.is_multi(fn):
                        fs_n = []
                        for f in f.split(";"):
                            f = f"{fn}:{f}"
                            if f not in self.fstoi:
                                new_n = len(self.fstoi)
                                self.fstoi[f] = new_n
                                self.fitos[new_n] = f
                            f_n = self.fstoi[f]
                            if f_n not in self.multi2idx:
                                new_n = len(self.multi2idx)
                                self.multi2idx[f_n] = new_n
                                self.idx2multi[new_n] = f
                            fs_n.append(f_n)
                            self.cnames2fis[fn].add(f_n)
                        multifeats_p.append(fs_n)
                    else:
                        if fn == "lemma":
                            f = f.lower()
                        f = UNK_TOKEN if not f else f"{fn}:{f}"
                        if f not in self.fstoi:
                            new_n = len(self.fstoi)
                            self.fstoi[f] = new_n
                            self.fitos[new_n] = f
                        f_n = self.fstoi[f]
                        feats_p.append(f_n)
                        self.cnames2fis[fn].add(f_n)
                doc_words.append(word_n)
                doc_feats.append(feats_p)
                doc_multifeats.append(multifeats_p)
            self.docs.append((doc_words, doc_feats, doc_multifeats))

    def is_multi(self, feat):
        return self.ctypes[feat] == "multi"

    def compute_cat_names(self, feat_str):
        cat_names = feat_str.strip().split("|")
        cat_names, ocs = zip(*[fn.split(";") for fn in cat_names])
        for oc in ocs:
            if oc not in {"open", "closed", "multi"}:
                raise RuntimeError(f"Invalid tag {oc}")
        ocn = [cn for cn, oc in zip(cat_names, ocs) if oc == "open"]
        ccn = [cn for cn, oc in zip(cat_names, ocs) if oc == "closed"]
        mcn = [cn for cn, oc in zip(cat_names, ocs) if oc == "multi"]
        return list(range(len(cat_names))), cat_names, dict(zip(cat_names, ocs)), ocn, ccn, mcn

    def __len__(self):
        return len(self.words)


def build_dataset(feats_path):
    with open(feats_path, encoding="utf-8") as f:
        lines = f.read().split("\n")
    while lines and not lines[-1].strip():
        lines.pop()
    counts = Counter()
    for line in lines[1:]:
        for tok in line.strip().split(" "):
            counts[tok.split("|")[0].lower()] += 1
    itos = ["UNK", "PAD"] + [w for w, _ in counts.most_common() if w not in ("UNK", "PAD")]
    # NB: a real word spelled "unk"/"pad" is lower-case, so it cannot collide with these two.
    stoi = {w: i for i, w in enumerate(itos)}
    assert stoi["PAD"] == PAD_IDX
    return AnalysisDataset(lines, {"stoi": stoi, "itos": itos})


def build_pairs(dataset, batch_lines=32):
    """Pair up consecutive lines (premise, hypothesis) and pad them the same way the original
    extract_features() did: batches of 32 lines padded to the longest line of the batch."""
    n_lines = len(dataset)
    assert n_lines % 2 == 0, "expected an even number of lines (premise, hypothesis, ...)"
    nfeat = dataset.fs[0].shape[1]
    toks, onehot = [], []
    for s in range(0, n_lines, batch_lines):
        idx = list(range(s, min(s + batch_lines, n_lines)))
        L = max(dataset.lengths[i] for i in idx)
        for a in range(0, len(idx), 2):
            pt = np.full((2, L), PAD_IDX, dtype=np.int64)
            pf = np.full((2, L, nfeat), -1, dtype=np.int64)
            for k in (0, 1):
                i = idx[a + k]
                ln = dataset.lengths[i]
                pt[k, :ln] = dataset.words[i]
                pf[k, :ln] = dataset.fs[i]
            toks.append(pt)
            onehot.append(pf)
    return toks, {"onehot": onehot}


def to_sentence(toks, feats, dataset):
    """Convert token-level feats to sentence-level binary features (copied from analyze.py)."""
    tokens = np.zeros(len(dataset.stoi), dtype=np.int64)
    encoder_uniques, decoder_uniques = [], []
    encoder_tag_uniques, decoder_tag_uniques = [], []
    tag_i = dataset.cstoi["tag"]
    other_features = []
    oth_names = [("overlap25", "overlap"), ("overlap50", "overlap"), ("overlap75", "overlap")]

    for pair, featpair in zip(toks, feats["onehot"]):
        pair_counts = np.bincount(pair.ravel())
        tokens[: len(pair_counts)] += pair_counts
        enct = np.unique(pair[0])
        dect = np.unique(pair[1])
        encu = np.setdiff1d(enct, dect)
        decu = np.setdiff1d(dect, enct)
        both = np.intersect1d(enct, dect)
        encoder_uniques.append(enct)
        decoder_uniques.append(dect)
        enctag = np.unique(featpair[0, :, tag_i])
        dectag = np.unique(featpair[1, :, tag_i])
        encoder_tag_uniques.append(enctag[enctag != -1])
        decoder_tag_uniques.append(dectag[dectag != -1])
        overlap = len(both) / (len(encu) + len(decu) + 1e-5)
        other_features.append((overlap > 0.25, overlap > 0.5, overlap > 0.75))

    SKIP = {"a", "an", "the", "of", ".", ",", "UNK", "PAD"}
    for s in SKIP:
        if s in dataset.stoi:
            tokens[dataset.stoi[s]] = 0
    tokens_by_count = np.argsort(tokens)[::-1][:N_SENTENCE_FEATS]

    tokens_stoi = {}
    for prefix in ["pre", "hyp"]:
        for t in tokens_by_count:
            tokens_stoi[f"{prefix}:tok:{dataset.itos[t]}"] = len(tokens_stoi)
        for pos_i in dataset.cnames2fis["tag"]:
            pos = dataset.fitos[pos_i].lower()
            assert pos.startswith("tag:")
            tokens_stoi[f"{prefix}:{pos}"] = len(tokens_stoi)
    for oth, oth_type in oth_names:
        tokens_stoi[f"oth:{oth_type}:{oth}"] = len(tokens_stoi)
    vocab = {"itos": {v: k for k, v in tokens_stoi.items()}, "stoi": tokens_stoi}

    masks = np.zeros((len(toks), len(tokens_stoi)), dtype=bool)
    for i, (encu, decu, enctagu, dectagu, oth) in enumerate(
            zip(encoder_uniques, decoder_uniques, encoder_tag_uniques, decoder_tag_uniques,
                other_features)):
        for prefix, tk in [("pre", encu), ("hyp", decu)]:
            for t in tk:
                key = f"{prefix}:tok:{dataset.itos[t]}"
                if key in tokens_stoi:
                    masks[i, tokens_stoi[key]] = 1
        for prefix, tags in [("pre", enctagu), ("hyp", dectagu)]:
            for t in tags:
                masks[i, tokens_stoi[f"{prefix}:{dataset.fitos[t].lower()}"]] = 1
        for (oth_name, oth_type), oth_u in zip(oth_names, oth):
            masks[i, tokens_stoi[f"oth:{oth_type}:{oth_name}"]] = oth_u
    return masks, vocab


# --------------------------------------------------------------------------------------------
# Word vectors for NEIGHBORS (copied)
# --------------------------------------------------------------------------------------------
VECS = VECS_STOI = VECS_ITOS = None
NEIGHBORS_CACHE = {}


def load_vecs(path):
    vecs, stoi, itos = [], {}, {}
    with open(path, "r") as f:
        for line in f:
            tok, *nums = line.split(" ")
            stoi[tok] = len(stoi)
            itos[stoi[tok]] = tok
            vecs.append(np.array(list(map(float, nums))))
    return np.array(vecs), stoi, itos


def get_neighbors(lemma):
    if lemma not in VECS_STOI:
        return []
    if lemma in NEIGHBORS_CACHE:
        return NEIGHBORS_CACHE[lemma]
    lvec = VECS[VECS_STOI[lemma]][np.newaxis]
    dists = cdist(lvec, VECS, metric="cosine")[0]
    nearest = [VECS_ITOS[i] for i in np.argsort(dists)[1: EMBEDDING_NEIGHBORHOOD_SIZE + 1]]
    NEIGHBORS_CACHE[lemma] = nearest
    return nearest


# --------------------------------------------------------------------------------------------
# Search (copied from analyze.py, sentence level)
# --------------------------------------------------------------------------------------------
def get_mask(feats, f, dataset):
    if f.mask is not None:
        return f.mask
    if isinstance(f, And):
        return get_mask(feats, f.left, dataset) & get_mask(feats, f.right, dataset)
    elif isinstance(f, Or):
        return get_mask(feats, f.left, dataset) | get_mask(feats, f.right, dataset)
    elif isinstance(f, Not):
        return np.logical_not(get_mask(feats, f.val, dataset))
    elif isinstance(f, Neighbors):
        fval = f.val.val
        fname = dataset["itos"][fval]
        part, fword = fname.split(":", maxsplit=1)
        neighbors = get_neighbors(fword)
        part_neighbors = [f"{part}:{w}" for w in neighbors]
        neighbor_idx = [dataset["stoi"][w] for w in part_neighbors if w in dataset["stoi"]]
        neighbor_idx.append(fval)
        neighbor_idx = np.array(list(set(neighbor_idx)))
        return np.logical_or.reduce(feats[:, neighbor_idx], 1)
    elif isinstance(f, Leaf):
        return feats[:, f.val]
    raise ValueError("Must be passed formula")


def iou(a, b):
    return (a & b).sum() / ((a | b).sum() + np.finfo(np.float32).tiny)


def compute_iou(formula, acts, feats, dataset):
    masks = get_mask(feats, formula, dataset)
    formula.mask = masks
    return (COMPLEXITY_PENALTY ** (len(formula) - 1)) * iou(masks, acts)


OPS = defaultdict(list, {"all": [(Or, False), (And, False), (And, True)],
                         "lemma": [(Neighbors, False)]})


def compute_best_sentence_iou(args):
    (unit,) = args
    acts = GLOBALS["acts"][:, unit]
    feats = GLOBALS["feats"]
    dataset = GLOBALS["dataset"]

    if acts.sum() < MIN_ACTS:
        null_f = (Leaf(0), 0)
        return {"unit": unit, "best": null_f, "best_noncomp": null_f}

    formulas = {}
    for fval in range(feats.shape[1]):
        formula = Leaf(fval)
        formulas[formula] = compute_iou(formula, acts, feats, dataset)
        for op, negate in OPS["lemma"]:
            new_formula = op(formula)
            formulas[new_formula] = compute_iou(new_formula, acts, feats, dataset)

    nonzero_iou = [k.val for k, v in formulas.items() if v > 0]
    formulas = dict(Counter(formulas).most_common(BEAM_SIZE))
    best_noncomp = Counter(formulas).most_common(1)[0]

    for _ in range(MAX_FORMULA_LENGTH - 1):
        new_formulas = {}
        for formula in formulas:
            for feat in nonzero_iou:
                for op, negate in OPS["all"]:
                    new_formula = Leaf(feat) if not isinstance(feat, F) else feat
                    if negate:
                        new_formula = Not(new_formula)
                    new_formula = op(formula, new_formula)
                    new_formulas[new_formula] = compute_iou(new_formula, acts, feats, dataset)
        formulas.update(new_formulas)
        formulas = dict(Counter(formulas).most_common(BEAM_SIZE))

    best = Counter(formulas).most_common(1)[0]
    return {"unit": unit, "best": best, "best_noncomp": best_noncomp}


# --------------------------------------------------------------------------------------------
# Binarization and unit selection
# --------------------------------------------------------------------------------------------
def binarize(states, alpha):
    """Top-alpha fraction of each unit's values over the dev set is 'active'."""
    q = np.quantile(states, 1 - alpha, axis=0)
    return states > q[np.newaxis]


def label_correlations(acts, gold):
    """Point-biserial correlation of each binary unit with each gold-class indicator
    (labeled rows only). Returns (n_units, 3)."""
    labeled = np.array([g in LABELS for g in gold])
    a = acts[labeled].astype(np.float64)
    a = (a - a.mean(0)) / (a.std(0) + 1e-12)
    out = []
    for lab in LABELS:
        y = np.array([g == lab for g in np.array(gold)[labeled]], dtype=np.float64)
        y = (y - y.mean()) / (y.std() + 1e-12)
        out.append((a * y[:, None]).mean(0))
    return np.stack(out, 1)


def main():
    global VECS, VECS_STOI, VECS_ITOS, MIN_ACTS, MAX_FORMULA_LENGTH
    base = "/data/aiea-onboarding-nlp/nli/data/analysis"
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", default=f"{base}/snli_1.0_dev.feats")
    ap.add_argument("--vec", default=f"{base}/snli_1.0_dev.vec")
    ap.add_argument("--preds_csv", default=f"{base}/preds/6_snli_1.0_dev.csv",
                    help="only its 'gt' column is used (gold labels, same row order)")
    ap.add_argument("--acts_dir", default="/data/task9")
    ap.add_argument("--acts", default="mlp_out", choices=["mlp_out", "mlp_inter"])
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--n_top", type=int, default=20)
    ap.add_argument("--n_random", type=int, default=20)
    ap.add_argument("--units", default="", help="comma separated unit ids; overrides selection")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_formula_length", type=int, default=5)
    ap.add_argument("--min_acts", type=int, default=500)
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--out_dir", default="/data/task9/results")
    args = ap.parse_args()
    MIN_ACTS = args.min_acts
    MAX_FORMULA_LENGTH = args.max_formula_length
    os.makedirs(args.out_dir, exist_ok=True)

    print("Loading dataset / word vectors", flush=True)
    dataset = build_dataset(args.feats)
    VECS, VECS_STOI, VECS_ITOS = load_vecs(args.vec)
    toks, feats = build_pairs(dataset)
    print(f"pairs: {len(toks)}", flush=True)

    states = np.load(os.path.join(args.acts_dir, f"{args.acts}.npy"))
    assert states.shape[0] == len(toks), (states.shape, len(toks))
    gold = pd.read_csv(args.preds_csv)["gt"].tolist()
    assert len(gold) == len(toks), (len(gold), len(toks))

    acts = binarize(states, args.alpha)
    n_active = acts.sum(0)
    print(f"{args.acts}: {states.shape[1]} units, alpha={args.alpha}; active per unit: "
          f"min {n_active.min()}, median {int(np.median(n_active))}, max {n_active.max()}")
    corr = label_correlations(acts, gold)

    if args.units:
        units = [int(u) for u in args.units.split(",")]
        kind = {u: "given" for u in units}
    else:
        strength = np.abs(corr).max(1)
        strength[n_active < MIN_ACTS] = -1            # never pick units that would be skipped
        top = [int(u) for u in np.argsort(strength)[::-1][:args.n_top]]
        rest = [u for u in range(states.shape[1]) if u not in set(top) and n_active[u] >= MIN_ACTS]
        rng = np.random.RandomState(args.seed)
        rand = [int(u) for u in rng.choice(rest, size=min(args.n_random, len(rest)), replace=False)]
        units = top + rand
        kind = {**{u: "top_label_corr" for u in top}, **{u: "random" for u in rand}}
    print("units:", units, flush=True)

    print("Building sentence features", flush=True)
    sent_feats, vocab = to_sentence(toks, feats, dataset)
    print(f"sentence features: {sent_feats.shape}", flush=True)

    GLOBALS["acts"] = acts
    GLOBALS["feats"] = sent_feats
    GLOBALS["dataset"] = vocab

    def namer(i):
        return vocab["itos"][i]

    rfile = os.path.join(args.out_dir, f"result_{args.acts}_alpha{args.alpha}.csv")
    records = []
    t0 = time.time()
    mp_args = [(u,) for u in units]
    if args.parallel < 1:
        results = map(compute_best_sentence_iou, mp_args)
        pool = None
    else:
        pool = mp.get_context("fork").Pool(args.parallel)
        results = pool.imap_unordered(compute_best_sentence_iou, mp_args)
    for res in results:
        u = res["unit"]
        best_lab, best_iou = res["best"]
        nc_lab, nc_iou = res["best_noncomp"]
        rec = {
            "unit": u, "selected_by": kind[u], "n_active": int(n_active[u]),
            "feature": best_lab.to_str(namer, sort=True), "iou": float(best_iou),
            "feature_length": len(best_lab),
            "best_single_concept": nc_lab.to_str(namer, sort=True), "single_iou": float(nc_iou),
            "corr_entail": float(corr[u, 0]), "corr_neutral": float(corr[u, 1]),
            "corr_contra": float(corr[u, 2]),
        }
        records.append(rec)
        print(f"[{len(records)}/{len(units)} {time.time() - t0:.0f}s] unit {u:4d} "
              f"({kind[u]})  IoU {best_iou:.3f}  {rec['feature']}", flush=True)
        pd.DataFrame(records).to_csv(rfile, index=False)
    if pool:
        pool.close()
    df = pd.DataFrame(records).sort_values("unit")
    df.to_csv(rfile, index=False)
    print(f"\nSaved {rfile}")
    print(df.groupby("selected_by")["iou"].agg(["count", "mean", "median"]).to_string())


if __name__ == "__main__":
    main()
