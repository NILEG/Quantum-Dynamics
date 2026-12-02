#The reason for using here multiple runs is that my kaggle single session limit is 12hours. So, all the intermediate results will be
#saved in my wandb account and later on when I rerun it, it will continue from where I left off.
RUN = 3              # 1, 2 or 3
QUICK_TEST = False   # A Quick way for verifying the code.
DETERMINISTIC = True # This will help me reproduce the results.

import os
os.environ["TF_DETERMINISTIC_OPS"] = "1" if DETERMINISTIC else "0"
if DETERMINISTIC:
    os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"           
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["WANDB_SILENT"] = "true"


import sys, time, json, glob, math, random, traceback
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

for _g in tf.config.list_physical_devices("GPU"):          # This will help prevent GPU memory explosion, if any.(For Good practise only)
    try:
        tf.config.experimental.set_memory_growth(_g, True)
    except Exception:
        pass



"""
Below are the various Configurations
"""

SEED = 42

#Wandb Configs
PROJECT = "quantum-forecasting-baselines"
WANDB_ENTITY = None                       
STUDY = "option1_tf_v1"                       
#This will store the bext configurations for each model from the RUN 1.
BEST_CONFIG_OVERRIDE = {}

OUT_DIR = "/kaggle/working/results" 

TIME_BUDGET_H = 11.0       # We need to stop the script successfully even if it is not finished after 11 hours to avoid abrupt termination by kaggle

N_TEST = 100
K_FOLDS = 5
DT = 0.01
L_IN = 50             # input window (In this script I set the window to 50 but I found that if we set the window to 100 there is some improvement but its so negligible that I decided to continue using 50 to save computational resources)
H_OUT = 25                        # steps predicted per forward pass
VAL_FRAC = 1 / 3              # validation horizon = last third of the known region

MAIN_TSPLIT, MAIN_NTRAJ = 3.0, 400
T_TEST = 3.0                                # test task in every stage: prefix t <= 3 -> forecast (3, 5]
TSPLIT_SWEEP = [1.5, 2.0, 2.5]              # training + validation use only t <= t_train (3.0 from RUN 1)
NTRAJ_SWEEP = [25, 50, 100, 200]            # 400 comes from RUN 1

"""These are training configs"""
BATCH = 512
STEPS_PER_EPOCH = 150
MAX_EPOCHS = 60
PATIENCE = 8                                # early stopping on validation MAE as I found that if we let the model train for more epochs, it causes overfitting
LR_PATIENCE = 4                             # reduce-LR-on-plateau (factor 0.5) 
WARMUP_STEPS = 300
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 1.0                             # global gradient-norm clipping
NORM_CLAMP = 20.0                           # clamp normalized values during rollout (prevents inf on divergence)

GRIDS = {
    "persistence": [{}],
    "window_mean": [{}],
    # delay = frac x (length of the known prefix); tol = relative singular-value cutoff for the rank
    "hankel_dmd": [dict(frac=1 / 3, tol=1e-8), dict(frac=1 / 3, tol=1e-10), dict(frac=1 / 2, tol=1e-8),
                   dict(frac=1 / 2, tol=1e-10)],
    "mirror_dmd": [dict(frac=1 / 2, tol=1e-10)],                # Hankel-DMD on the time-mirrored prefix
    "var": [dict(p=5, ridge=1e-6), dict(p=10, ridge=1e-6), dict(p=20, ridge=1e-6), dict(p=10, ridge=1e-2)],
    "dlinear": [dict(lr=1e-3, kernel=7), dict(lr=3e-4, kernel=7), dict(lr=1e-3, kernel=25),
                dict(lr=3e-4, kernel=25)],
    "mlp": [dict(lr=1e-3, width=512, depth=2), dict(lr=3e-4, width=512, depth=2),
            dict(lr=1e-3, width=1024, depth=3), dict(lr=3e-4, width=1024, depth=3)],
    "tcn": [dict(lr=1e-3, ch=64), dict(lr=3e-4, ch=64), dict(lr=1e-3, ch=128), dict(lr=3e-4, ch=128)],
    "gru": [dict(lr=1e-3, hidden=128, layers=2), dict(lr=3e-4, hidden=128, layers=2),
            dict(lr=1e-3, hidden=256, layers=2), dict(lr=3e-4, hidden=256, layers=2)],
    "lstm": [dict(lr=1e-3, hidden=128, layers=2), dict(lr=3e-4, hidden=128, layers=2),
             dict(lr=1e-3, hidden=256, layers=2), dict(lr=3e-4, hidden=256, layers=2)],
    "transformer": [dict(lr=1e-3, d=64, layers=2), dict(lr=3e-4, d=64, layers=2),
                    dict(lr=1e-3, d=128, layers=3), dict(lr=3e-4, d=128, layers=3)],
}
CLASSICAL = ["persistence", "window_mean", "hankel_dmd", "mirror_dmd", "var"]
NEURAL = ["dlinear", "mlp", "tcn", "gru", "lstm", "transformer"]
ALL_MODELS = CLASSICAL + NEURAL
PARAM_FREE = ["persistence", "window_mean", "hankel_dmd", "mirror_dmd"]          # These non-trainable models dont need the Omega and Delta
RUN_FOLDS = list(range(K_FOLDS)) #So each configuration will be run for 5 times because of 5 cross validation. The reason for using 5 is because for lower k value, we will have less data for training.

if QUICK_TEST:
    STUDY += "_quick"
    MAX_EPOCHS, STEPS_PER_EPOCH, PATIENCE, WARMUP_STEPS = 2, 20, 2, 10
    TSPLIT_SWEEP, NTRAJ_SWEEP = [2.0], [50]
    RUN_FOLDS = [0, 1]
    GRIDS = {k: v[:2] for k, v in GRIDS.items()}
    TIME_BUDGET_H = 1.0

os.makedirs(OUT_DIR, exist_ok=True)
GPUS = tf.config.list_physical_devices("GPU")
T_START = time.time()
print(f"RUN {RUN}  QUICK_TEST={QUICK_TEST}  study={STUDY}  device={'GPU ' + str(GPUS) if GPUS else 'CPU'}  "
      f"TensorFlow {tf.__version__}  Keras {keras.__version__}")


def set_seed(seed=SEED):
    """Seeds Python, NumPy and TensorFlow (global seed used by initializers and dropout)."""
    keras.utils.set_random_seed(seed)
    random.seed(seed)
    np.random.seed(seed)


if DETERMINISTIC:
    tf.config.experimental.enable_op_determinism()
set_seed()

# ============================================== DATA ==============================================
def find_data():
    hits = sorted(glob.glob(os.path.join("/kaggle/input/datasets/umairahmedyounas/quantum-dynamics-10-qubit-dataset", "**", "dataset_N10.npz"), recursive=True))
    if hits:
        z = np.load(hits[0])
        print("data:", hits[0])
        return z["X"].astype(np.float32), z["Omega"].astype(np.float64), z["Delta"].astype(np.float64)
    raise FileNotFoundError("dataset_N10.npz not found under /kaggle/input")


X_ALL, OMEGA, DELTA = find_data()
NTRAJ, NPTS, NF = X_ALL.shape
NM = int(round((-1 + math.sqrt(1 + 8 * NF)) / 2))                  # number of magnetizations (10)
P_ALL = np.stack([OMEGA / 2.0, DELTA - 1.0], 1).astype(np.float32)  # parameter encoding in ~[-1, 1]
TEST_IDX = np.arange(N_TEST)
POOL_PERM = np.random.default_rng(SEED).permutation(np.arange(N_TEST, NTRAJ))
print(f"X {X_ALL.shape}, {NM} magnetizations + {NF - NM} correlations, test = trajectories 0..{N_TEST - 1}")


def folds_for(n_traj):
    sub = POOL_PERM[:n_traj]                                       # nested subsets: 25 in 50 in ... in 400
    return [np.sort(f) for f in np.array_split(sub, K_FOLDS)]


json.dump({"seed": SEED, "test": TEST_IDX.tolist(),
           "folds": {str(n): [f.tolist() for f in folds_for(n)] for n in sorted(set(NTRAJ_SWEEP + [MAIN_NTRAJ]))}},
          open(os.path.join(OUT_DIR, "folds.json"), "w"))


def n_known_of(t_split):
    return int(round(t_split / DT)) + 1                            # t = 0 .. t_split inclusive


NK_TEST = n_known_of(T_TEST)                                       # 301: test prefix t <= 3, forecast the rest


_PREP = {}


def prepare(setting, fold):
    key = (setting["t_split"], setting["n_traj"], fold)
    if key in _PREP:
        return _PREP[key]
    folds = folds_for(setting["n_traj"])
    va = folds[fold]
    tr = np.sort(np.concatenate([folds[g] for g in range(K_FOLDS) if g != fold]))
    nk = n_known_of(setting["t_split"])
    V = int(round(VAL_FRAC * nk))
    assert nk - V >= L_IN and nk >= L_IN + H_OUT, f"t_split={setting['t_split']} too small for L_IN/H_OUT"
    known = X_ALL[tr, :nk].reshape(-1, NF).astype(np.float64)
    mu = known.mean(0).astype(np.float32)
    sd = np.maximum(known.std(0), 1e-3).astype(np.float32)
    d = dict(tr=tr, va=va, nk=nk, V=V, mu=mu, sd=sd, Tt=NPTS - NK_TEST)   # nk: training cut, test task fixed
    _PREP.clear()
    _PREP[key] = d
    return d


def metrics(pred, true, last):
    """pred, true: (B, T, F); last: (B, F) last known TRUE value. I got it from the paper's DA reference)."""
    bad = ~np.isfinite(pred) | (np.abs(pred) > 1.5)
    pred = np.nan_to_num(np.clip(pred, -1.5, 1.5), nan=0.0, posinf=1.5, neginf=-1.5)
    E = np.abs(pred - true)
    dP = np.diff(np.concatenate([last[:, None], pred], 1), axis=1)
    dY = np.diff(np.concatenate([last[:, None], true], 1), axis=1)
    out = dict(mae=float(E.mean()), mae_m=float(E[..., :NM].mean()), mae_c=float(E[..., NM:].mean()),
               da=float(100 * (np.sign(dP) == np.sign(dY)).mean()), diverged=float(bad.mean()))
    return out, E.mean((0, 2)), E.mean((1, 2))

# === CLASSICAL MODELS (numpy) ==
def pred_persistence(prefix, params, T, cfg, ctx):
    return np.repeat(prefix[:, -1:], T, 1)


def pred_window_mean(prefix, params, T, cfg, ctx):
    return np.repeat(prefix.mean(1, keepdims=True), T, 1)


def dmd_one(x, T, frac, tol, rmax=300):
    """Hankel-DMD forecast of one trajectory. x: (n, F) known part -> (T, F). Delay = frac * n."""
    n, nf = x.shape
    d = int(min(max(2, round(frac * n)), n - 2))
    m = n - d + 1
    Hm = np.concatenate([x[i:i + m].T for i in range(d)], 0).astype(np.float64)   # (d*F, m)
    H0, H1 = Hm[:, :-1], Hm[:, 1:]
    U, S, Vt = np.linalg.svd(H0, full_matrices=False)
    if S[0] < 1e-12:
        return np.repeat(x[-1:], T, 0)
    r = int(min(rmax, max(1, (S / S[0] > tol).sum())))
    Ur, Sr, Vr = U[:, :r], S[:r], Vt[:r].T
    At = (Ur.T @ H1 @ Vr) / Sr[None, :]
    lam, W = np.linalg.eig(At)
    lam = lam / np.maximum(np.abs(lam), 1e-12)                     # unitary dynamics: |lambda| = 1
    c = np.linalg.lstsq(W, (Ur.T @ Hm[:, -1]).astype(complex), rcond=None)[0]
    k = np.arange(1, T + 1)
    Z = W @ (lam[:, None] ** k[None, :] * c[:, None])              # (r, T)
    Hf = (Ur[(d - 1) * nf:d * nf] @ Z).real                         # last block of the delay vector
    return Hf.T


def pred_hankel_dmd(prefix, params, T, cfg, ctx):
    out = np.zeros((len(prefix), T, prefix.shape[2]))
    for i in range(len(prefix)):
        try:
            out[i] = dmd_one(prefix[i], T, cfg["frac"], cfg["tol"])
        except np.linalg.LinAlgError:
            out[i] = prefix[i, -1]
    return out


def pred_mirror_dmd(prefix, params, T, cfg, ctx):
    """Time-reversal symmetry of the data, x(-t) = x(t): Hankel-DMD on [x(t_n) .. x(t_1), x(t_0) .. x(t_n)]."""
    return pred_hankel_dmd(np.concatenate([prefix[:, :0:-1], prefix], 1), params, T, cfg, ctx)


def var_features(hist, prm, use_params):
    """hist: (B, p, F) normalized, prm: (B, 2) -> (B, D) design rows."""
    h = hist.reshape(len(hist), -1)
    one = np.ones((len(h), 1))
    if not use_params:
        return np.concatenate([h, one], 1)
    return np.concatenate([h, h * prm[:, :1], h * prm[:, 1:2], prm, one], 1)


def fit_var(Xn_tr, P_tr, cfg, use_params, chunk=32):
    """Closed-form ridge fit of x_{t+1} - x_t = W . features(x_{t-p+1..t}, Omega, Delta)."""
    p = cfg["p"]
    G = b = None
    for s in range(0, len(Xn_tr), chunk):
        Xc = Xn_tr[s:s + chunk].astype(np.float64)                 # (c, nk, F)
        c, nk, nf = Xc.shape
        win = np.lib.stride_tricks.sliding_window_view(Xc, p + 1, axis=1)   # (c, nk-p, F, p+1)
        win = np.moveaxis(win, -1, 2)                              # (c, nk-p, p+1, F)
        hist = win[:, :, :p].reshape(-1, p, nf)
        tgt = (win[:, :, p] - win[:, :, p - 1]).reshape(-1, nf)
        prm = np.repeat(P_tr[s:s + chunk].astype(np.float64), nk - p, 0)
        Phi = var_features(hist, prm, use_params)
        G = Phi.T @ Phi if G is None else G + Phi.T @ Phi
        b = Phi.T @ tgt if b is None else b + Phi.T @ tgt
    lam = cfg["ridge"] * np.trace(G) / len(G)
    return np.linalg.solve(G + lam * np.eye(len(G)), b)          # (D, F)


def pred_var(prefix, params, T, cfg, ctx):
    W, mu, sd, use_params = ctx["W"], ctx["mu"], ctx["sd"], ctx["use_params"]
    p = cfg["p"]
    hist = ((prefix[:, -p:] - mu) / sd).astype(np.float64)
    prm = params.astype(np.float64)
    out = np.zeros((len(prefix), T, prefix.shape[2]))
    for k in range(T):
        nxt = np.clip(hist[:, -1] + var_features(hist, prm, use_params) @ W, -NORM_CLAMP, NORM_CLAMP)
        out[:, k] = nxt
        hist = np.concatenate([hist[:, 1:], nxt[:, None]], 1)
    return out * sd + mu


CLASSICAL_FN = {"persistence": pred_persistence, "window_mean": pred_window_mean,
                "hankel_dmd": pred_hankel_dmd, "mirror_dmd": pred_mirror_dmd, "var": pred_var}


# ===NEURAL MODELS (TensorFlow / Keras) ========
def gelu(x):
    return tf.nn.gelu(x, approximate=False) 


class Base(keras.Model):
    """All neural models: call((x, p)) with x (B, L, F) normalized, p (B, 2) -> (B, H, F) normalized."""

    def __init__(self, use_params, **kw):
        super().__init__(**kw)
        self.use_params = use_params
        self.cin = NF + (2 if use_params else 0)

    def inp(self, x, p):
        if self.use_params:
            return tf.concat([x, tf.repeat(p[:, None, :], tf.shape(x)[1], axis=1)], -1)
        return x


def zero_dense(units):
    """Output head initialised at zero -> the untrained model predicts persistence (residual design)."""
    return layers.Dense(units, kernel_initializer="zeros", bias_initializer="zeros")


class DLinear(Base):
    """Zeng et al. (2023): moving-average trend/seasonal split, one linear map L -> H per channel."""

    def __init__(self, cfg, use_params):
        super().__init__(use_params)
        self.k = cfg["kernel"]
        init = keras.initializers.Constant(1.0 / L_IN)
        self.Ws = self.add_weight(name="Ws", shape=(NF, H_OUT, L_IN), initializer=init)
        self.Wt = self.add_weight(name="Wt", shape=(NF, H_OUT, L_IN), initializer=init)
        self.bias = self.add_weight(name="b", shape=(H_OUT, NF), initializer="zeros")
        if use_params:
            self.pl = zero_dense(H_OUT * NF)

    def call(self, inputs, training=False):
        x, p = inputs
        k = self.k
        front, back = (k - 1) // 2, k - 1 - (k - 1) // 2
        xp = tf.concat([tf.repeat(x[:, :1], front, axis=1), x, tf.repeat(x[:, -1:], back, axis=1)], 1)
        c = tf.concat([tf.zeros_like(xp[:, :1]), tf.cumsum(xp, axis=1)], 1)
        trend = (c[:, k:] - c[:, :-k]) / k                         # (B, L, F) moving average, replicate padding
        seas = x - trend
        out = tf.einsum("blf,fhl->bhf", seas, self.Ws) + tf.einsum("blf,fhl->bhf", trend, self.Wt) + self.bias
        if self.use_params:
            out = out + tf.reshape(self.pl(p), (-1, H_OUT, NF))
        return out


class MLPModel(Base):
    def __init__(self, cfg, use_params):
        super().__init__(use_params)
        self.hidden = [layers.Dense(cfg["width"], activation=gelu) for _ in range(cfg["depth"])]
        self.drops = [layers.Dropout(0.1) for _ in range(cfg["depth"])]
        self.head = zero_dense(H_OUT * NF)

    def call(self, inputs, training=False):
        x, p = inputs
        h = tf.reshape(self.inp(x, p), (-1, L_IN * self.cin))
        for dense, drop in zip(self.hidden, self.drops):
            h = drop(dense(h), training=training)
        return x[:, -1:] + tf.reshape(self.head(h), (-1, H_OUT, NF))


class TCNBlock(layers.Layer):
    """Two dilated causal convolutions (kernel 3) + residual connection."""

    def __init__(self, c, dil, needs_proj, **kw):
        super().__init__(**kw)
        self.c1 = layers.Conv1D(c, 3, dilation_rate=dil, padding="causal")
        self.c2 = layers.Conv1D(c, 3, dilation_rate=dil, padding="causal")
        self.res = layers.Conv1D(c, 1) if needs_proj else None
        self.d1, self.d2 = layers.Dropout(0.1), layers.Dropout(0.1)

    def call(self, x, training=False):                             # x: (B, L, C)
        h = self.d1(gelu(self.c1(x)), training=training)
        h = self.d2(gelu(self.c2(h)), training=training)
        return gelu(h + (self.res(x) if self.res is not None else x))


class TCNModel(Base):
    def __init__(self, cfg, use_params):
        super().__init__(use_params)
        c = cfg["ch"]
        self.blocks = [TCNBlock(c, dil, needs_proj=(i == 0 and self.cin != c))
                       for i, dil in enumerate((1, 2, 4, 8, 16))]   # receptive field 125 >= L_IN
        self.head = zero_dense(H_OUT * NF)

    def call(self, inputs, training=False):
        x, p = inputs
        h = self.inp(x, p)
        for blk in self.blocks:
            h = blk(h, training=training)
        return x[:, -1:] + tf.reshape(self.head(h[:, -1]), (-1, H_OUT, NF))


class RNNModel(Base):
    """Stacked LSTM / GRU (cuDNN kernels on GPU), dropout 0.1 between layers, head on the last state."""

    def __init__(self, cfg, use_params, cell):
        super().__init__(use_params)
        R = layers.LSTM if cell == "lstm" else layers.GRU
        n = cfg["layers"]
        self.rnns = [R(cfg["hidden"], return_sequences=(i < n - 1)) for i in range(n)]
        self.drops = [layers.Dropout(0.1) for _ in range(n - 1)]
        self.head = zero_dense(H_OUT * NF)

    def call(self, inputs, training=False):
        x, p = inputs
        h = self.inp(x, p)
        for i, rnn in enumerate(self.rnns):
            h = rnn(h, training=training)
            if i < len(self.drops):
                h = self.drops[i](h, training=training)
        return x[:, -1:] + tf.reshape(self.head(h), (-1, H_OUT, NF))


class SelfAttention(layers.Layer):
    """Multi-head scaled dot-product self-attention, written from Dense layers."""

    def __init__(self, d, heads, drop, **kw):
        super().__init__(**kw)
        assert d % heads == 0
        self.d, self.h, self.dh = d, heads, d // heads
        self.q, self.k, self.v, self.o = (layers.Dense(d) for _ in range(4))
        self.drop = layers.Dropout(drop)

    def split(self, t):
        B, L = tf.shape(t)[0], tf.shape(t)[1]
        return tf.transpose(tf.reshape(t, (B, L, self.h, self.dh)), (0, 2, 1, 3))      # (B, h, L, dh)

    def call(self, x, training=False):
        B, L = tf.shape(x)[0], tf.shape(x)[1]
        q, k, v = self.split(self.q(x)), self.split(self.k(x)), self.split(self.v(x))
        att = tf.nn.softmax(tf.matmul(q, k, transpose_b=True) / math.sqrt(self.dh), axis=-1)
        att = self.drop(att, training=training)
        out = tf.transpose(tf.matmul(att, v), (0, 2, 1, 3))                              # (B, L, h, dh)
        return self.o(tf.reshape(out, (B, L, self.d)))


class EncoderBlock(layers.Layer):
    """Pre-norm Transformer encoder block: x + SA(LN(x)), then x + FF(LN(x)); FF = Dense(2d, GELU) -> Dense(d)."""

    def __init__(self, d, heads=4, drop=0.1, **kw):
        super().__init__(**kw)
        self.ln1, self.ln2 = layers.LayerNormalization(epsilon=1e-5), layers.LayerNormalization(epsilon=1e-5)
        self.att = SelfAttention(d, heads, drop)
        self.ff1, self.ff2 = layers.Dense(2 * d, activation=gelu), layers.Dense(d)
        self.d_att, self.d_ff, self.d_out = layers.Dropout(drop), layers.Dropout(drop), layers.Dropout(drop)

    def call(self, x, training=False):
        x = x + self.d_att(self.att(self.ln1(x), training=training), training=training)
        h = self.ff2(self.d_ff(self.ff1(self.ln2(x)), training=training))
        return x + self.d_out(h, training=training)


class TransformerModel(Base):
    def __init__(self, cfg, use_params):
        super().__init__(use_params)
        d = cfg["d"]
        self.dm = d
        self.proj = layers.Dense(d)
        self.pos = self.add_weight(name="pos", shape=(1, L_IN, d),
                                   initializer=keras.initializers.RandomNormal(stddev=0.02))
        self.blocks = [EncoderBlock(d) for _ in range(cfg["layers"])]
        self.norm = layers.LayerNormalization(epsilon=1e-5)
        self.head = zero_dense(H_OUT * NF)

    def call(self, inputs, training=False):
        x, p = inputs
        h = self.proj(self.inp(x, p)) + self.pos
        for blk in self.blocks:
            h = blk(h, training=training)
        h = tf.reshape(self.norm(h), (-1, L_IN * self.dm))
        return x[:, -1:] + tf.reshape(self.head(h), (-1, H_OUT, NF))


def build_model(name, cfg, use_params):
    if name == "dlinear": m = DLinear(cfg, use_params)
    elif name == "mlp": m = MLPModel(cfg, use_params)
    elif name == "tcn": m = TCNModel(cfg, use_params)
    elif name in ("lstm", "gru"): m = RNNModel(cfg, use_params, name)
    elif name == "transformer": m = TransformerModel(cfg, use_params)
    else: raise ValueError(name)
    m((tf.zeros((2, L_IN, NF)), tf.zeros((2, 2))), training=False)          # build all weights
    return m


def rollout(model, hist, p, T):
    """hist: (B, L, F) normalized tensor -> (B, T, F) normalized forecast, H_OUT steps per pass."""
    outs, h = [], hist
    for _ in range(math.ceil(T / H_OUT)):
        y = tf.clip_by_value(model((h, p), training=False), -NORM_CLAMP, NORM_CLAMP)
        y = tf.where(tf.math.is_nan(y), tf.zeros_like(y), y)
        outs.append(y)
        h = tf.concat([h, y], 1)[:, -L_IN:]
    return tf.concat(outs, 1)[:, :T]


def neural_predict(model, prefix, params, T, mu, sd, chunk=512):
    out = []
    for s in range(0, len(prefix), chunk):
        hist = tf.constant((prefix[s:s + chunk, -L_IN:] - mu) / sd, dtype=tf.float32)
        y = rollout(model, hist, tf.constant(params[s:s + chunk], dtype=tf.float32), T)
        out.append(y.numpy().astype(np.float64) * sd + mu)
    return np.concatenate(out)


def window_dataset(Xtr, Ptr, max_start, seed):
    """Infinite tf.data stream of training batches. Every element is one batch of BATCH random windows
    (L_IN input steps + H_OUT target steps), drawn ONLY from the training trajectories and ONLY from
    t <= t_split: a window starting at s covers steps s .. s + L_IN + H_OUT - 1 <= n_known - 1.
    Sampling is stateless (seed, batch counter) -> identical batches on every run, independent of
    tf.data parallelism; the counter keeps running across epochs (fit does not restart the stream)."""
    X_c = tf.constant(Xtr, dtype=tf.float32)                        # (n_tr, n_known, F), already normalized
    P_c = tf.constant(Ptr, dtype=tf.float32)
    n_tr = int(Xtr.shape[0])
    ar = tf.range(L_IN + H_OUT)

    def make_batch(i):
        ti = tf.random.stateless_uniform([BATCH], seed=tf.stack([tf.constant(seed, tf.int64), i]),
                                         minval=0, maxval=n_tr, dtype=tf.int32)
        s0 = tf.random.stateless_uniform([BATCH], seed=tf.stack([tf.constant(seed + 1, tf.int64), i]),
                                         minval=0, maxval=max_start + 1, dtype=tf.int32)
        seq = tf.gather(tf.gather(X_c, ti), s0[:, None] + ar[None, :], batch_dims=1)   # (B, L+H, F)
        return (seq[:, :L_IN], tf.gather(P_c, ti)), seq[:, L_IN:]

    return tf.data.Dataset.counter().map(make_batch).prefetch(tf.data.AUTOTUNE)


class LinearWarmup(keras.callbacks.Callback):
    """Learning rate grows linearly from base/W to base over the first W optimizer steps, then is left
    alone (ReduceLROnPlateau owns it afterwards)."""

    def __init__(self, base_lr, warmup_steps):
        super().__init__()
        self._wu_base, self._wu_steps, self._wu_seen = base_lr, warmup_steps, 0

    def on_train_batch_begin(self, batch, logs=None):
        if self._wu_seen < self._wu_steps:
            self.model.optimizer.learning_rate.assign(self._wu_base * (self._wu_seen + 1) / self._wu_steps)
        self._wu_seen += 1


class RolloutValidation(keras.callbacks.Callback):
    """Validation = autoregressive forecast of the last third of the known region of the held-out fold,
    MAE in physical units. Written into logs['val_rollout_mae'] so that EarlyStopping and
    ReduceLROnPlateau (placed AFTER this callback in the list) can monitor it."""

    # NOTE: attribute names are prefixed with "_va_" on purpose. keras.callbacks.Callback already owns
    # `self.params` (fit() overwrites it with its own settings dict) and `self.model`.
    def __init__(self, prefix, true, last, params, horizon, mu, sd, log_fn):
        super().__init__()
        self._va_prefix, self._va_true, self._va_last, self._va_par = prefix, true, last, params
        self._va_horizon, self._va_mu, self._va_sd, self._va_log = horizon, mu, sd, log_fn

    def on_epoch_end(self, epoch, logs=None):
        pred = neural_predict(self.model, self._va_prefix, self._va_par, self._va_horizon, self._va_mu, self._va_sd)
        vm, _, _ = metrics(pred, self._va_true, self._va_last)
        logs["val_rollout_mae"] = vm["mae"]
        self._va_log({"epoch": epoch + 1, "train_loss": float(logs.get("loss", np.nan)), "val_mae": vm["mae"],
                      "lr": float(self.model.optimizer.learning_rate.numpy())})


def train_neural(name, cfg, d, use_params, log_fn):
    mu, sd = d["mu"], d["sd"]                                       # statistics of the TRAINING trajectories only
    nk, V = d["nk"], d["V"]
    train_ds = window_dataset((X_ALL[d["tr"], :nk] - mu) / sd, P_ALL[d["tr"]], nk - L_IN - H_OUT, SEED)
    va_prefix, va_true = X_ALL[d["va"], :nk - V], X_ALL[d["va"], nk - V:nk]
    va_last, va_par = X_ALL[d["va"], nk - V - 1], P_ALL[d["va"]]

    model = build_model(name, cfg, use_params)
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=cfg["lr"], weight_decay=WEIGHT_DECAY,
                                                   global_clipnorm=GRAD_CLIP),
                  loss="mse", jit_compile=False)
    callbacks = [                                                   # order matters: validation first
        LinearWarmup(cfg["lr"], WARMUP_STEPS),
        RolloutValidation(va_prefix, va_true, va_last, va_par, V, mu, sd, log_fn),
        keras.callbacks.EarlyStopping(monitor="val_rollout_mae", mode="min", patience=PATIENCE,
                                      min_delta=1e-6, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_rollout_mae", mode="min", factor=0.5,
                                          patience=LR_PATIENCE, min_delta=1e-6),
    ]
    hist = model.fit(train_ds, steps_per_epoch=STEPS_PER_EPOCH, epochs=MAX_EPOCHS, callbacks=callbacks, verbose=0)
    pred = lambda prefix, params, T: neural_predict(model, prefix, params, T, mu, sd)
    return pred, dict(epochs=len(hist.history["loss"]), n_params=int(model.count_params()))


# ============================================== WANDB =============================================
try:
    import wandb
except ImportError:
    os.system(f"{sys.executable} -m pip install -q wandb")
    import wandb


def wandb_login():
    key = os.environ.get("wandb_api_key") or os.environ.get("WANDB_API_KEY")
    if not key:
        for name in ("wandb_api_key", "WANDB_API_KEY"):
            try:
                from kaggle_secrets import UserSecretsClient
                key = UserSecretsClient().get_secret(name)
                if key:
                    break
            except Exception:
                key = None
    if key:
        try:
            wandb.login(key=key, relogin=True)
            return True
        except Exception as e:
            print("wandb login failed:", e)
    print("WARNING: no wandb_api_key -> wandb offline; results only in", OUT_DIR)
    os.environ["WANDB_MODE"] = "offline"
    return False


WANDB_ONLINE = wandb_login()
ROW_KEYS = ["job_id", "stage", "t_split", "n_traj", "use_params", "model", "ci", "fold",
            "val_mae", "val_mae_m", "val_mae_c", "val_da", "test_mae", "test_mae_m", "test_mae_c", "test_da",
            "test_diverged", "n_params", "epochs", "train_s", "per_traj_json"]


def fetch_wandb_rows():
    if not WANDB_ONLINE:
        return {}
    try:
        api = wandb.Api(timeout=60)
        path = f"{WANDB_ENTITY or api.default_entity}/{PROJECT}"
        rows = {}
        for r in api.runs(path, filters={"config.study": STUDY}):
            if r.state != "finished" or r.config.get("job_type_") != "job":
                continue
            s = getattr(r.summary, "_json_dict", None) or {}
            if "test_mae" not in s:
                continue
            row = {k: r.config.get(k) for k in ROW_KEYS if k in r.config}
            row.update({k: s.get(k) for k in ROW_KEYS if k in s})
            rows[row["job_id"]] = row
        print(f"wandb: {len(rows)} finished jobs found for study {STUDY}")
        return rows
    except Exception as e:
        print("wandb fetch failed (continuing without it):", e)
        return {}


def fetch_local_rows():
    rows = {}
    for f in glob.glob(os.path.join(OUT_DIR, "results_*.jsonl")) + \
             glob.glob("/kaggle/input/**/results_*.jsonl", recursive=True):
        for line in open(f):
            try:
                r = json.loads(line)
                if r.get("study") == STUDY:
                    rows[r["job_id"]] = r
            except Exception:
                pass
    return rows


DONE = {**fetch_wandb_rows(), **fetch_local_rows()}
print(f"{len(DONE)} finished jobs available (will be skipped / reused)")


# =============================================== JOBS =============================================
def setting(stage, t_split, n_traj, use_params=True):
    return dict(stage=stage, t_split=float(t_split), n_traj=int(n_traj), use_params=bool(use_params))


def job_id(st, model, ci, fold):
    return (f"{STUDY}|{st['stage']}|ts{st['t_split']:.2f}|n{st['n_traj']}|p{int(st['use_params'])}"
            f"|{model}|c{ci}|f{fold}")


def best_configs():
    rows = [r for r in DONE.values() if r.get("stage") == "main"]
    best = {}
    for m in ALL_MODELS:
        if m in BEST_CONFIG_OVERRIDE:
            best[m] = BEST_CONFIG_OVERRIDE[m]
            continue
        df = pd.DataFrame([r for r in rows if r["model"] == m])
        if len(df):
            g = df.groupby("ci")["val_mae"].agg(["mean", "count"])
            g = g[g["count"] >= len(RUN_FOLDS)]
            if len(g):
                best[m] = int(g["mean"].idxmin())
                continue
        print(f"WARNING: no complete RUN 1 results for {m}; using config 0")
        best[m] = 0
    print("best configs (by mean validation MAE over folds):",
          {m: f"c{c} {GRIDS[m][c]}" for m, c in best.items()})
    return best


def plan(run):
    jobs = []
    if run == 1:
        st = setting("main", MAIN_TSPLIT, MAIN_NTRAJ)
        for m in ALL_MODELS:
            for ci in range(len(GRIDS[m])):
                jobs += [(st, m, ci, f) for f in RUN_FOLDS]
    elif run == 2:
        best = best_configs()
        for ts in TSPLIT_SWEEP:
            st = setting("ttrain", ts, MAIN_NTRAJ)                   # new stage name: training cut only
            for m in ALL_MODELS:
                if m not in PARAM_FREE:                              # these use no training data
                    jobs += [(st, m, best[m], f) for f in RUN_FOLDS]
    elif run == 3:
        best = best_configs()
        for n in NTRAJ_SWEEP:
            st = setting("ntraj", MAIN_TSPLIT, n)
            for m in ALL_MODELS:
                if m not in PARAM_FREE:                              # these use no training data
                    jobs += [(st, m, best[m], f) for f in RUN_FOLDS]
        st = setting("noparams", MAIN_TSPLIT, MAIN_NTRAJ, use_params=False)
        for m in ALL_MODELS:
            if m not in PARAM_FREE:
                jobs += [(st, m, best[m], f) for f in RUN_FOLDS]
    else:
        raise ValueError("RUN must be 1, 2 or 3")
    return jobs


RESULTS_FILE = os.path.join(OUT_DIR, f"results_run{RUN}.jsonl")
CURVES_DIR = os.path.join(OUT_DIR, "curves")
os.makedirs(CURVES_DIR, exist_ok=True)


def run_job(st, model, ci, fold):
    set_seed(SEED)
    jid = job_id(st, model, ci, fold)
    cfg = GRIDS[model][ci]
    d = prepare(st, fold)
    nk, V, Tt = d["nk"], d["V"], d["Tt"]
    use_params = st["use_params"] and model not in PARAM_FREE
    conf = dict(study=STUDY, run=RUN, job_type_="job", job_id=jid, stage=st["stage"], t_split=st["t_split"],
                n_traj=st["n_traj"], use_params=st["use_params"], model=model, ci=ci, fold=fold, seed=SEED,
                L_IN=L_IN, H_OUT=H_OUT, n_known=nk, t_test=T_TEST, val_horizon=V, test_horizon=Tt,
                framework="tensorflow",
                **{f"hp_{k}": v for k, v in cfg.items()})
    wr = wandb.init(project=PROJECT, entity=WANDB_ENTITY, name=jid.split("|", 1)[1],
                    group=f"{STUDY}-run{RUN}-{st['stage']}", job_type=model, config=conf)
    t0 = time.time()
    extra = dict(epochs=0, n_params=0)
    if model in NEURAL:
        predictor, extra = train_neural(model, cfg, d, use_params, lambda x: wandb.log(x))
    else:
        ctx = {}
        if model == "var":
            Xn = (X_ALL[d["tr"], :nk] - d["mu"]) / d["sd"]
            ctx = dict(W=fit_var(Xn, P_ALL[d["tr"]], cfg, use_params), mu=d["mu"], sd=d["sd"],
                       use_params=use_params)
            extra["n_params"] = int(ctx["W"].size)
        fn = CLASSICAL_FN[model]
        predictor = lambda prefix, params, T: fn(prefix.astype(np.float64), params, T, cfg, ctx)

    va = d["va"]
    vm, _, _ = metrics(predictor(X_ALL[va, :nk - V], P_ALL[va], V), X_ALL[va, nk - V:nk], X_ALL[va, nk - V - 1])
    pred_te = predictor(X_ALL[TEST_IDX, :NK_TEST], P_ALL[TEST_IDX], Tt)          # test: prefix t <= 3 -> (3, 5]
    tm, per_step, per_traj = metrics(pred_te, X_ALL[TEST_IDX, NK_TEST:], X_ALL[TEST_IDX, NK_TEST - 1])
    train_s = time.time() - t0

    row = dict(study=STUDY, job_id=jid, stage=st["stage"], t_split=st["t_split"], n_traj=st["n_traj"],
               use_params=st["use_params"], model=model, ci=ci, fold=fold,
               val_mae=vm["mae"], val_mae_m=vm["mae_m"], val_mae_c=vm["mae_c"], val_da=vm["da"],
               test_mae=tm["mae"], test_mae_m=tm["mae_m"], test_mae_c=tm["mae_c"], test_da=tm["da"],
               test_diverged=tm["diverged"], n_params=int(extra["n_params"]), epochs=int(extra["epochs"]),
               train_s=train_s, per_traj_json=json.dumps(np.round(per_traj, 6).tolist()))
    wr.summary.update({k: v for k, v in row.items() if k not in ("study", "job_id")})
    tbl = wandb.Table(columns=["step", "t", "test_mae"],
                      data=[[i + 1, round((NK_TEST + i) * DT, 4), float(e)] for i, e in enumerate(per_step)])
    wandb.log({"test_mae_vs_step": tbl})
    wr.finish()

    safe = jid.replace("|", "__")
    np.savez_compressed(os.path.join(CURVES_DIR, safe + ".npz"), per_step=per_step, per_traj=per_traj,
                        **({"pred": pred_te.astype(np.float16)} if st["stage"] == "main" else {}))
    with open(RESULTS_FILE, "a") as f:
        f.write(json.dumps(row) + "\n")
    DONE[jid] = row
    return row


JOBS = plan(RUN)
todo = [j for j in JOBS if job_id(*j) not in DONE]
print(f"\nRUN {RUN}: {len(JOBS)} jobs planned, {len(JOBS) - len(todo)} already done, {len(todo)} to run\n")
job_time = {}
stopped = False
for n_done, (st, m, ci, f) in enumerate(todo, 1):
    elapsed = time.time() - T_START
    est = 1.3 * max(job_time.get(m, [60.0]))
    if elapsed + est > TIME_BUDGET_H * 3600:
        print(f"\nTIME BUDGET reached ({elapsed / 3600:.2f} h). {len(todo) - n_done + 1} jobs left: "
              f"re-run RUN {RUN} to continue (finished jobs are skipped).")
        stopped = True
        break
    t0 = time.time()
    try:
        r = run_job(st, m, ci, f)
        job_time.setdefault(m, []).append(time.time() - t0)
        print(f"[{n_done:3d}/{len(todo)}] {st['stage']:8s} ts={st['t_split']:.1f} n={st['n_traj']:3d} "
              f"p={int(st['use_params'])} {m:11s} c{ci} f{f}  val {r['val_mae']:.4f}  test {r['test_mae']:.4f} "
              f"(m {r['test_mae_m']:.4f}, c {r['test_mae_c']:.4f})  DA {r['test_da']:.1f}%  "
              f"ep {r['epochs']:2d}  {time.time() - t0:5.0f}s  [total {(time.time() - T_START) / 3600:.2f} h]",
              flush=True)
    except Exception:
        print(f"JOB FAILED: {job_id(st, m, ci, f)}")
        traceback.print_exc()
        try:
            wandb.finish(exit_code=1)
        except Exception:
            pass
    keras.backend.clear_session()                                    

df = pd.DataFrame(list(DONE.values()))
if len(df) == 0:
    print("no results yet")
    sys.exit(0)
df.to_csv(os.path.join(OUT_DIR, f"all_rows_run{RUN}.csv"), index=False)
MET = ["test_mae", "test_mae_m", "test_mae_c", "test_da", "val_mae", "test_diverged"]
agg = (df.groupby(["stage", "t_split", "n_traj", "use_params", "model", "ci"])[MET + ["fold"]]
         .agg({**{k: ["mean", "std"] for k in MET}, "fold": "count"}))
agg.columns = [f"{a}_{b}" for a, b in agg.columns]
agg = agg.reset_index()
agg.to_csv(os.path.join(OUT_DIR, f"aggregate_run{RUN}.csv"), index=False)

best = best_configs() if (df["stage"] == "main").any() else {m: 0 for m in ALL_MODELS}
sel = agg[agg.apply(lambda r: r["ci"] == best.get(r["model"], 0), axis=1)].copy()


def fmt_table(t):
    lines = [f"{'model':12s}{'cfg':>5s}{'folds':>6s}{'test MAE':>18s}{'(m)':>9s}{'(c)':>9s}{'DA %':>13s}"
             f"{'val MAE':>10s}{'diverged':>10s}"]
    for _, r in t.sort_values("test_mae_mean").iterrows():
        lines.append(f"{r['model']:12s}{'c' + str(int(r['ci'])):>5s}{int(r['fold_count']):>6d}"
                     f"{r['test_mae_mean']:>10.4f} ± {np.nan_to_num(r['test_mae_std']):.4f}"
                     f"{r['test_mae_m_mean']:>9.4f}{r['test_mae_c_mean']:>9.4f}"
                     f"{r['test_da_mean']:>7.1f} ± {np.nan_to_num(r['test_da_std']):3.1f}"
                     f"{r['val_mae_mean']:>10.4f}{r['test_diverged_mean']:>10.4f}")
    return "\n".join(lines)


report = []
for keys, t in sel.groupby(["stage", "t_split", "n_traj", "use_params"]):
    head = f"\n=== stage={keys[0]}  t_split={keys[1]:.2f}  n_traj={keys[2]}  use_params={keys[3]} (best configs) ==="
    report += [head, fmt_table(t)]
report_txt = "\n".join(report)
print(report_txt)
open(os.path.join(OUT_DIR, f"report_run{RUN}.txt"), "w").write(report_txt + "\n")

# ----- figures -----
figs = {}
main_sel = sel[sel["stage"] == "main"].sort_values("test_mae_mean")
if len(main_sel):
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(main_sel["model"], main_sel["test_mae_mean"], yerr=main_sel["test_mae_std"].fillna(0), capsize=4)
    ax.set(ylabel="test MAE (mean ± std over folds)", title=f"Main: t_split={MAIN_TSPLIT}, n_traj={MAIN_NTRAJ}")
    plt.xticks(rotation=30); plt.tight_layout()
    figs["main_test_mae"] = fig

    ST_MAIN = setting("main", MAIN_TSPLIT, MAIN_NTRAJ)

    def fold_mean(model, ci, key):
        """Fold mean of a saved curve ('per_step' or 'per_traj'). Looks in this session's curves folder, in
        attached outputs of earlier sessions (/kaggle/input/.../curves) and, for per_traj, in the wandb rows."""
        out = []
        for f in RUN_FOLDS:
            jid = job_id(ST_MAIN, model, ci, f)
            name = jid.replace("|", "__") + ".npz"
            files = [p for p in [os.path.join(CURVES_DIR, name)] if os.path.exists(p)] or \
                glob.glob(f"/kaggle/input/**/curves/{name}", recursive=True)
            if files:
                out.append(np.load(files[0])[key])
            elif key == "per_traj" and DONE.get(jid, {}).get("per_traj_json"):
                out.append(np.array(json.loads(DONE[jid]["per_traj_json"])))
        return np.mean(out, 0) if out else None

    fig, ax = plt.subplots(figsize=(9, 4.5))
    t_axis = (NK_TEST + np.arange(NPTS - NK_TEST)) * DT
    for _, r in main_sel.iterrows():
        c = fold_mean(r["model"], int(r["ci"]), "per_step")
        if c is not None:
            ax.plot(t_axis, c, label=r["model"], lw=1.2)
    ax.set(xlabel="t", ylabel="test MAE", yscale="log", title="Test MAE vs time (best configs, fold mean)")
    ax.legend(fontsize=7, ncol=2); plt.tight_layout()
    figs["main_error_vs_time"] = fig

    #  per-trajectory test MAE in the (Omega, Delta)
    maps = [(r["model"], fold_mean(r["model"], int(r["ci"]), "per_traj")) for _, r in main_sel.iterrows()]
    maps = [(m, e) for m, e in maps if e is not None]
    if maps:
        ncol = 4
        nrow = math.ceil(len(maps) / ncol)
        fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 3.9 * nrow), squeeze=False, constrained_layout=True)
        for ax, (m, e) in zip(axes.ravel(), maps):
            sc = ax.scatter(OMEGA[TEST_IDX], DELTA[TEST_IDX], c=e, s=25, cmap="viridis")
            fig.colorbar(sc, ax=ax)
            ax.set(xlabel="Omega", ylabel="Delta", title=f"{m} (MAE {e.mean():.4f})")
        for ax in axes.ravel()[len(maps):]:
            ax.axis("off")
        figs["omega_delta_maps"] = fig
        bins = [0, 0.5, 1.0, 1.5, 2.01]
        absom = np.abs(OMEGA[TEST_IDX])
        tab = pd.DataFrame({m: [e[(absom >= a) & (absom < b)].mean() for a, b in zip(bins[:-1], bins[1:])]
                            for m, e in maps}, index=[f"|Omega| in [{a}, {b})" for a, b in zip(bins[:-1], bins[1:])]).T
        tab.to_csv(os.path.join(OUT_DIR, f"mae_by_omega_run{RUN}.csv"))
        print("\nTest MAE by |Omega| (question 2):\n" + tab.round(4).to_string())
    print(f"(Omega, Delta) maps drawn for {len(maps)} of {len(main_sel)} models "
          f"(the others need their curve files: attach the RUN 1 output as input, or re-run those jobs)")

for stage, xlabel in (("ttrain", "training time steps per trajectory (t <= t_train)"),
                      ("ntraj", "training trajectories per fold (4/5 of N_traj)"),
                      ("tsplit", "t_split (training AND test prefix t <= t_split, forecast until t = 5)")):
    s = sel[sel["stage"] == stage]
    if not len(s):
        continue
    s = pd.concat([s, main_sel])
    if stage != "tsplit":                                              # same test task: constant reference lines
        s = s[~s["model"].isin(PARAM_FREE)]
    fig, ax = plt.subplots(figsize=(10, 5))
    for m, g in s.groupby("model"):
        g = g.sort_values(["t_split", "n_traj"])
        x = {"ttrain": (g["t_split"] / DT).round() + 1, "ntraj": g["n_traj"] * (K_FOLDS - 1) / K_FOLDS,
             "tsplit": g["t_split"]}[stage]
        ax.errorbar(x, g["test_mae_mean"], yerr=g["test_mae_std"].fillna(0), marker="o", capsize=3, label=m)
    for m, ls, col in zip(PARAM_FREE, ["--", ":", "-.", "--"], ["gray", "gray", "black", "black"]):
        if stage != "tsplit" and m in set(main_sel["model"]):         # no training data -> constant
            ax.axhline(float(main_sel.set_index("model").loc[m, "test_mae_mean"]), color=col, ls=ls,
                       label=f"{m} (no training)")
    title = "Test MAE vs t_split (test task changes with t_split)" if stage == "tsplit" else \
        "Test MAE, t in (3, 5] (best configs, same test task)"
    ax.set(xlabel=xlabel, ylabel="test MAE", yscale="log", title=title)
    if stage == "ntraj":
        ax.set_xscale("log")
        ticks = sorted(set(s["n_traj"] * (K_FOLDS - 1) / K_FOLDS))
        ax.set_xticks(ticks, [f"{v:g}" for v in ticks]); ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.legend(fontsize=7, bbox_to_anchor=(1.01, 1), loc="upper left"); plt.tight_layout()
    figs[f"sweep_{stage}"] = fig

s = sel[(sel["stage"] == "noparams")]
if len(s) and len(main_sel):
    mm = main_sel.set_index("model")["test_mae_mean"]
    s = s[s["model"].isin(mm.index)]
    fig, ax = plt.subplots(figsize=(9, 4))
    xs = np.arange(len(s))
    ax.bar(xs - 0.2, [mm[m] for m in s["model"]], 0.4, label="with (Omega, Delta)")
    ax.bar(xs + 0.2, s["test_mae_mean"], 0.4, label="without")
    ax.set_xticks(xs); ax.set_xticklabels(s["model"], rotation=30)
    ax.set(ylabel="test MAE", title="Ablation: parameter inputs"); ax.legend(); plt.tight_layout()
    figs["ablation_params"] = fig

for k, fig in figs.items():
    fig.savefig(os.path.join(OUT_DIR, f"{k}_run{RUN}.png"), dpi=120)

try:
    wr = wandb.init(project=PROJECT, entity=WANDB_ENTITY, name=f"summary-run{RUN}",
                    group=f"{STUDY}-summary", job_type="summary",
                    config=dict(study=STUDY, run=RUN, job_type_="summary"))
    wandb.log({k: wandb.Image(fig) for k, fig in figs.items()})
    wandb.log({"aggregate": wandb.Table(dataframe=agg), "best_configs": wandb.Table(dataframe=sel)})
    wr.finish()
except Exception as e:
    print("wandb summary logging failed:", e)

print(f"\n{'STOPPED EARLY (time budget) - re-run to finish' if stopped else 'RUN COMPLETE'}. "
      f"Total {(time.time() - T_START) / 3600:.2f} h. Files in {OUT_DIR}")
