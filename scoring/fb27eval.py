"""Model checks and scoring shared by the CI scorer and local_check.py.

A submission is a model.onnx plus a config.json:
    {
      "model": 1,                         # 1 or 2
      "channels": ["Ay", ...],     # input channels, in the order the model expects
      "window": 10,                       # samples of history per prediction (1 = current sample only)
      "layout": "flat",                   # how the window is laid out, see LAYOUTS
      "name": "Optional display name"
    }

The scorer slides a window over each run. For the prediction at sample t it passes
only samples t-window+1 ... t (the oldest first). Before the run has `window`
samples, the first sample is repeated. The model must return beta in degrees for
sample t. Future samples are never given to the model, so look-ahead is impossible.
"""

import io
import json
import math
import zipfile

import numpy as np
import onnx
import onnxruntime as ort
import yaml

LAYOUTS = {
    # name : description
    "flat": "[batch, window*channels], time-major: x(t-W+1) ch1..chC, ..., x(t) ch1..chC "
            "(MATLAB featureInputLayer)",
    "BTC": "[batch, window, channels] (PyTorch batch_first=True)",
    "TBC": "[window, batch, channels] (PyTorch batch_first=False)",
    "BCT": "[batch, channels, window] (Conv1d / MATLAB sequence export)",
}
ALLOWED_DOMAINS = {"", "ai.onnx", "ai.onnx.ml"}
FLOAT_TYPES = {onnx.TensorProto.FLOAT, onnx.TensorProto.DOUBLE, onnx.TensorProto.FLOAT16,
               onnx.TensorProto.BFLOAT16}


class SubmissionError(Exception):
    """A problem with the submission that is shown to the competitor."""


def load_config(path="competition.yaml"):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["models"] = {int(k): v for k, v in cfg["models"].items()}
    return cfg


# ---------------------------------------------------------------- data

def read_run_csv(data, columns=None):
    """Read a run from a CSV path or CSV bytes into {column: float array}.
    Unnamed CarSim columns ("(null)") are dropped. Pass columns to read only those."""
    import pandas as pd
    src = io.BytesIO(data) if isinstance(data, bytes) else data
    usecols = None if columns is None else (lambda c: c.strip() in set(columns))
    df = pd.read_csv(src, skipinitialspace=True, usecols=usecols,
                     compression="infer" if not isinstance(data, bytes) else
                     ("gzip" if data[:2] == b"\x1f\x8b" else None))
    df.columns = [c.strip() for c in df.columns]
    return {c: df[c].to_numpy(dtype=np.float64) for c in df.columns if not c.startswith("(null)")}


# ---------------------------------------------------------------- submission bundle

def unpack_bundle(zip_bytes, max_bytes):
    try:
        zf = zipfile.ZipFile(io.BytesIO(zip_bytes))
    except zipfile.BadZipFile:
        raise SubmissionError("the decrypted submission is not a zip file")
    found = {}
    for info in zf.infolist():
        base = info.filename.replace("\\", "/").rsplit("/", 1)[-1]
        if base in ("model.onnx", "config.json"):
            if info.file_size > max_bytes:
                raise SubmissionError(f"{base} is larger than the {max_bytes // 2**20} MB limit")
            found[base] = zf.read(info)
    for need in ("model.onnx", "config.json"):
        if need not in found:
            raise SubmissionError(f"the submission does not contain {need}")
    try:
        sub_cfg = json.loads(found["config.json"].decode("utf-8-sig"))
    except Exception:
        raise SubmissionError("config.json is not valid JSON")
    return found["model.onnx"], sub_cfg


def check_submission_config(sub_cfg, comp, expected_model=None):
    if not isinstance(sub_cfg, dict):
        raise SubmissionError("config.json must be a JSON object")
    try:
        model = int(sub_cfg.get("model"))
    except (TypeError, ValueError):
        raise SubmissionError('config.json needs "model": 1 or 2')
    if model not in comp["models"]:
        raise SubmissionError(f'"model" must be one of {sorted(comp["models"])}')
    if expected_model is not None and model != expected_model:
        raise SubmissionError(f"config.json says model {model}, but the file is model{expected_model}.sub")
    chans = sub_cfg.get("channels")
    if isinstance(chans, str):
        chans = [chans]
    if not isinstance(chans, list) or not chans or not all(isinstance(c, str) for c in chans):
        raise SubmissionError('"channels" must be a list of channel names')
    allowed = comp["models"][model]["channels"]
    bad = [c for c in chans if c not in allowed]
    if bad:
        raise SubmissionError(f"channel(s) not allowed for model {model}: {bad}. Allowed: {allowed}")
    if len(set(chans)) != len(chans):
        raise SubmissionError('"channels" lists the same channel twice')
    try:
        window = int(sub_cfg.get("window", 1))
    except (TypeError, ValueError):
        raise SubmissionError('"window" must be a whole number')
    if not 1 <= window <= comp["max_window"]:
        raise SubmissionError(f'"window" must be between 1 and {comp["max_window"]}')
    layout = sub_cfg.get("layout", "flat")
    if layout not in LAYOUTS:
        raise SubmissionError(f'"layout" must be one of {list(LAYOUTS)}')
    name = str(sub_cfg.get("name", ""))[:40]
    return {"model": model, "channels": chans, "window": window, "layout": layout, "name": name}


# ---------------------------------------------------------------- model checks

def _graphs(graph):
    yield graph
    for node in graph.node:
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                yield from _graphs(attr.g)
            elif attr.type == onnx.AttributeProto.GRAPHS:
                for g in attr.graphs:
                    yield from _graphs(g)


def _numel(tensor):
    return int(np.prod(tensor.dims)) if len(tensor.dims) else 1


def count_parameters(model):
    """Count every floating-point number stored in the model (weights, biases,
    normalization constants). Integer tensors such as reshape shapes are not counted."""
    total = 0
    for g in _graphs(model.graph):
        for init in g.initializer:
            if init.data_type in FLOAT_TYPES:
                total += _numel(init)
        for node in g.node:
            if node.op_type == "Constant":
                for attr in node.attribute:
                    if attr.type == onnx.AttributeProto.TENSOR and attr.t.data_type in FLOAT_TYPES:
                        total += _numel(attr.t)
                    elif attr.name in ("value_float",):
                        total += 1
                    elif attr.name in ("value_floats",):
                        total += len(attr.floats)
    return total


def check_model(onnx_bytes, comp):
    if len(onnx_bytes) > comp["max_file_mb"] * 2**20:
        raise SubmissionError(f"model.onnx is larger than {comp['max_file_mb']} MB")
    try:
        model = onnx.load_from_string(onnx_bytes)
    except Exception:
        raise SubmissionError("model.onnx could not be read as an ONNX model")
    for g in _graphs(model.graph):
        for t in g.initializer:
            if t.data_location == onnx.TensorProto.EXTERNAL:
                raise SubmissionError("model.onnx uses external weight files; save all weights inside the .onnx")
        for node in g.node:
            if node.domain not in ALLOWED_DOMAINS:
                raise SubmissionError(f"model.onnx uses a custom operator ({node.domain}::{node.op_type}); "
                                      "only standard ONNX operators are allowed")
    for opset in model.opset_import:
        if opset.domain not in ALLOWED_DOMAINS:
            raise SubmissionError(f"model.onnx imports a custom operator set ({opset.domain})")
    try:
        onnx.checker.check_model(model)
    except Exception as exc:
        raise SubmissionError(f"model.onnx failed the ONNX checker: {str(exc)[:300]}")
    n_params = count_parameters(model)
    if n_params > comp["max_parameters"]:
        raise SubmissionError(f"model has {n_params:,} parameters, over the {comp['max_parameters']:,} limit")
    return n_params


# ---------------------------------------------------------------- running

class Runner:
    def __init__(self, onnx_bytes, sub):
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        try:
            self.sess = ort.InferenceSession(onnx_bytes, so, providers=["CPUExecutionProvider"])
        except Exception as exc:
            raise SubmissionError(f"onnxruntime could not load the model: {str(exc)[:300]}")
        ins = self.sess.get_inputs()
        if len(ins) != 1:
            raise SubmissionError(f"the model must have exactly 1 input, it has {len(ins)}")
        self.inp = ins[0]
        self.out_name = self.sess.get_outputs()[0].name
        self.dtype = np.float64 if "double" in self.inp.type else np.float32
        if "float" not in self.inp.type and "double" not in self.inp.type:
            raise SubmissionError(f"the model input must be float, not {self.inp.type}")
        self.W, self.C, self.layout = sub["window"], len(sub["channels"]), sub["layout"]
        shape = list(self.inp.shape)
        expect = {"flat": [None, self.W * self.C], "BTC": [None, self.W, self.C],
                  "TBC": [self.W, None, self.C], "BCT": [None, self.C, self.W]}[self.layout]
        if len(shape) != len(expect):
            raise SubmissionError(f"model input has shape {shape}, but layout '{self.layout}' with "
                                  f"window={self.W} and {self.C} channels needs "
                                  f"{['batch' if e is None else e for e in expect]}")
        self.batch_axis = expect.index(None)
        for i, (s, e) in enumerate(zip(shape, expect)):
            if e is not None and isinstance(s, int) and s != e:
                raise SubmissionError(f"model input has shape {shape}, but layout '{self.layout}' with "
                                      f"window={self.W} and {self.C} channels needs "
                                      f"{['batch' if e is None else e for e in expect]}")
        b = shape[self.batch_axis]
        if isinstance(b, int) and b not in (1, -1):
            raise SubmissionError(f"the batch dimension of the model input is fixed at {b}; it must be 1 or dynamic")
        self.batch = 1 if isinstance(b, int) else 2048

    def _arrange(self, win):
        # win: [B, W, C], oldest sample first
        if self.layout == "flat":
            return win.reshape(win.shape[0], -1)
        if self.layout == "BTC":
            return win
        if self.layout == "TBC":
            return np.ascontiguousarray(win.transpose(1, 0, 2))
        return np.ascontiguousarray(win.transpose(0, 2, 1))  # BCT

    def _run(self, x, B):
        out = np.asarray(self.sess.run([self.out_name], {self.inp.name: x})[0], dtype=np.float64)
        if out.size == B:
            return out.reshape(B)
        if out.size == B * self.W:  # sequence output: take the newest time step
            if self.layout == "TBC":
                return out.reshape(self.W, B)[-1]
            return out.reshape(B, self.W)[:, -1]
        raise SubmissionError(f"model output has shape {list(out.shape)}; expected one beta value per window")

    def predict(self, X):
        """X: [N, C] raw signals for one run. Returns [N] beta predictions (deg)."""
        X = X.astype(self.dtype)
        N = X.shape[0]
        Xp = np.concatenate([np.repeat(X[:1], self.W - 1, axis=0), X], axis=0)
        windows = np.lib.stride_tricks.sliding_window_view(Xp, (self.W, self.C))[:, 0]  # [N, W, C]
        preds = np.empty(N)
        bs = self.batch
        if bs > 1:
            try:  # some exports claim a dynamic batch but only work with 1
                self._run(self._arrange(windows[:2]), min(2, N))
            except Exception:
                bs = 1
        try:
            for i in range(0, N, bs):
                chunk = windows[i:i + bs]
                preds[i:i + len(chunk)] = self._run(self._arrange(chunk), len(chunk))
        except SubmissionError:
            raise
        except Exception as exc:
            raise SubmissionError(f"the model failed while running: {str(exc)[:300]}")
        if not np.all(np.isfinite(preds)):
            raise SubmissionError("the model produced NaN or Inf outputs")
        return preds


def evaluate(onnx_bytes, sub, runs, comp):
    """Return (rmse_deg, n_scored_samples) over all runs."""
    runner = Runner(onnx_bytes, sub)
    sq, n = 0.0, 0
    for run in runs:
        missing = [c for c in sub["channels"] if c not in run]
        if missing:
            raise RuntimeError(f"data file is missing channels {missing}")  # maintainer problem
        X = np.stack([run[c] for c in sub["channels"]], axis=1)
        X = np.nan_to_num(X)
        pred = runner.predict(X)
        truth = run[comp["truth_column"]]
        mask = np.isfinite(truth) & (run[comp["speed_column"]] >= comp["min_speed"])
        err = (pred[mask] - truth[mask] + 180.0) % 360.0 - 180.0  # beta wraps at +/-180 deg
        sq += float(np.sum(err ** 2))
        n += int(mask.sum())
    if n == 0:
        raise RuntimeError("no samples to score")
    return math.sqrt(sq / n), n
