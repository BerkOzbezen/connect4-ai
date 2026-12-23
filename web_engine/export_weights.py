"""Checkpoints -> flat float32 files for engine.cpp (BatchNorm folded into convs)."""
import sys, zipfile, pickle, collections
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
try:
    import torch
    def load(p): return {k: v.numpy() for k, v in torch.load(p, map_location="cpu", weights_only=False)["model_state"].items()}
except ImportError:  # minimal reader, no torch needed
    DT = {"FloatStorage": np.float32, "LongStorage": np.int64, "DoubleStorage": np.float64, "ByteStorage": np.uint8}
    def load(p):
        z = zipfile.ZipFile(p); pk = [n for n in z.namelist() if n.endswith("data.pkl")][0]; base = pk[:-8]
        def rebuild(st, off, size, stride, *a):
            return np.lib.stride_tricks.as_strided(st[off:], size, [s * st.itemsize for s in stride]).copy()
        class U(pickle.Unpickler):
            def find_class(self, m, n):
                if n in DT: return n
                if n == "_rebuild_tensor_v2": return rebuild
                if n == "_rebuild_device_tensor_from_numpy": return lambda *a: a[0]
                if (m, n) == ("collections", "OrderedDict"): return collections.OrderedDict
                return lambda *a, **k: None
            def persistent_load(self, pid): return np.frombuffer(z.read(base + "data/" + pid[2]), DT[pid[1]])
        return U(z.open(pk)).load()["model_state"]
out = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "docs/engine"); out.mkdir(parents=True, exist_ok=True)
def last(run): return max((ROOT / "runs" / run).glob("ckpt_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
def ker(w): return np.ascontiguousarray(w.transpose(2, 3, 1, 0)).ravel()  # k,k,in,out
def fold(s, c, b):
    g = s[b + ".weight"] / np.sqrt(s[b + ".running_var"] + 1e-5)
    return s[c + ".weight"] * g[:, None, None, None], s[b + ".bias"] - s[b + ".running_mean"] * g
s = load(last("az_run2_long")); L = []
def c3(c, b): w, bi = fold(s, c, b); L.extend([ker(w), bi])
c3("stem.0", "stem.1")
for i in range(5): c3(f"blocks.{i}.conv1", f"blocks.{i}.bn1"); c3(f"blocks.{i}.conv2", f"blocks.{i}.bn2")
w, b = fold(s, "policy_conv.0", "policy_conv.1"); L += [w.ravel(), b, s["policy_fc.weight"].ravel(), s["policy_fc.bias"]]
w, b = fold(s, "value_conv.0", "value_conv.1"); L += [w.ravel(), b]
for k in ("value_fc1", "value_fc2"): L += [s[k + ".weight"].ravel(), s[k + ".bias"]]
np.concatenate(L).astype("<f4").tofile(out / "az.bin")
s = load(last("td_cnn_run1")); L = []
for i in (0, 2, 4, 6): L += [ker(s[f"conv.{i}.weight"]), s[f"conv.{i}.bias"]]
L += [s["head.1.weight"].reshape(128, 64, 6, 7).transpose(0, 2, 3, 1).ravel(), s["head.1.bias"], s["head.3.weight"].ravel(), s["head.3.bias"]]
np.concatenate(L).astype("<f4").tofile(out / "td.bin")
s = load(last("td_linear_run1"))
np.concatenate([s["linear.weight"].ravel(), s["linear.bias"]]).astype("<f4").tofile(out / "lin.bin")
