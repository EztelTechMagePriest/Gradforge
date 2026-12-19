"""Check every tensor op against NumPy.

Usage: gradcheck.py <path to gradcheck_dump>

The expected gradients come from central differences of the NumPy forward functions below, so no
backward formula is written twice: a wrong derivation cannot hide by being wrong in both places.
"""

import subprocess
import sys

import numpy as np

EPS = 1e-5
# f32 gradients are compared with a float64 reference, so they can only match to float precision.
TOLERANCE = {"f64": 1e-7, "f32": 1e-4}
REQUIRED = {"matmul", "add", "relu", "log_softmax", "nll", "mean", "mlp"}


def log_softmax(x):
    shifted = x - x.max(axis=1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


def nll(log_probs, target):
    return -log_probs[np.arange(len(target)), target]


def mlp(x, w1, b1, w2, b2, target):
    hidden = np.maximum(x @ w1 + b1, 0)
    return nll(log_softmax(hidden @ w2 + b2), target).mean()


FORWARD = {
    "matmul": lambda a, b: a @ b,
    "add": lambda a, b: a + b,
    "relu": lambda x: np.maximum(x, 0),
    "log_softmax": log_softmax,
    "nll": nll,
    "mean": np.mean,
    "mlp": mlp,
}


def parse(text):
    cases = []
    for line in text.splitlines():
        role, *fields = line.split()
        if role == "case":
            cases.append({"op": fields[0], "dtype": fields[1], "in": [], "grad": [], "target": []})
            continue
        rank = int(fields[0])
        shape = tuple(int(d) for d in fields[1 : 1 + rank])
        dtype = np.int64 if role == "target" else np.float64
        value = np.array(fields[1 + rank :], dtype=dtype).reshape(shape)
        if role in ("in", "grad", "target"):
            cases[-1][role].append(value)
        else:
            cases[-1][role] = value
    return cases


def relative_error(actual, expected):
    if actual.shape != expected.shape:
        raise ValueError(f"shape {actual.shape}, expected {expected.shape}")
    scale = max(np.abs(actual).max(), np.abs(expected).max(), 1e-8)
    return np.abs(actual - expected).max() / scale


def numeric_gradient(f, inputs, index, seed):
    x = inputs[index]
    grad = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        original = x[i]
        x[i] = original + EPS
        up = np.sum(seed * f(*inputs))
        x[i] = original - EPS
        down = np.sum(seed * f(*inputs))
        x[i] = original
        grad[i] = (up - down) / (2 * EPS)
    return grad


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    dump = subprocess.run([sys.argv[1]], check=True, capture_output=True, text=True).stdout
    cases = parse(dump)
    failures = 0
    print(f"{'op':<12} {'type':<5} {'input shapes':<36} {'forward':>9} {'gradient':>9}")
    for case in cases:
        def f(*inputs):
            return FORWARD[case["op"]](*inputs, *case["target"])

        inputs = case["in"]
        forward = relative_error(case["out"], np.asarray(f(*inputs)))
        gradient = max(
            relative_error(actual, numeric_gradient(f, inputs, i, case["seed"]))
            for i, actual in enumerate(case["grad"])
        )
        # `not <=` so that NaN counts as a failure.
        ok = not (not forward <= TOLERANCE[case["dtype"]] or not gradient <= TOLERANCE[case["dtype"]])
        ok = ok and len(case["grad"]) == len(inputs)
        failures += not ok
        shapes = " ".join(str(x.shape).replace(" ", "") for x in inputs)
        print(
            f"{case['op']:<12} {case['dtype']:<5} {shapes:<36} {forward:9.1e} {gradient:9.1e}"
            f"{'' if ok else '  FAIL'}"
        )

    # Guards against an empty or truncated dump passing as a success.
    for dtype in TOLERANCE:
        missing = REQUIRED - {c["op"] for c in cases if c["dtype"] == dtype}
        if missing:
            print(f"missing {dtype} cases: {sorted(missing)}")
            failures += 1
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
