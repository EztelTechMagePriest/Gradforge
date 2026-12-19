# gradforge

A neural network and reverse-mode autodiff engine in C++20, using only the standard library.

Scalar autograd, a tensor engine, MNIST training, and tools to inspect the trained network.

## Architecture

```mermaid
flowchart TD
    subgraph scalar [Scalar engine, educational]
        MLP["MLP / Layer / Neuron (nn.hpp)"] --> Value["Value / Node (value.hpp)"]
    end
    subgraph tensor [Tensor engine]
        Ops["ops (ops.hpp)"] --> Var["Var / VarNode (ops.hpp)"]
        Ops --> Matmul["matmul kernels (matmul.hpp)"]
        Var --> Tensor["Tensor (tensor.hpp)"]
        Matmul --> Tensor
    end
    subgraph training [MNIST]
        App["apps/mnist.cpp"] --> Net["Network (network.hpp)"]
        App --> Optim["Sgd, Adam (optim.hpp)"]
        App --> Data["MnistSet (mnist.hpp)"] --> Idx["IDX parser (idx.hpp)"]
        App --> Weights["weight files (serialize.hpp)"]
        InspectApp["apps/inspect.cpp"] --> Inspect["confusion matrix, ASCII digits, PGM (inspect.hpp)"]
        InspectApp --> Weights
        Inspect --> Net
        Inspect --> Data
    end
    Net --> Ops
    Optim --> Var
    Value --> Graph["topological order, iterative release (graph.hpp)"]
    Var --> Graph
```

Evaluating an expression builds a DAG whose edges point from each output to its inputs.
`backward()` orders that DAG topologically and applies each node's local rule in reverse.

`Tensor<T>` is plain data: row-major, move-only, copied only through `clone()`. `Var<T>` is the
handle that places a tensor in a graph.

### Ownership

Nodes are held by `std::shared_ptr`, so a graph is freed when its loss goes out of scope while
parameters, which the network also holds, survive. The cost is an allocation per node and poor
cache locality. An arena would fix both, but it makes the topological sort redundant (creation
order is already topological) and can hide stale handles from AddressSanitizer.

Two consequences worth knowing:

- Backward closures capture a raw pointer to their own node. A `shared_ptr` would be a cycle.
- Node destructors unlink children iteratively. The default one recurses once per graph level.

## The math

For a scalar loss `L` and a node `v`, write `v̄ = ∂L/∂v`. Reverse mode sums over every consumer
`u` of `v`:

    v̄ = Σ_u  ū · ∂u/∂v

That sum is why each rule uses `+=`, and why a node may only propagate once all its consumers have.
Leaf gradients accumulate across `backward()` calls until `zero_grad()`. Interior gradients are
reset on every call.

### Scalar ops

| Op | Forward | Backward |
|---|---|---|
| add | `c = a + b` | `ā += c̄`, `b̄ += c̄` |
| sub | `c = a − b` | `ā += c̄`, `b̄ −= c̄` |
| mul | `c = a · b` | `ā += b · c̄`, `b̄ += a · c̄` |
| div | `c = a / b` | `ā += c̄ / b`, `b̄ −= c̄ · c / b` |
| pow | `c = aᵏ`, `k` constant | `ā += k · aᵏ⁻¹ · c̄` |
| exp | `c = eᵃ` | `ā += c · c̄` |
| log | `c = ln a` | `ā += c̄ / a` |
| tanh | `c = tanh a` | `ā += (1 − c²) · c̄` |
| relu | `c = max(a, 0)` | `ā += c̄` if `a > 0`, else nothing |

### Tensor ops

| Op | Forward | Backward |
|---|---|---|
| matmul | `C = A B` | `Ā += C̄ Bᵀ`, `B̄ += Aᵀ C̄` |
| add | `C = A + B`, broadcasting | `Ā`, `B̄` `+= C̄` summed over each broadcast dimension |
| relu | `C = max(X, 0)` | `X̄ += C̄` where `X > 0` |
| log_softmax | `yⱼ = xⱼ − log Σₖ e^{xₖ}` per row | `x̄ⱼ += ȳⱼ − e^{yⱼ} Σₖ ȳₖ` |
| nll | `lᵢ = −y[i, tᵢ]` | `ȳ[i, tᵢ] −= l̄ᵢ` |
| mean | `m = (1/n) Σ xᵢ` | `x̄ᵢ += m̄ / n` |

**Matmul.** `Cᵢⱼ = Σₖ Aᵢₖ Bₖⱼ`, so `Aᵢₖ` affects row `i` of `C` with weights `Bₖⱼ`. Hence
`Āᵢₖ = Σⱼ C̄ᵢⱼ Bₖⱼ`, which is `C̄ Bᵀ`. The other side is symmetric.

**Cross-entropy.** Chaining `log_softmax`, `nll` and `mean` gives `(softmax(x) − onehot(t)) / n`:
the prediction minus the truth.

**Why log-softmax is one op.** `e^{1000}` overflows, so computing softmax and then its log gives
NaN. Subtracting the row maximum `m` first makes every exponent at most 0, and the largest term
is exactly `e⁰ = 1`, so the sum can neither overflow nor reach zero.

### Initialisation and optimisers

**He initialisation.** Weights are drawn with variance `2/n` for `n` inputs. A sum of `n` terms
has `n` times the variance of one, and ReLU then discards half the signal, so `2/n` keeps its
magnitude constant from layer to layer.

**SGD with momentum.** `v ← μv + g`, `p ← p − ηv`. Consistent gradients build up to an effective
step of `η/(1−μ)`, and oscillating ones cancel.

**Adam.** `m ← β₁m + (1−β₁)g`, `s ← β₂s + (1−β₂)g²`, `p ← p − η m̂ / (√ŝ + ε)`, where
`m̂ = m/(1−β₁ᵗ)` and `ŝ = s/(1−β₂ᵗ)` undo the bias from starting at zero. Dividing by `√ŝ` gives
every parameter its own step size, independent of its gradient's scale.

## File formats and untrusted input

Bad files are reported through `Result<T>`, a small stand-in for C++23's `std::expected`.
Programming errors, such as shape mismatches, throw.

- **IDX.** The magic number, rank, dimension product and exact file size are checked before
  anything is copied, so memory use is bounded by the file's size. Labels must be below 10.
- **Weights** (`.gfw`). Magic, version, shapes, little-endian `float32` data, CRC-32. The checksum
  catches corruption, not tampering, so every field is validated even when it matches, and NaN or
  infinite weights are rejected. Saving writes a temporary file and renames it.

## Build and run

Needs CMake 3.25+, Ninja, GCC 13+ or Clang 17+, and Poetry for the NumPy gradient check. The first
configure downloads GoogleTest.

```sh
poetry --project tools install
cmake --preset debug && cmake --build --preset debug && ctest --preset debug
cmake --preset release && cmake --build --preset release
./build/release/moons
./build/release/bench_matmul
```

`debug` enables AddressSanitizer and UBSan. Add `-DGRADFORGE_OPENMP=ON` when configuring for
parallel matmul. Train on MNIST (run from the
repository root; output goes to `results/`):

```sh
sh tools/fetch_mnist.sh
./build/release/mnist sgd
./build/release/mnist adam 20    # optional epoch count, default 10
poetry --project tools run python tools/plot.py
```

Inspect a trained network. This prints the confusion matrix and the 10 most confident mistakes, and
writes the first-layer weights as one image, `results/sgd.pgm`:

```sh
./build/release/inspect results/sgd.gfw
```

Each 28×28 tile is one hidden neuron. Mid-grey is a weight of zero, lighter is positive, darker is
negative. Tiles are scaled separately, so brightness cannot be compared between them.

Fuzz the IDX parser (needs Clang). New inputs go to the first directory, seeds are read from the
second:

```sh
cmake --preset fuzz && cmake --build --preset fuzz
mkdir -p build/corpus && ./build/fuzz/idx_fuzz -max_len=256 -max_total_time=60 build/corpus fuzz/corpus
```

To see the gradient check in detail:

```sh
poetry --project tools run python tools/gradcheck.py build/release/gradcheck_dump
```

On a host that is not Linux, `tools/Dockerfile` provides an Arch toolchain:

```sh
docker build -t gradforge-dev - < tools/Dockerfile
docker run --rm -it --cap-add=SYS_PTRACE -v "$PWD:/src" -v gradforge-build:/src/build gradforge-dev
```

## Results

Measured with GCC 16.2, `release` preset, i5-11400H (6 cores, 12 threads), Arch container.

**MNIST.** 784-128-64-10, batch 64, single thread, about 1.1 to 1.6 s per epoch. Both optimisers
start from the same weights and see the same batches.

| Epoch | SGD train loss | SGD test acc. | Adam train loss | Adam test acc. |
|---|---|---|---|---|
| 1 | 0.2430 | 96.10% | 0.2595 | 95.89% |
| 2 | 0.1096 | 97.10% | 0.1128 | 96.48% |
| 3 | 0.0784 | 97.03% | 0.0789 | 97.36% |
| 5 | 0.0491 | 97.52% | 0.0466 | 97.72% |
| 10 | 0.0201 | **97.91%** | 0.0181 | **97.66%** |

SGD uses η = 0.05, μ = 0.9; Adam uses η = 0.001. This is one seed, and with 10,000 test images the
sampling error on accuracy is about 0.15 points, so the final gap does not show a winner.

**Mistakes.** The SGD network gets 209 of 10,000 test images wrong. Its most common confusions are
7 read as 9 (14 times), 5 as 3 (13), 2 as 7 (12) and 4 as 9 (12). It is lowest on 7 (96.69% recall)
and highest on 0 (99.49%). Its ten most confident mistakes are all made with at least 99.96%
confidence: the softmax output says how far apart the scores are, not how likely it is to be right.

**Scalar engine.** Worst relative gradient error 1.6e-9. Two moons, 2-16-16-1 ReLU MLP, 200
full-batch SGD steps: loss 0.670 → 0.076, test accuracy 93.0%, 1.9 s.

**Tensor gradients against NumPy.** Worst relative error 1.3e-10 in `double`, 2.1e-7 in `float`.

**Matmul**, GFLOP/s in `float`, best run:

| Size | i-j-k | i-k-j | blocked | blocked + OpenMP |
|---|---|---|---|---|
| 64×784×128 (MNIST layer 1) | 2.3 | 25.2 | 59.0 | 272.8 |
| 128³ | 3.2 | 31.1 | 69.9 | 316.5 |
| 256³ | 2.6 | 31.3 | 49.2 | 289.4 |
| 512³ | 2.3 | 25.5 | 37.7 | 281.4 |
| 1024³ | 1.0 | 18.9 | 31.9 | 170.1 |

- **Loop order, 10–19×.** A cache line holds 16 floats. i-j-k walks down a column of B, so it
  uses one float per line fetched, and its running sum cannot be vectorised without reordering
  float additions. i-k-j does the same multiplications with sequential access, 8 or more at a time.
- **Four rows of B per pass, up to 2×.** i-k-j loads and stores the output once per multiply-add.
  Combining four rows spreads that cost over four.
- **Tiling alone adds little here.** In a prototype it changed i-k-j by −4% to +17% on GCC. B fits in
  L2 (1.25 MB per core) or L3 (12 MB) at every size, and sequential access prefetches well.
