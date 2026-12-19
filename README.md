# gradforge

A neural network and reverse-mode autodiff engine in C++20, built from scratch with nothing but the
standard library. It exists to show how automatic differentiation, backpropagation and training
work, in code small enough to read.

| | |
|---|---|
| **Digit recognition** | 97.9% of MNIST test images correct after 10 epochs, under 20 seconds on one thread |
| **Two engines** | a scalar one that is easy to read, and a tensor one that is fast enough to train |
| **Checked gradients** | every tensor op is compared with NumPy, every scalar op with finite differences |
| **Fast matmul** | 25× the textbook loop on one thread, 118× with OpenMP (first MNIST layer) |
| **Dependencies** | none in the engine; GoogleTest and Python are used only for testing and plotting |

![Training curves for SGD and Adam](docs/images/curves.png)

**Contents:** [Quick start](#quick-start) ·
[How it works](#how-it-works) ·
[Guide: use the library](#guide-use-the-library) ·
[Guide: train and inspect](#guide-train-and-inspect-a-digit-classifier) ·
[Guide: add an op](#guide-add-a-tensor-op) ·
[The math](#the-math) ·
[File formats](#file-formats-and-untrusted-input) ·
[Testing](#testing-and-debugging) ·
[Results](#results) ·
[Troubleshooting](#troubleshooting)

## Quick start

You need Linux, CMake 3.25+, Ninja, and GCC 13+ or Clang 17+. Poetry with Python 3.12+ is needed for
the NumPy gradient check and the plots. The first configure downloads GoogleTest.

```sh
poetry --project tools install
cmake --preset release && cmake --build --preset release
ctest --preset release
./build/release/moons            # trains a tiny network in about 2 seconds
```

**Not on Linux?** `tools/Dockerfile` provides an Arch toolchain. Run everything inside it:

```sh
docker build -t gradforge-dev - < tools/Dockerfile
docker run --rm -it --cap-add=SYS_PTRACE -v "$PWD:/src" -v gradforge-build:/src/build gradforge-dev
```

## How it works

Evaluating an expression builds a graph that remembers how each value was computed. `backward()`
walks that graph from the result back to the inputs and applies the chain rule at every node.

Take `c = a·b + a²` with `a = 2` and `b = −3`. Values flow forward, then gradients flow back:

```mermaid
flowchart LR
    a["a = 2<br/>gradient 1"] --> mul["a·b = −6<br/>gradient 1"]
    b["b = −3<br/>gradient 2"] --> mul
    a --> pow["a² = 4<br/>gradient 1"]
    mul --> c["c = −2<br/>gradient 1"]
    pow --> c
```

`a` is used twice, so it receives two contributions: `b = −3` through the product and `2a = 4`
through the square. They add up to 1. That sum is the heart of backpropagation, and forgetting it
is the classic bug.

Training repeats one loop:

```mermaid
flowchart LR
    batch["64 images"] --> forward["forward:<br/>predict"] --> loss["loss:<br/>how wrong?"] --> back["backward:<br/>gradients"] --> step["optimiser:<br/>adjust weights"]
    step -->|next batch| batch
```

The digit classifier is three matrix multiplications with ReLU between them:

```mermaid
flowchart LR
    x["image<br/>784 pixels"] --> h1["128 neurons<br/>ReLU"] --> h2["64 neurons<br/>ReLU"] --> o["10 scores"] --> p["log-softmax:<br/>log-probabilities"]
```

### Architecture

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

`Tensor<T>` is plain data: row-major, move-only, copied only through `clone()`. `Var<T>` is the
handle that places a tensor in a graph. In memory, edges point from each output to its inputs.

| Folder | What is in it |
|---|---|
| `include/gradforge/`, `src/` | the library |
| `apps/` | `moons` (scalar demo), `mnist` (training), `inspect` (what a trained network does) |
| `tests/` | unit tests |
| `bench/` | matmul benchmark |
| `fuzz/` | libFuzzer harnesses and seed inputs for the two file parsers |
| `tools/` | gradient check, plots, MNIST download, Dockerfile |

**Where to start reading:** `value.hpp` and `value.cpp` hold the whole idea in about 200 lines. Then
`graph.hpp` (ordering the graph), `ops.cpp` (the same idea on tensors), `network.cpp` and
`optim.cpp`.

### Ownership

Nodes are held by `std::shared_ptr`, so a graph is freed when its loss goes out of scope while
parameters, which the network also holds, survive. The cost is an allocation per node and poor
cache locality. An arena would fix both, but it makes the topological sort redundant (creation
order is already topological) and can hide stale handles from AddressSanitizer.

Two consequences worth knowing:

- Backward closures capture a raw pointer to their own node. A `shared_ptr` would be a cycle.
- Node destructors unlink children iteratively. The default one recurses once per graph level.

## Guide: use the library

### Scalars

The example from [above](#how-it-works), as a program:

```cpp
#include <cstdio>

#include "gradforge/value.hpp"

int main() {
    using gradforge::Value;
    Value a = 2.0;
    Value b = -3.0;
    Value c = a * b + pow(a, 2.0);
    c.backward();
    std::printf("c = %g, dc/da = %g, dc/db = %g\n", c.data(), a.grad(), b.grad());
}
```

```text
c = -2, dc/da = 1, dc/db = 2
```

### Tensors: train a network on your own data

This learns XOR. To use your own data, change the two arrays and the layer sizes.

```cpp
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <random>

#include "gradforge/network.hpp"
#include "gradforge/optim.hpp"

int main() {
    using namespace gradforge;
    const Var<float> x(Tensor<float>({4, 2}, {0, 0, 0, 1, 1, 0, 1, 1}));  // one sample per row
    const std::array<std::size_t, 4> labels{0, 1, 1, 0};                  // one class per sample

    std::mt19937_64 rng(1);
    const std::array<std::size_t, 3> sizes{2, 16, 2};  // inputs, hidden neurons, classes
    const Network net(sizes, rng);
    Adam optimizer(net.parameters(), 0.01F);

    for (int step = 0; step <= 300; ++step) {
        Var<float> loss = mean(nll(log_softmax(net(x)), labels));
        if (step % 100 == 0) {
            std::printf("step %3d  loss %.4f\n", step, static_cast<double>(loss.data().at({})));
        }
        optimizer.zero_grad();  // gradients add up until they are cleared
        loss.backward();
        optimizer.step();
    }
    const Var<float> scores = log_softmax(net(x));
    for (std::size_t i = 0; i < 4; ++i) {
        std::printf("sample %zu: %.1f%% sure of class 1\n", i,
                    100.0 * std::exp(static_cast<double>(scores.data().at({i, 1}))));
    }
}
```

```text
step   0  loss 0.7277
step 100  loss 0.1245
step 200  loss 0.0279
step 300  loss 0.0124
sample 0: 3.3% sure of class 1
sample 1: 99.5% sure of class 1
sample 2: 99.1% sure of class 1
sample 3: 0.1% sure of class 1
```

### Build your program

Save it as `apps/xor.cpp`, add two lines to `CMakeLists.txt` next to the other apps, and rebuild:

```cmake
add_executable(xor apps/xor.cpp)
target_link_libraries(xor PRIVATE gradforge)
```

Good to know:

- Copying a `Value` or `Var` copies a handle, not the number: both refer to the same node.
- Mismatched shapes throw `std::invalid_argument`. Bad files return an error instead.
- A graph belongs to one thread.

## Guide: train and inspect a digit classifier

Run everything from the repository root. Output goes to `results/`.

**1. Download MNIST** (about 12 MB, checked against pinned SHA-256 hashes):

```sh
sh tools/fetch_mnist.sh
```

**2. Train.** The second argument is the number of epochs, 10 if left out:

```sh
./build/release/mnist sgd
./build/release/mnist adam 10
```

Watch the gap between train loss and test loss. When the first keeps falling and the second does
not, the network is memorising, and more epochs will not help.

**3. Compare the optimisers** in a table and in `results/curves.png`:

```sh
poetry --project tools run python tools/plot.py
```

**4. Look inside:**

```sh
./build/release/inspect results/sgd.gfw
```

This prints the confusion matrix and the 10 most confident mistakes as ASCII art, and writes the
first layer's weights to `results/sgd.pgm`.

### Which digits get mixed up

Each row is a true digit, each column what the network answered. Grey cells are correct; the darker
the blue, the more common the mistake. It gets 209 of 10,000 wrong, most often 7 read as 9.

![Confusion matrix](docs/images/confusion.png)

### The most confident mistakes

All ten were made with at least 99.96% confidence. Some would puzzle a person too. Softmax
confidence says how far apart the scores are, not how likely the answer is to be right.

![Ten misread digits](docs/images/mistakes.png)

### What the first layer looks for

One tile per neuron. Light pixels excite it, dark ones inhibit it, mid-grey is ignored. Many have
become detectors for strokes and edges. Those that still look like static changed little from their
random start. Tiles are scaled separately, so brightness cannot be compared between them.

![First-layer weights, one tile per neuron](docs/images/first_layer.png)

To redraw these pictures after training both networks, run
`poetry --project tools run python tools/figures.py`.

## Guide: add a tensor op

As an example, `tanh`. Its derivative is `1 − tanh²(x)`, which reuses the output.

**1. Declare it** in `include/gradforge/ops.hpp`:

```cpp
template <std::floating_point T>
[[nodiscard]] Var<T> tanh(const Var<T>& x);
```

**2. Implement it** in `src/ops.cpp`. The lambda is the backward rule: it reads the finished
gradient of the output and adds to the gradient of the input. Always `+=`, never `=`.

```cpp
template <std::floating_point T>
Var<T> tanh(const Var<T>& x) {
    Tensor<T> out(x.data().shape());
    std::ranges::transform(x.data().data(), out.data().begin(), [](T v) { return std::tanh(v); });
    return make_result<T>(std::move(out), x.node(), nullptr, [](VarNode<T>& c) {
        const std::span<const T> y = c.data.data();
        const std::span<const T> g = c.grad.data();
        const std::span<T> grad = c.children[0]->grad.data();
        for (std::size_t i = 0; i < g.size(); ++i) {
            grad[i] += (T{1} - y[i] * y[i]) * g[i];
        }
    });
}
```

**3. Instantiate it** by adding a line to the `GRADFORGE_INSTANTIATE` macro in the same file:

```cpp
    template Var<T> tanh(const Var<T>&);                              \
```

**4. Check the gradient.** Run the op in `run_all` in `tools/gradcheck_dump.cpp`:

```cpp
    run<T>("tanh", {{4, 5}}, [](const Vars& v) { return tanh(v[0]); }, rng);
```

Then add `"tanh": np.tanh` to `FORWARD` and `"tanh"` to `REQUIRED` in `tools/gradcheck.py`. You only
write the forward function there. The script works out the gradient numerically, so a mistake in your
derivation cannot hide by being made twice.

**5. Rebuild and test** with `ctest --preset debug`. An op that takes two inputs must check
`requires_grad` on each before writing its gradient; `operator+` shows how.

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
  infinite weights are rejected. Saving writes a temporary file and renames it, and refuses weights
  that could not be loaded again, so a diverged run never replaces a good file.

Layout of a `.gfw` file, all little-endian:

| Bytes | Content |
|---|---|
| 4 | `GFWT` |
| 4 | version, currently 1 |
| 4 | number of tensors, at most 4096 |
| per tensor | rank (4 bytes), each dimension (8 bytes), then the `float32` values |
| 4 | CRC-32 of everything before it |

## Testing and debugging

```sh
cmake --preset debug && cmake --build --preset debug && ctest --preset debug
```

| Check | How | What it catches |
|---|---|---|
| Unit tests | `ctest --preset debug` | wrong results, plus memory errors and undefined behaviour through ASan and UBSan |
| NumPy gradient check | part of `ctest` | wrong backward rules |
| Fuzzing | below | files that crash or fool a parser |
| Benchmark | `./build/release/bench_matmul` | slower matmul |

See the gradient check in detail:

```sh
poetry --project tools run python tools/gradcheck.py build/release/gradcheck_dump
```

Fuzz the two file parsers (needs Clang). New inputs go to the first folder, seeds are read from the
second:

```sh
cmake --preset fuzz && cmake --build --preset fuzz
mkdir -p build/corpus build/weights_corpus
./build/fuzz/idx_fuzz -max_len=256 -max_total_time=60 build/corpus fuzz/corpus
./build/fuzz/weights_fuzz -max_len=256 -max_total_time=60 build/weights_corpus fuzz/weights_corpus
```

Run matmul on all cores:

```sh
cmake --preset release -DGRADFORGE_OPENMP=ON && cmake --build --preset release
```

**VS Code.** `.vscode/` has tasks to build and test, and gdb launch configurations for the tests and
`moons`. Debugging needs Microsoft's C/C++ extension.

## Results

Measured with GCC 16.2, `release` preset, i5-11400H (6 cores, 12 threads), Arch container.

**MNIST.** 784-128-64-10, batch 64, single thread, about 1.1 to 1.6 s per epoch. Both optimisers
start from the same weights and see the same batches. SGD uses η = 0.05, μ = 0.9; Adam η = 0.001.

| Epoch | SGD train loss | SGD test acc. | Adam train loss | Adam test acc. |
|---|---|---|---|---|
| 1 | 0.2430 | 96.10% | 0.2595 | 95.89% |
| 2 | 0.1096 | 97.10% | 0.1128 | 96.48% |
| 3 | 0.0784 | 97.03% | 0.0789 | 97.36% |
| 5 | 0.0491 | 97.52% | 0.0466 | 97.72% |
| 10 | 0.0201 | **97.91%** | 0.0181 | **97.66%** |

This is one seed, and with 10,000 test images the sampling error on accuracy is about 0.15 points, so
the final gap does not show a winner. Test accuracy is reported after every epoch and nothing was
tuned on it, but there is no separate validation set.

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

## Troubleshooting

| Problem | Fix |
|---|---|
| `poetry not found` while configuring | Install Poetry and configure again. Everything else still works without it. |
| `numpy_gradcheck` fails with `No module named 'numpy'` | `poetry --project tools install` |
| `not a readable regular file (run tools/fetch_mnist.sh first)` | Download MNIST, and run from the repository root |
| `tensor shapes do not match this network` | The weight file is from a different architecture. Train again. |
| `weights: checksum mismatch` | The file is damaged. Train again. |
| `Illegal instruction` | The release build targets the CPU it was built on. Rebuild on this machine. |
| LeakSanitizer fails under gdb | Set `ASAN_OPTIONS=detect_leaks=0`, as the VS Code configurations do |
