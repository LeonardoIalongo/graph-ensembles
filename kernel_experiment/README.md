# Kernel experiment

A minimal test of the idea behind the overhaul: compute everything we need from
the edge probabilities of a model without ever storing the N x N matrix, and
see which library does it best on CPU and GPU.

Nothing here is imported by the package. The folder can be deleted, or the
winning file promoted, once the decision is made.

## The model

The simplest fitness model: one layer, directed, binary, no self-loops.

    p_ij = delta x_i y_j / (1 + delta x_i y_j)

`x` and `y` are the out- and in-degrees of a real network, and `delta` is fitted
so that the expected number of edges equals the observed one.

## The configuration model

The same kernel with one free parameter per degree instead of a single `delta`:

    p_ij = x_i y_j / (1 + x_i y_j)

where `x` and `y` are now fitted so that the expected out- and in-degree of
every node equal the observed ones. This is the fitness kernel with
`delta = 1`, so the options need no new code: `fit_degrees` in `common.py`
calls their `expected_degrees` once per iteration, and the other two functions
are used as they are with the fitted `x` and `y`.

## Files

| File | Content |
|---|---|
| `ref_numpy.py` | The reference: plain NumPy, one block of rows at a time |
| `opt_numba.py` | Numba: explicit parallel loops, CPU only |
| `opt_torch.py` | PyTorch: the reference with tensors, CPU or GPU |
| `opt_jax.py` | JAX: each block is a compiled function, CPU or GPU |
| `common.py` | Row blocks and the two fits (`delta`, and one parameter per degree), shared by all |
| `ref_nemtropy.py` | NEMtropy's fit of the configuration model, as an outside reference |
| `networks.py` | Netzschleuder download, cache and the fixed list of networks |
| `test_agreement.py` | All options agree with the reference and with release 0.3.5 |
| `test_configuration.py` | Configuration model: all options reproduce the degrees and agree with the reference and with NEMtropy |
| `run_benchmark.py` | Times every option on every network |
| `plot_results.py` | Plots time and memory against network size |
| `results/` | Results and plots of the runs done so far |

The four option files expose the same three functions and are meant to be read
side by side:

- `expected_edges(delta, x, y)`: expected number of edges and its derivative,
  which is all the fit needs
- `expected_degrees(delta, x, y)`: expected out- and in-degree of every node
- `sample(delta, x, y, seed)`: one graph, as arrays of sources and targets

## Running it

    uv run --group experiment pytest kernel_experiment
    uv run --group experiment python kernel_experiment/run_benchmark.py results.json

The benchmark command is the same on a GPU machine: PyTorch uses the GPU when
it finds one, and JAX does once installed with GPU support
(`uv pip install "jax[cuda12]"`). Useful flags:

- `--model configuration` benchmarks the configuration model, and adds
  NEMtropy (fit only) with its Newton and fixed-point solvers
- `--large` adds the networks above 100 000 nodes (up to 916 428)
- `--dense` keeps the full matrix in memory, to see where that stops working
- `--chunk-bytes` sets the memory of one block of rows (default 1 MB, which is
  best on a CPU; try `134217728`, that is 128 MB, on a GPU)
- `--timeout` sets the seconds allowed per option and network (default 1800)

Calls shorter than two minutes are timed twice and the faster one is kept, so
that compilation is not counted. Networks are downloaded once to
`~/.cache/graph-ensembles/netzschleuder` and are never stored in the repository.
