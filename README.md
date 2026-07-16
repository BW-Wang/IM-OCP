# Mirror Online Conformal Prediction with Intermittent Feedback

Official code for the paper **"B. Wang, M. Zecchin and O. Simeone, "Mirror Online Conformal Prediction With Intermittent Feedback," in IEEE Signal Processing Letters, vol. 32, pp. 2888-2892, 2025"**.

## Methods

All methods live in [`src/Methods.py`](src/Methods.py) and share the same interface:
they take a stream of conformity `scores`, a binary `feedback_index` (was feedback observed
at step `t`?), the per-step observation probability `feedback_p`, and a target `confidence`.

**Regularizers / mirror maps** supported by the mirror-based methods: `Euclidean`,
`Entropy`, `Uniform`, `Triangular`, `Gaussian` (the last two are parameterized by
`mean` / `var`).

## Repository structure

```text
.
├── Main.ipynb              # Entry point: runs experiments and plots results
├── configs/                # One YAML per dataset/experiment
├── datasets/               # Pre-computed conformity scores / raw data
├── src/
│   ├── Methods.py          # I_ACI, IM_OCP, IB_ACI, Fast_IB_ACI
│   ├── utils.py            # Pinball (quantile) loss, cumulative loss, regret
│   └── stock_utils.py      # GARCH-based scores for the Stock experiment
└── results/                # Saved runs (pickled results + config), timestamped
```

## Installation

Requires Python 3.9+.

```bash
pip install numpy scipy matplotlib pyyaml tqdm pandas arch
```

- `arch` is only needed for the **Stock** experiment (GARCH volatility modeling).
- `Main.ipynb`'s plotting cell sets `text.usetex: True`, which requires a working LaTeX
  installation. If you don't have LaTeX, set it to `False` in the `plt.rcParams.update({...})` cell.

## Usage

1. Open [`Main.ipynb`](Main.ipynb).
2. In the second cell, choose the experiment by pointing `json_name` at one of the configs, e.g.:
   ```python
   json_name = './configs/config_climate.yaml'
   ```
3. Run all cells. The notebook will:
   - load/compute conformity scores and build the intermittent feedback model,
   - run every method listed in the config,
   - save `results/<timestamp>/data_<name>.pkl` and `config_<name>.pkl`,
   - plot the running **miscoverage rate** (should track `1 - confidence`) and the
     **cumulative pinball loss**.

### Configuration

Each YAML config specifies the dataset `name`, number of `epoch`s, target `confidence`,
and the `methods` to run with their hyperparameters (`lr`, `regularizer`, `mean`, `var`,
`chi`, `bins`). See [`configs/config_climate.yaml`](configs/config_climate.yaml) for a
minimal example. Commented-out method blocks can be enabled by uncommenting them.

## Citation

```bibtex
@article{mirror_ocp_intermittent,
  author={Wang, Bowen and Zecchin, Matteo and Simeone, Osvaldo},
  journal={IEEE Signal Processing Letters}, 
  title={Mirror Online Conformal Prediction With Intermittent Feedback}, 
  year={2025},
  volume={32},
  number={},
  pages={2888-2892},
  doi={10.1109/LSP.2025.3588085}
}
```
