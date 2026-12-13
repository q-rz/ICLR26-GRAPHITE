# GRAPHITE (ICLR 2026)
Graph homophily booster: Reimagining the role of discrete features in heterophilic graph learning

[![Our paper at ICLR 2026](https://github.com/q-rz/ICLR26-GRAPHITE/raw/main/figures/img.shields.io%20badge%202026-ICLR-60C332.svg)](https://openreview.net/forum?id=owZ6KNAtYU) [![Our paper on arXiv](https://github.com/q-rz/ICLR26-GRAPHITE/raw/main/figures/img.shields.io%20badge%202509.12530-arXiv-B31B1B.svg)](https://arxiv.org/abs/2509.12530)

```bibtex
@inproceedings{qiu2026graph,
  title={Graph homophily booster: Reimagining the role of discrete features in heterophilic graph learning},
  authors={Qiu, Ruizhong and Li, Ting-Wei and Li, Gaotang and Tong, Hanghang},
  booktitle={The Fourteenth International Conference on Learning Representations},
  year={2026}
}
```

![Illustration of GRAPHITE](https://github.com/q-rz/ICLR26-GRAPHITE/raw/main/figures/fig-illust.svg)

## Installation

```sh
pip install --no-deps dgl -f https://data.dgl.ai/wheels/torch-2.4/cu121/repo.html
```

## Folder Structure

Please run these files directly (no cmd args) to reproduce our results:

- Folder `het/`:
  - Run `actor.py`, `squiF.py`, `chamF.py`, `mine.py`
  - Het datasets and splits are provided in folder `data/`
- Folder `hom/`:
  - Run `cora.py` and `citeseer.py`
  - Hom datasets are not in this repo and will be downloaded from DGL upon execution
  - Only splits are provided in folder `data/`
- Note: The same-name scripts in these two folders may have different code due to our modification

## Acknowledgements

- Our code is modified from https://github.com/yandex-research/heterophilous-graphs/
