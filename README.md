<p align="center">
  <a href="https://www.cowmata.com/">
    <img src="assets/brand/company-logo.svg" height="48" alt="YuanShangYuan"><img src="assets/brand/cowmata-pro.svg" height="48" alt="COWMATA Pro">
  </a>
</p>

<h1 align="center">CowTail</h1>

<p align="center"><b>Tail-root acceleration windows, pooled by behaviour.</b></p>

<p align="center">
  <a href="README.md"><b>English</b></a>
  &nbsp;·&nbsp;
  <a href="https://www.cowmata.com/"><b>COWMATA Pro</b></a>
  &nbsp;·&nbsp;
  <a href="https://github.com/jiaosir-cow/cowtail/issues"><b>Questions</b></a>
</p>

<p align="center">
  <img alt="data licence" src="https://img.shields.io/badge/data-CC%20BY%204.0-2ea44f">
  <img alt="code licence" src="https://img.shields.io/badge/code-MIT-1f6feb">
  <img alt="windows" src="https://img.shields.io/badge/windows-29790-555555">
  <img alt="sampling" src="https://img.shields.io/badge/sampling-50%20Hz-555555">
</p>

Labelled dataset created with the [COWMATA Pro](https://www.cowmata.com/) annotation tool.

## Data

Each folder is one behaviour. All labelled windows are mixed in that folder. The files do not identify animals, devices, sessions, or time.

| Folder | Behaviour | Windows | File |
|---|---|---:|---|
| `standing` | standing, including standing rumination | 9,240 | `windows.npy` |
| `lying` | lying | 12,245 | `windows.npy` |
| `walking` | walking | 681 | `windows.npy` |
| `feeding` | feeding at the trough | 7,624 | `windows.npy` |

29,790 windows in total. Each array is `float32` with shape `(windows, 3, 256)`: x, y, z acceleration in approximate *g*, 50 Hz, 5.12 s, non-overlapping. Rumination, licking, and head movement alone are not feeding.

```bash
pip install -r requirements.txt
python code/load_example.py walking
```

```python
import numpy as np
x = np.load("walking/windows.npy")   # (681, 3, 256)
```

## Citation

```bibtex
@dataset{cowtail_2026,
  title  = {CowTail: Tail-Root Acceleration Windows by Cattle Behaviour},
  author = {Jiao, Tengyu and Zhang, Xiangqing and Zhang, Jianqi and Zhang, Yalong},
  year   = {2026},
  url    = {https://github.com/jiaosir-cow/cowtail},
  note   = {Data licence: CC BY 4.0; code licence: MIT}
}
```

The same record is in [`CITATION.cff`](CITATION.cff).

## Licence

Data: [CC BY 4.0](LICENSE). Code: [MIT](LICENSE-CODE). The COWMATA name and the files in [`assets/brand/`](assets/brand/) stay company brand assets. See [`NOTICE`](NOTICE).

## Ethics approval

All procedures in this study were approved by the Ethics Committee of Yangzhou University's Gaoyou Experimental Farm and carried out in accordance with that approval.

## Acknowledgements

The authors thank the veterinary graduate students at the Experimental Farm of Yangzhou University for participating in the behaviour annotation and for caring for the cattle.

## Contact

Xiangqing Zhang (corresponding author) — jiaosirty@stu.yau.edu.cn
