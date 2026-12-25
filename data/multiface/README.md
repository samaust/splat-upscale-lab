# Multiface test set

One real head, filmed by about 147 cameras at the same moment, all around and from below the chin to above the hair. [Multiface](https://github.com/facebookresearch/multiface) is by Meta, licence CC BY-NC 4.0: for non-commercial use, with credit. Nothing of it is copied here, and pictures of the person stay out of this repository.

```bash
data/multiface/download.sh                                  # 9 GB
python data/multiface/prepare.py pictures RECORDING OUT_DIR  # one moment, with corrected colours
python methods/orbit_splat/cut_out.py OUT_DIR                # in the environment of methods/orbit_splat
python data/multiface/prepare.py views RECORDING OUT_DIR     # square pictures, cameras, and sets
```

`experiments/camera_heights.sh` does all of it ([results](../../experiments/results/camera_heights.md)).

| Set | Cameras |
| --- | --- |
| `one` | A ring at the height of the face, as when someone turns around in front of a camera |
| `two` | The same, and a ring from 22 to 42 degrees above |
| `spread` | As many as `two`, over all heights |
| `all` | Every camera that is not kept for scoring |
| `two-few`, `spread-few` | As `two` and `spread`, but with only as many cameras as `one` |
| `low`, `level`, `high`, `top` | Kept for scoring: below -15 degrees, up to 15, up to 42, and above |

Reference: Wuu et al., *Multiface: A Dataset for Neural Face Rendering*, 2022, [arXiv:2207.11243](https://arxiv.org/abs/2207.11243).
