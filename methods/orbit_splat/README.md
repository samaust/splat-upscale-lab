# A splat of a person from one video frame

MiniMax H3 with an orbit LoRA turns one picture into a frozen 360 degree orbit, and a splat is fitted to its
frames. The method is in the [`orbit`](https://github.com/samaust/actionmeshv2/tree/main/orbit) folder of a
fork of ActionMeshV2. The scripts here run it without the ComfyUI page, for `experiments/real_person.sh`.

```bash
methods/orbit_splat/setup.sh                       # 42 GB of weights, needs a GPU with 24 GB or more
experiments/real_person.sh video.mp4 some_name     # video to sharpened splat, with scores
```

The splat comes out with Y up and no real size. `tools/turn_splat.py --up y --face-height 0.19` fixes both.

On an A40, the orbit takes 5 minutes and the splat 5 more. Results: [real person](../../experiments/results/real_person.md).

[`methods/multi_orbit`](../multi_orbit) adds clips from above and below.

## Licences

Nothing of these is copied here; `setup.sh` downloads them.

| Part | Licence |
| --- | --- |
| ActionMeshV2 | FAIR Noncommercial Research License |
| MiniMax H3 and the orbit LoRA | MiniMax H3 Community License |

Only use videos of people who agreed to it or whose licence allows it.
