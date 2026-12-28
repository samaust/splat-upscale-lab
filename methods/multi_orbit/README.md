# A splat of a person from one orbit and four clips over and under them

[`methods/orbit_splat`](../orbit_splat) makes one AI orbit at the height of the person, so the top of the head and everything below are never seen. This makes five clips with MiniMax H3 and fits one splat to all of them:

1. **The orbit**, from 1, 2 or 4 pictures: the front, the right side, the back and the left side. Real pictures of the back and the sides are worth a lot, because otherwise the model invents them.
2. **Four vertical clips** that start from frames of the orbit at 0, 90, 180 and 270 degrees. Each goes up until it looks straight down, back, down to 60 degrees below, and back.

```bash
export HF_TOKEN=...                                          # see below
methods/multi_orbit/setup.sh                                 # 43 GB of weights, needs a GPU with 24 GB or more
experiments/rocketbox_orbits.sh                              # a test with a known answer
experiments/real_person_orbits.sh video.mp4 name "man in a white shirt and blue jeans"
```

The steps, if you have your own pictures:

| Step | Does |
| --- | --- |
| `make_clips.py` | Makes the clips in ComfyUI. The prompts have the words that the LoRAs were trained with (`prompts.py`) |
| `../orbit_splat/cut_out.py` | Cuts out the person |
| `find_cameras.py` | Finds all cameras together with COLMAP, turned upright |
| `place_clips.py` | Only if COLMAP finds too little, for example with plain clothes: follows the vertical clips with a splat of the orbit |
| [`tools/fit_clips.py`](../../tools/fit_clips.py) | Fits the splat |

H3 draws the person a little differently in each clip. `fit_clips.py` takes the orbit as true and learns a small correction for each other clip: its colour, its position, and a smooth bend of the body. It uses the vertical clips only from 30 degrees up or down, because near eye level the orbit shows everything already.

`tools/turned_pictures.py` takes the four pictures from a video in which someone turns around.

On an A40, the clips take about 45 minutes, the cameras 5 and the fit 10. Results: [Rocketbox](../../experiments/results/rocketbox_orbits.md), [a real person](../../experiments/results/real_person_orbits.md) and [one from head to toe](../../experiments/results/full_body.md). `place_clips.py` has not been run on a GPU yet. The recipe comes from experiments outside this repository.

## Licences

Nothing of these is copied here; `setup.sh` downloads them.

| Part | Licence |
| --- | --- |
| [MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3), [ORB360](https://huggingface.co/MATLOWAI/MiniMax-H3-ORB360-CardSpin) and [ORB360 Vertical-LoRA](https://huggingface.co/yama-kiyo/MiniMax-H3-ORB360-Vertical-LoRA) | MiniMax H3 Community License |
| `make_prompt.py` of the Vertical-LoRA, whose wording `prompts.py` follows | MIT |

The Vertical-LoRA is gated: accept its terms on its page, and give `setup.sh` a token that can read gated repositories. According to that page, the licence does not cover using H3 or showing its videos in the European Union, the United Kingdom, South Korea or the United States. That is why this repository only has scores, no pictures made with H3.

Only use pictures and videos of people who agreed to it or whose licence allows it.
