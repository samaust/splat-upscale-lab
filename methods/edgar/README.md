# EDGAR

[EDGAR](https://github.com/kwanyun/edgar-code) (Yun et al., [arXiv 2611.07909](https://arxiv.org/abs/2611.07909), 2026) repairs blurry or damaged pictures of Gaussian head avatars. It looks at one good picture of the same person, so that the face stays theirs. Until now sharpening with AI cost likeness here ([video upscaling](../../experiments/results/rocketbox_video.md), [side views](../../experiments/results/rocketbox_single_photo.md)), and that is what this could solve.

1. Draw the splat from 26 places around the front of the head: every 15 degrees up to 60 to each side, at three heights.
2. EDGAR repairs each drawing, with the real photo as the reference.
3. Line each picture up with its drawing, restore its broad colours, and drop any that moved.
4. Refit the splat to the photo (a third of the steps) and the repaired views (the rest).

Steps 1, 3 and 4 are the same as for the [AI side views](../side_views). EDGAR's own refinement tools only work with animated avatars, so they are not used.

## Run it

```bash
tools/setup.sh
methods/edgar/setup.sh

source work/tools-venv/bin/activate
python tools/sharpen_face.py input.ply output.ply --photos front.jpg --model edgar
```

`experiments/rocketbox_edgar.sh` compares it with the other ways to use one photo, on a Rocketbox character.

## Status

Written and tested with a stand-in for the model. **Not yet run on a GPU**, so there are no results.

## Things to watch

- **It was trained on damaged avatars, not on plain blur.** Its authors also say that it leaves severe errors, and parts that were never seen, unrepaired.
- It makes pictures of 512 x 512 pixels. The other methods here use 1024.
- Each view is repaired on its own, so neighbouring views may disagree in fine detail.
- `sharpen.py --preprocessing` chooses between two ways of scaling the photo's colours. The authors trained with one and made their avatars with the other. The experiment tries both.

## Licences

**Only for non-commercial research and evaluation.** Nothing of it is copied here; `setup.sh` downloads fixed versions.

| Part | Licence |
| --- | --- |
| EDGAR's code and weights | NVIDIA and Stability AI licences in its `LICENSE.txt`, non-commercial |
| [Sapiens 0.3B](https://huggingface.co/facebook/sapiens-pretrain-0.3b-torchscript), which reads the photo | CC BY-NC 4.0 |
| [SD-Turbo](https://huggingface.co/stabilityai/sd-turbo), the base model | see its `LICENSE.md` |
