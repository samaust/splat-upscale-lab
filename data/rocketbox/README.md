# Rocketbox test set

Renders a character from [Microsoft Rocketbox](https://github.com/microsoft/Microsoft-Rocketbox) (MIT license) from known cameras. Because every view can be rendered at full resolution, an upscaled splat can be measured against the truth, including the face.

```bash
git clone --depth 1 --filter=blob:none --no-checkout https://github.com/microsoft/Microsoft-Rocketbox work/rocketbox
git -C work/rocketbox checkout HEAD -- Assets/Avatars/Adults/Male_Adult_13
pip install bpy numpy
python data/rocketbox/render.py work/rocketbox/Assets/Avatars/Adults/Male_Adult_13 outputs/rocketbox/Male_Adult_13
```

| Set | Views | Use |
| --- | --- | --- |
| `train` | 120 full-body, all around | Fit the low-resolution splat (images reduced to 256 px) and a full-resolution one as the ceiling |
| `test` | 20 full-body, between the training views | Measure overall quality |
| `face` | 15 close-ups | Measure how well the face survives |
| `closeup` | 8 other close-ups | Stand in for real photos of the face, to use when upscaling |

The lighting is fixed and noise-free on purpose. It is not meant to look realistic. The character stays in his default pose.
