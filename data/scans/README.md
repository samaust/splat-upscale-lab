# Scans of real people

Four scans from [HSRD-100](https://huggingface.co/datasets/digitalrealitylab/HSRD-100) by Digital Reality Lab ([HumanScanRepository](https://humanscanrepository.com)), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The people agreed to it. The dataset asks not to use the scans to identify or watch anyone.

They have what the [computer-generated people](../rocketbox) lack: pores, stubble, single strands of hair, knitting and printed cloth. Each scan has 1 million triangles and a texture of 16,384 pixels, so pictures of 2048 pixels still show real detail. Every view can be rendered, so an upscaled splat can be measured against the truth.

| Name | Chosen for |
| --- | --- |
| `HSR0015-Body-054` | thin red sleeves, loose strands of hair |
| `HSR0040-Body-004` | grey hair, wrinkles, quilted jacket |
| `HSR0042-Body-003` | knitted hat, green jacket with letters |
| `HSR0102-Body-034` | curly hair, printed scarf, hand at the chin |

```bash
data/scans/download.sh HSR0040-Body-004
uv venv --python 3.11 work/blender-venv && VIRTUAL_ENV=work/blender-venv uv pip install bpy==5.0.1 numpy
work/blender-venv/bin/python data/scans/render_scan.py work/scans/HSR0040-Body-004 work/scan-renders-2048/HSR0040-Body-004 --size 2048 --gpu
```

The sets and cameras are those of [the Rocketbox test set](../rocketbox/README.md). No light is added, because the texture already holds the light of the studio. `people.json` says how far to turn each scan so that the face looks along -Y, and where the middle of the face is after that. Another scan needs its own line there.

A scan has faults of its own, such as clumps instead of hair ends. They are part of the truth here: a method is asked to give back this scan, not the person.

**Do not put pictures of these people in this repository.** The whole test is [`experiments/real_scans.sh`](../../experiments/real_scans.sh).
