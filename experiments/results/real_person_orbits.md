# A real person, with a top that AI made

2026-12-28, one A40, `experiments/real_person_orbits.sh`, with the [same video](real_person.md) as before: a man turns once around himself in front of a fixed camera. [Fitting the whole video](turning_video.md) made him faithful from all sides, but the camera never saw him from above.

1. The whole video is fitted as before. That tells how far he has turned in each frame.
2. The frames nearest to 0, 90, 180 and 270 degrees, at most 5.3 degrees off, are the four pictures for MiniMax H3. It makes an orbit and four clips over and under him ([`methods/multi_orbit`](../../methods/multi_orbit)). All five were right on the first try.
3. COLMAP places 249 of the 262 frames that are used, although the T-shirt is plain, with an error of 1.07 pixels. One splat is fitted to them.
4. That splat is moved onto the four real frames, gets their colours, and is fitted to the whole video again.

## Scores

On the eleven frames of the video that no fit has used:

| Splat | Likeness ↑ | PSNR front ↑ | Side | Back | LPIPS front ↓ | Side | Back |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `video`: without the clips, two runs | 0.951, 0.945 | 29.7, 29.5 | 30.4, 30.2 | 29.7, 30.0 | 0.056, 0.052 | 0.060, 0.057 | 0.064, 0.058 |
| `clips`: the AI clips alone | 0.885 | 24.7 | 26.8 | 25.1 | 0.121 | 0.118 | 0.136 |
| `clips_video`, unseen parts held to small pictures | 0.961 | 29.8 | 30.3 | 30.1 | 0.049 | 0.054 | 0.058 |
| `clips_video`, with `--sharp-start` | 0.957 | 29.7 | 29.8 | 29.6 | 0.054 | 0.058 | 0.064 |

- **At eye level nothing changes.** The differences between the last two rows and `video` are about as large as between two runs of `video`.
- **From above it is much better, but only by eye.** The video does not show him from there, so there is nothing to score against. `video` has grey and greenish smears in the hair, a ghosted face and a torn collar from 45 degrees up. With the clips, all three are gone.
- **`--sharp-start` is needed for that.** Without it, the fit to the video damaged the face and the collar from above again, because it was held to pictures of the start splat in which the head is about 50 pixels high. Now it is also held to pictures of 768 pixels from 25 to 85 degrees up, half of them of the head alone.
- **The top is a guess.** H3 has invented hair that suits him. Whether his crown looks like that, nobody can tell from this video.

## What went wrong

- The turn that `fit_video.py` saves is only the rough one, in steps of 5 degrees. The rest is in the pose. The first choice of the four pictures ignored that, and "the back" was turned by about 15 degrees.
- From below, H3 made the trousers wide open like a skirt, because he is cut off at the hips. Frames from more than 30 degrees below are left out, so the underside is not usable.
- H3 painted a grey floor behind him in the views from above. The outlines were still clean.

## Limits

One man, one set of clips, and one run with `--sharp-start`. The hair on top is softer than at the sides. The whole way from the video takes about 1 hour 50 minutes on an A40, of which 42 are for the clips. `place_clips.py`, for when COLMAP fails, was not needed and is still untested on a GPU. There are no pictures here because of the [licence of H3](../../methods/multi_orbit/README.md#licences).
