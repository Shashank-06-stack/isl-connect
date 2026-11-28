# Sign animation asset library

This folder holds the animations the **Speech → Sign** avatar plays. The backend serves it at
`/assets/signs/`, and it re-reads `manifest.json` whenever the file changes. You can add, replace or
remove animations **without touching any code**.

```
assets/signs/
├── manifest.json          ← index of every sign (required)
├── video/                 ← video clips (.mp4 / .webm …)
│   └── HELLO.mp4
└── skeletal/              ← skeletal keyframe animations (isl-skeletal-v1 JSON)
    └── THANK-YOU.json
```

## Integrity rule

Only add animations that show the **correct ISL sign**, ideally checked by a fluent ISL signer.
Set `"verified": true` only after review. The player shows an **Unverified** badge on anything else.
When a gloss has no asset, the player shows *"Animation not available for this sign yet."* It never
swaps in a different gesture.

## manifest.json

```json
{
  "format": "isl-sign-manifest",
  "version": 1,
  "signs": {
    "HELLO": {
      "type": "video",
      "file": "video/HELLO.mp4",
      "verified": true,
      "description": "Open palm salute from the forehead",
      "source": "Recorded by <team member>, reviewed by <ISL signer>",
      "author": "CG team"
    },
    "THANK-YOU": {
      "type": "skeletal",
      "file": "skeletal/THANK-YOU.json",
      "verified": false
    }
  },
  "aliases": { "HI": "HELLO", "THANKS": "THANK-YOU" }
}
```

| field         | required | meaning                                                                 |
|---------------|----------|-------------------------------------------------------------------------|
| key           | yes      | Gloss in UPPER-CASE, using `-` for multi-word signs (`THANK-YOU`). Keys starting with `_` are internal or demo items and never match a gloss. |
| `type`        | yes      | `"video"` or `"skeletal"`                                               |
| `file`        | yes      | Path relative to this folder                                            |
| `verified`    | no       | `true` once an ISL signer has checked it (default `false`)              |
| `description`, `source`, `author` | no | Shown in the UI and the status page                      |

Glosses come from the NLP module (`backend/nlp`). Keep names consistent with
`backend/nlp/fallback/lexicon.json`, or with your NLP model's output vocabulary.

**Fingerspelling.** Single-letter entries `A` … `Z` are used to fingerspell words the NLP module
cannot map to a sign. Add them like any other sign.

## Video clips

* Any browser-playable format: H.264 `.mp4` (recommended) or `.webm`.
* Frame the signer from head to waist on a plain background. Trim the clip to the sign, starting and ending in a neutral pose.
* Playback speed is controlled by the player, so record at natural speed.

## Skeletal animation format: `isl-skeletal-v1`

The avatar is driven by the same 3-D landmark topology that MediaPipe Holistic produces:
33 pose landmarks and 21 per hand. This means:

1. **Animations can be captured from a real signer.** Record the sign on the Dataset page, then click
   **"Use as animation"**. You can also call `POST /api/signs/from-sample`. The asset is created unverified.
2. **The CG team can export from Blender, Unity or similar** by sampling the rig's joints into this layout.

```json
{
  "format": "isl-skeletal-v1",
  "gloss": "THANK-YOU",
  "fps": 15,
  "coordinate_space": "image-normalized",
  "source": "captured-landmarks",
  "frames": [
    {
      "t": 0.0,
      "pose":       [[x, y, z, visibility], … 33 points] | null,
      "left_hand":  [[x, y, z], … 21 points] | null,
      "right_hand": [[x, y, z], … 21 points] | null
    }
  ]
}
```

* Coordinates use normalised image space: `x` and `y` run from 0 to 1, with the origin at top-left and `y` pointing down.
  `z` is relative depth and optional.
* Use the camera's point of view (not mirrored). The signer's right hand appears on the viewer's left,
  which is how a deaf viewer sees a real signer facing them.
* `left_hand` and `right_hand` are the **signer's** left and right hands.
* `t` (seconds) is optional. Without it, frames are spaced at `1/fps`. The player interpolates between frames.
* Set a hand to `null` when it is not visible. The avatar then draws a simple closed hand at the pose wrist.
* Landmark indices follow MediaPipe:
  pose `0` = nose, `11/12` = shoulders, `13/14` = elbows, `15/16` = wrists, `23/24` = hips.
  hand `0` = wrist, `1–4` = thumb, `5–8` = index, `9–12` = middle, `13–16` = ring, `17–20` = little finger.

The API validates uploads (`POST /api/signs/upload`, multipart: `gloss`, `asset_type`, `file`, `verified`).

`skeletal/_DEMO_FORMAT.json` is a **synthetic format demo**: the hands rise and lower. It is **not an
ISL sign**. To regenerate it, run `python backend/tools/make_demo_animation.py`.
