# Attribution and license references

Owner decision: MIT for owned code; CC BY 4.0 for owned dataset/documentation. Unknown component licenses remain blank/null, with an explicit unknown status. Known third-party licenses retain their own terms; ownership is not inferred from placement in this workspace.

## Camera calibration

Reference: [taojin-6/camera_calibration](https://github.com/taojin-6/camera_calibration), as credited by `scripts/camera_calibration/README.md`. Credit that repository/account when extracting associated calibration code and retain existing attribution. GitHub returned 404 during this follow-up; do not infer a license or author identity beyond the recorded reference. License field: blank. Retain the reference even while upstream is unavailable.

Suggested acknowledgment: “Camera calibration code references taojin-6/camera_calibration; see the upstream repository and file-level attribution.” Identify borrowed/modified files during extraction rather than assigning this attribution to all new calibration code.

## CoTracker

Repository: [facebookresearch/co-tracker](https://github.com/facebookresearch/co-tracker). Inspected model path: **CoTracker3 online**, loaded as `cotracker3_online`.

The [upstream license](https://github.com/facebookresearch/co-tracker/blob/main/LICENSE.md) and inspected cache report **CC BY-NC 4.0**. Preserve that known license separately from project MIT. Model artifacts retain their verified source/terms and SHA-256. Installed source metadata records commit `82e02e8029753ad4ef13cf06be7f4fc5facdda4d`; historical Hub-cache revision and per-take execution binding remain unknown.

Citation from the [upstream README](https://github.com/facebookresearch/co-tracker#citing-cotracker):

```bibtex
@inproceedings{karaev24cotracker3,
  title     = {CoTracker3: Simpler and Better Point Tracking by Pseudo-Labelling Real Videos},
  author    = {Nikita Karaev and Iurii Makarov and Jianyuan Wang and Natalia Neverova and Andrea Vedaldi and Christian Rupprecht},
  booktitle = {Proc. {arXiv:2410.11831}},
  year      = {2024}
}
```

Paper: [CoTracker3, arXiv:2410.11831](https://arxiv.org/abs/2410.11831). Keep source commit, checkpoint identity, and citation independent; citation alone does not pin an executable build.
