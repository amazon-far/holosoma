# Releasing the tracker checkpoints

The released checkpoints are assets of a GitHub release of this repository, which `holosoma-tracker-fetch-checkpoints`
downloads from `https://github.com/amazon-far/holosoma/releases/download/<tag>/<file>`. The tag it expects by default is
`DEFAULT_TAG` in `holosoma_tracker/fetch_checkpoints.py` (`holosoma-tracker-v1.0`).

## Assets of the release

Attach exactly these files, flat, to the release whose tag is `DEFAULT_TAG`:

| Asset | Contents |
|---|---|
| `holosoma_local.onnx` | Holosoma-Local |
| `holosoma_local_fastsac.onnx` | Holosoma-FastSAC |
| `holosoma_global_mocap.onnx` | Holosoma-Global, motion capture |
| `holosoma_global_superodom.onnx` | Holosoma-Global, Super Odometry variant |
| `SHA256SUMS` | the sha256 of the four ONNX files (`sha256sum` format) |
| `MANIFEST.json` | per file: name, model, iteration, format, sha256, size and the evaluation-kit rows it reproduces |
| `LICENSE-weights` | the license of the checkpoints |

`SHA256SUMS` must be identical to the package's `holosoma_tracker/SHA256SUMS`, and the sha256 values must equal the
[model card](MODEL_CARD.md#checksums)'s. Before publishing, check the files with `sha256sum -c SHA256SUMS`. After
publishing, check the download:

    holosoma-tracker-fetch-checkpoints all --dest /tmp/holosoma-checkpoints

A new release of the checkpoints gets a new tag: update `DEFAULT_TAG`, the package's `SHA256SUMS` and the model card
together.
