import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
from astropy.io import fits
from torch import nn

from sirlimax.data import prepare_pair
from sirlimax.images import read_finished, write_finished
from sirlimax.model import predict_tiled
from sirlimax.training import train


class PipelineTests(unittest.TestCase):
    def test_preparation_preserves_aligned_target_and_rejects_sky_leakage(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            yy, xx = np.indices((24, 32), dtype=np.float32)
            rgb = np.stack(((xx + 1) / 64, (yy + 1) / 35, (xx + yy + 1) / 62), axis=2)
            linear = rgb ** 2
            linear[0, 0] = np.nan
            fits.writeto(root / "source.fits", linear.transpose(2, 0, 1))
            write_finished(root / "target.png", rgb)
            for suffix, field in [("A", " M15 "), ("B", "m15")]:
                prepare_pair(root / "source.fits", root / "target.png", root / suffix, field, False, None)
            np.testing.assert_allclose(read_finished(root / "target.png"), rgb, rtol=0, atol=1 / 65535)
            np.testing.assert_allclose(np.load(root / "A/target.npy"), rgb, rtol=0, atol=1 / 65535)
            self.assertFalse(np.load(root / "A/valid.npy")[0, 0])
            args = Namespace(patch=8, epochs=1, steps=1, batch=1, width=4, val_patches=1, train=[root / "A"], val=[root / "B"])
            with self.assertRaisesRegex(ValueError, "sky-field leakage"):
                train(args)

    def test_tiled_inference_matches_context_at_internal_and_image_edges(self):
        class Blur(nn.Module):
            def forward(self, x):
                return nn.functional.avg_pool2d(x[:, 3:6], 3, stride=1, padding=1)

        image = np.random.default_rng(44).random((37, 51, 6), dtype=np.float32)
        tile, halo = 32, 8
        padded = np.pad(image, ((1, 1), (1, 1), (0, 0)), mode="edge")
        tensor = torch.from_numpy(padded.transpose(2, 0, 1)[None])
        want = Blur()(tensor)[0, :, 1:-1, 1:-1].permute(1, 2, 0).numpy()
        got = predict_tiled(Blur(), image, torch.device("cpu"), tile, halo)
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
