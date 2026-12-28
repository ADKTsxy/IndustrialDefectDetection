"""CPU regression tests with synthetic ground truth. No downloads or GPU needed."""
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tifffile
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "M3DM"))
from utils import preprocess_eyecandies as eye
from utils import preprocessing as mv
from utils.dataset_layout import dataset_output, paired_sample_paths, read_image, write_sample
from utils.low_memory_dbscan import cluster_ids


class Preprocessing(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.raw = Path(temp.name) / "raw"
        self.out = Path(temp.name) / "processed"

    def test_dbscan_equivalence(self):
        import open3d as o3d

        def compare(points, k):
            cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
            reference = np.asarray(cloud.cluster_dbscan(eps=.006, min_points=k))
            labels = cluster_ids(points, min_points=k)
            nonnoise = labels >= 0
            labels[nonnoise] = np.unique(labels[nonnoise], return_inverse=True)[1]
            np.testing.assert_array_equal(labels, reference)

        for seed in range(25):
            rng = np.random.default_rng(seed)
            compare(rng.uniform(0, .05, (1500, 3)), 10)
        # A border point touches two components without being core itself.
        left = np.array([-.009]*32 + [-.005])
        x = np.r_[0., left, -left, .020, .021]
        points = np.column_stack((x, np.zeros((len(x), 2))))
        compare(points, 30)
        compare(points[::-1].copy(), 30)
        compare(points[:5], 30)
        compare(np.zeros((100, 3)), 30)

    @unittest.skipUnless((ROOT / "datasets/mvtec3d/bagel/train/good/xyz/121.tiff").exists(),
                         "optional raw bagel data unavailable")
    def test_dbscan_bagel_subsets(self):
        import open3d as o3d
        o3d.utility.random.seed(42)
        xyz = tifffile.imread(ROOT / "datasets/mvtec3d/bagel/train/good/xyz/121.tiff")
        xyz[~np.isfinite(xyz).all(-1)] = 0
        rgb = np.zeros_like(xyz, dtype="uint8")
        xyz, _ = mv.remove_plane(xyz, rgb)
        sets = [xyz[y:y+75, x:x+100] for y, x in [(200, 300), (380, 150), (520, 350)]]
        sets.append(xyz[(xyz != 0).all(-1)][::16, None, :])
        for block in sets:
            color = np.ones_like(block, dtype="uint8")
            self.assertTrue((block != 0).all(-1).any())
            reference = mv.connected_components_cleaning(block.copy(), color.copy())
            actual = mv.connected_components_cleaning(block.copy(), color.copy(), low_memory=True)
            for a, b in zip(actual, reference):
                np.testing.assert_array_equal(a, b)

    def test_mvtec_scene(self):
        # Odd padding in both dimensions, a dense object, a smaller cluster and noise.
        row, col = np.indices((61, 83))
        rgb = np.stack([row + 1, col + 1, row + col], -1).astype("uint8")
        xyz = np.stack([.1 + col * .001, .2 + row * .001, np.ones_like(row)], -1).astype("f")
        xyz[18:38, 19:39, 2] = .85
        xyz[15:23, 55:63, 2] = .75
        xyz[44, 67, 2] = .5
        xyz[30, 24] = np.nan
        gt = np.zeros(row.shape, dtype="uint8")
        gt[20:23, 32:36] = 255
        group = Path("bagel/test/crack")
        write_sample(self.raw / group, "001", rgb, xyz, gt)
        with dataset_output(self.raw, self.out) as stage:
            self.assertEqual(mv.process_dataset(self.raw, stage), 1)
        self.assertEqual(mv.process_dataset(self.out), 1)
        color, points, mask = paired_sample_paths(self.out / group, require_gt=True)[0]
        # Independent expected arrays: top 19, left 8. Compare every channel.
        for source, actual in [(rgb, read_image(color)), (xyz, tifffile.imread(points))]:
            expected = np.zeros((100, 100, 3), dtype=source.dtype)
            expected[37:57, 27:47] = source[18:38, 19:39]
            expected[49, 32] = 0
            np.testing.assert_array_equal(actual, expected)
        expected_gt = np.zeros((100, 100), dtype="uint8")
        expected_gt[39:42, 40:44] = 255
        np.testing.assert_array_equal(read_image(mask), expected_gt)
        np.testing.assert_array_equal(tifffile.imread(self.raw / group / "xyz/001.tiff"), xyz)

    def test_mvtec_plane_and_cluster_separately(self):
        # Check intermediate results so one stage cannot hide failure of the other.
        v, u = np.indices((40, 50))
        points = np.stack([.1 + .001*u, .2 + .001*v, np.ones_like(v)], -1)
        points[12:27, 11:26, 2] = .8
        points[19, 35, 2] = .6
        rgb = np.ones(points.shape, dtype="uint8")
        p, c = mv.remove_plane(points, rgb)
        self.assertEqual(np.count_nonzero(p[..., 2]), 226)
        self.assertEqual(p[19, 35, 2], .6)
        p, c = mv.connected_components_cleaning(p, c)
        self.assertEqual(np.count_nonzero(p[..., 2]), 225)
        self.assertEqual(p[19, 35, 2], 0)
        np.testing.assert_array_equal(c.any(-1), p.any(-1))

    def test_depth_projection(self):
        self.raw.mkdir()
        d, info, pose = (self.raw / s for s in ("d.png", "i.yaml", "p.txt"))
        encoded = np.array([[0, 250, 65535], [1200, 32768, 58000]], dtype="uint16")
        Image.fromarray(encoded).save(d)
        info.write_text("normalization: {min: 1.25, max: 3.75}", encoding="utf8")
        # A non-identity rotation and translation expose pose direction errors.
        transform = np.array([[0, -1, 0, .2], [1, 0, 0, -.1],
                              [0, 0, 1, .3], [0, 0, 0, 1]])
        np.savetxt(pose, transform)
        world = eye.depth_to_pointcloud(d, info, pose)
        camera = world @ transform[:3, :3].T + transform[:3, 3]
        np.testing.assert_allclose(camera[..., 2], 1.25 + encoded / 65535 * 2.5,
                                   rtol=0, atol=3e-7)
        projected = camera[..., :2] / camera[..., 2:] * 711.11 + [1.5, 1]
        np.testing.assert_allclose(projected, np.indices(encoded.shape)[::-1].transpose(1, 2, 0),
                                   rtol=0, atol=1e-8)

    def test_eyecandies_files(self):
        # A flat background at 2 m and a rectangular foreground at 1 m.
        depth = np.full((512, 512), 65535, dtype="uint16")
        depth[80:180, 300:380] = 0
        rgb = np.zeros((512, 512, 3), dtype="uint8")
        rgb[80:180, 300:380] = [10, 100, 210]
        gt = np.zeros(depth.shape, dtype="uint8")
        gt[95:107, 315:333] = 1
        cases = [("train", "037", "train/good"), ("val", "67", "val/good"),
                 ("test_public", "03", "test/good"), ("test_public", "32", "test/bad")]
        for split, key, _ in cases:
            folder = self.raw / "CandyCane" / split / "data"
            folder.mkdir(parents=True, exist_ok=True)
            Image.fromarray(rgb).save(folder / f"{key}_image_4.png")
            Image.fromarray(depth).save(folder / f"{key}_depth.png")
            (folder / f"{key}_info_depth.yaml").write_text(
                "normalization: {min: 1, max: 2}", encoding="utf8")
            np.savetxt(folder / f"{key}_pose.txt", np.eye(4))
            if split == "test_public":
                Image.fromarray(gt if key == "32" else gt * 0).save(folder / f"{key}_mask.png")
                # Official per-defect masks coexist with the combined test mask.
                for kind in ("bumps", "dents", "colors", "normals"):
                    Image.fromarray(gt * 0).save(folder / f"{key}_{kind}_mask.png")
        self.assertEqual(eye.process_dataset(self.raw, self.out), 4)
        y, x = np.indices(depth.shape)
        expected = np.stack([(x-256)/711.11, -np.ones_like(x), (y-256)/711.11], -1) * .1
        expected[depth != 0] = 0
        for split, key, group in cases:
            out = self.out / "CandyCane" / group
            np.testing.assert_array_equal(read_image(out / f"rgb/{key}.png"), rgb)
            np.testing.assert_allclose(tifffile.imread(out / f"xyz/{key}.tiff"), expected,
                                       rtol=0, atol=1e-8)
            if split == "test_public":
                np.testing.assert_array_equal(read_image(out / f"gt/{key}.png"),
                                              gt * (255 if key == "32" else 0))

    def test_missing_gt_and_mismatched_grid(self):
        a = np.ones((4, 6, 3), dtype="uint8")
        group = self.raw / "bagel/test/crack"
        write_sample(group, "001", a, a)
        with self.assertRaisesRegex(ValueError, "missing gt"):
            mv.process_dataset(self.raw)
        write_sample(group, "001", a, a, np.zeros((6, 4), dtype="uint8"))
        with self.assertRaisesRegex(ValueError, "unaligned grids"):
            mv.process_dataset(self.raw)

    def test_protect_input_and_existing_output(self):
        self.raw.mkdir()
        self.out.mkdir()
        for target, error in [(self.raw / "inside", ValueError), (self.out, FileExistsError)]:
            with self.assertRaises(error), dataset_output(self.raw, target):
                self.fail("Unsafe output directory accepted")


if __name__ == "__main__":
    unittest.main(verbosity=2)
