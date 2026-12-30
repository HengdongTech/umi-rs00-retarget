"""Offline checks for published models and trajectories. NumPy only, no controller."""
import hashlib
import json
import unittest
import xml.etree.ElementTree as ET

import numpy as np

from umi_replay.planning import corrected_034 as corrected
from umi_replay.planning import repeat_034 as repeat
from umi_replay.kinematics import robot_description as model
from examples.hand_axes.mirrored_v1 import corrected_poses
from umi_replay import ROOT

DATA = ROOT / "gento-neck-replay-10"


class PublicAssets(unittest.TestCase):
    def test_models(self):
        self.assertEqual(hashlib.sha256(model.URDF.read_bytes()).hexdigest(), model.V2_034_MODEL_SHA256)
        for path, count in [(model.URDF, 103), (model.PARALLEL_URDF, 56)]:
            meshes = ET.parse(path).findall(".//mesh")
            refs = {m.attrib["filename"].removeprefix("package://") for m in meshes}
            self.assertEqual(len(refs), count)
            for ref in refs:
                self.assertTrue((model.PACKAGE_ROOT / ref).is_file(), ref)

    def test_recordings(self):
        entries = json.loads((DATA / "manifest.json").read_text())["episodes"]
        self.assertEqual([e["episode"] for e in entries], list(range(0, 307, 34)))
        for e in entries:
            path = DATA / f"ep_{e['episode']:03d}"
            with self.subTest(episode=e["episode"]), np.load(path.with_suffix(".npz"), allow_pickle=False) as d:
                n = e["frames"]
                self.assertEqual(d["episode_index"].item(), e["episode"])
                state, action = d["base_T_tcp_state_m"], d["base_T_tcp_action_m"]
                self.assertEqual(state.shape, (n, 2, 4, 4))
                self.assertEqual(action.shape, state.shape)
                np.testing.assert_allclose(state[1:], action[:-1], rtol=0, atol=1e-10)
                csv = np.loadtxt(path.with_suffix(".csv"), delimiter=",", skiprows=1)
                np.testing.assert_allclose(csv[:, 4:24], d["state20"])
                np.testing.assert_allclose(csv[:, 24:44], d["action20"])

    def test_corrected_034(self):
        with np.load(DATA / "ep_034.npz", allow_pickle=False) as d:
            poses = corrected_poses(np.concatenate((d["base_T_tcp_state_m"][:1], d["base_T_tcp_action_m"])))
            openings = np.vstack((d["state20"][:1], d["action20"]))[:, [9, 19]]
        with np.load(corrected.CANDIDATE, allow_pickle=False) as ik:
            np.testing.assert_array_equal(ik["poses_m"], poses)
            knots = ik["q_si"] * np.r_[1000., np.full(16, 180. / np.pi)]
        for profile in (corrected, repeat):
            with np.load(profile.PATH, allow_pickle=False) as plan:
                self.assertTrue(plan["offline_only"].item())
                self.assertEqual(plan["urdf_sha256"].item(), model.V2_034_MODEL_SHA256)
                ix, q = plan["knot_indices"], plan["command_mm_deg"]
                q.setflags(write=False)
                profile.assert_path(q)
                profile.check_targets(ix, plan["poses_m"])
                np.testing.assert_array_equal(plan["poses_m"], poses)
                np.testing.assert_array_equal(q[ix], knots)
                np.testing.assert_array_equal(plan["recorded_opening_lr"], openings)
                if profile is repeat:
                    schedule = np.loadtxt(profile.OUT / "openings_034.csv", delimiter=",", skiprows=1)
                    np.testing.assert_allclose(schedule[:, 0], plan["time_s"], atol=1e-10)
                    np.testing.assert_allclose(schedule[ix, 1:], openings, rtol=0, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
