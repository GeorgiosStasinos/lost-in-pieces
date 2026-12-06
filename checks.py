"""Run: python checks.py. Include CNN integration: python checks.py --deep."""
import sys
import unittest
import numpy as np
from PIL import Image
from puzzle import make_puzzle, make_states, render, evaluate, rotate_solution
from features import describe, extract_features, make_costs
from solver import solve, total_cost
from main import ROOT, run, step_image

CHECK_DEEP = "--deep" in sys.argv
if CHECK_DEEP:
    sys.argv.remove("--deep")


def sample():
    with Image.open(ROOT/"data/astronaut.png") as image:
        return image.copy()


class Checks(unittest.TestCase):
    def test_inverse_rotations(self):
        tiles, truth = make_puzzle(sample(), 3, seed=7)
        states = make_states(tiles)
        lookup = {(s["piece"], s["turns"]): i for i, s in enumerate(states)}
        correct = [0]*9
        for piece, position in enumerate(truth["position"]):
            correct[position] = lookup[(piece, int(truth["turns"][piece]))]
        self.assertTrue(np.array_equal(render(correct, states, 3), truth["image"]))
        rotated = rotate_solution(correct, states, 3, 1)
        metrics, _ = evaluate(rotated, states, 3, truth)
        self.assertEqual(metrics["strict"]["rotation"], 0)
        self.assertEqual(metrics["strict"]["oriented_neighbor"], 1)
        self.assertEqual(metrics["aligned"]["joint"], 1)

    def test_neighbors_do_not_hide_rotation_errors(self):
        tiles, truth = make_puzzle(sample(), 2)
        states = make_states(tiles)
        correct = [0]*4
        for i, state in enumerate(states):
            piece = state["piece"]
            if state["turns"] == truth["turns"][piece]:
                correct[truth["position"][piece]] = i
        first = states[correct[0]]
        correct[0] = next(i for i,s in enumerate(states) if s["piece"] == first["piece"]
                          and s["turns"] == (first["turns"]+1)%4)
        metrics, _ = evaluate(correct, states, 2, truth)
        self.assertEqual(metrics["strict"]["neighbor"], 1)
        self.assertEqual(metrics["strict"]["oriented_neighbor"], .5)

    def test_uniform_images_no_nan(self):
        for value in [0, 255]:
            image = Image.fromarray(np.full((128,128,3), value, np.uint8))
            tiles, _ = make_puzzle(image, 2)
            states = make_states(tiles)
            features = extract_features(states)
            for mode in ["color", "classical"]:
                right, down = make_costs(states, features, mode)
                layout, cost, steps = solve(states, 2, right, down)
                self.assertTrue(np.isfinite(cost))
                self.assertEqual(len({states[i]["piece"] for i in layout}), 4)
                self.assertAlmostEqual(cost, total_cost(layout, 2, right, down))
            descriptor = describe(np.array(image))
            self.assertAlmostEqual(descriptor["color"].sum(), 1)
            self.assertTrue(np.all(descriptor["local"] == 0))

    def test_greedy_known_costs_and_nonreuse(self):
        states = [{"piece": i, "turns": 0} for i in range(4)]
        right, down = np.full((4,4),10.), np.full((4,4),10.)
        np.fill_diagonal(right, np.inf)
        np.fill_diagonal(down, np.inf)
        right[0,1] = right[2,3] = down[0,2] = down[1,3] = 0
        layout, cost, steps = solve(states, 2, right, down)
        self.assertEqual(layout, [0,1,2,3])
        self.assertEqual(cost, 0)
        self.assertEqual(steps, [[0],[0,1],[0,1,2],[0,1,2,3]])

    def test_reproducible_no_rotations(self):
        a = run(sample(), grid=2, seed=4, rotations=False)
        b = run(sample(), grid=2, seed=4, rotations=False)
        self.assertEqual(a["layout"], b["layout"])
        self.assertEqual(a["cost"], b["cost"])
        self.assertTrue(all(s["turns"] == 0 for s in a["states"]))
        self.assertTrue(np.all(step_image(a, 1)[64:] == 225))

    def test_real_classical_example(self):
        result = run(sample(), grid=3)
        # A heuristic need not solve every tile; guard against a broken pipeline.
        self.assertGreaterEqual(result["metrics"]["aligned"]["joint"], .75)

    @unittest.skipUnless(CHECK_DEEP, "Use --deep for actual pretrained CNN tests")
    def test_pretrained_deep_and_combined(self):
        tiles, _ = make_puzzle(sample(), 2)
        states = make_states(tiles)
        features = extract_features(states, use_deep=True)
        self.assertEqual(features["deep"].shape, (16,5,64))
        self.assertTrue(np.isfinite(features["deep"]).all())
        self.assertFalse(np.allclose(features["deep"][0], features["deep"][4]))
        for mode in ["deep", "combined"]:
            right, down = make_costs(states, features, mode)
            layout, cost, _ = solve(states, 2, right, down)
            self.assertTrue(np.isfinite(cost))
            self.assertEqual(len({states[i]["piece"] for i in layout}), 4)

    def test_demo_button(self):
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_file(str(ROOT/"app.py"), default_timeout=120).run()
        self.assertEqual(len(app.exception), 0)
        app.selectbox[1].set_value(2)
        app.button[0].click().run()
        self.assertEqual(len(app.exception), 0)
        self.assertIn("result", app.session_state)


if __name__ == "__main__":
    unittest.main(verbosity=2)
