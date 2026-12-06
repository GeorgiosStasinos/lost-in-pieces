"""Cut/shuffle images, draw solutions, and measure their accuracy."""
import numpy as np
from PIL import Image, ImageOps


def make_puzzle(image, grid=3, seed=0, rotations=True):
    if not 2 <= grid <= 5:
        raise ValueError("Use a grid from 2 to 5.")
    image = ImageOps.exif_transpose(image).convert("RGB")
    image = ImageOps.fit(image, (grid * 64, grid * 64),
                        method=Image.Resampling.LANCZOS)
    original = np.array(image)
    tiles = []
    for row in range(grid):
        for col in range(grid):
            tiles.append(original[row*64:(row+1)*64, col*64:(col+1)*64])

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(tiles))
    applied = rng.integers(0, 4, len(tiles)) if rotations else np.zeros(len(tiles), int)
    observed = [np.rot90(tiles[index], int(turn)).copy()
                for index, turn in zip(order, applied)]
    # Keep the answers separate. They are never arguments to solve().
    truth = {"position": order, "turns": (-applied) % 4, "image": original}
    return observed, truth


def make_states(tiles, rotations=True):
    """A state is simply one piece with one possible corrective rotation."""
    states = []
    for piece, tile in enumerate(tiles):
        for turns in (range(4) if rotations else [0]):
            states.append({"piece": piece, "turns": turns,
                           "image": np.rot90(tile, turns).copy()})
    return states


def render(layout, states, grid):
    rows = []
    for row in range(grid):
        images = [states[layout[row*grid+col]]["image"] for col in range(grid)]
        rows.append(np.concatenate(images, axis=1))
    return np.concatenate(rows, axis=0)


def pairs(layout, states, grid, physical_sides=False):
    """Return unordered neighboring piece pairs (optionally with their sides)."""
    found = set()
    for position, state_id in enumerate(layout):
        # side numbering: top=0, right=1, bottom=2, left=3
        neighbors = []
        if position % grid < grid-1:
            neighbors.append((position+1, 1, 3))
        if position // grid < grid-1:
            neighbors.append((position+grid, 2, 0))
        a = states[state_id]
        for other, side_a, side_b in neighbors:
            b = states[layout[other]]
            if physical_sides:
                first = (a["piece"], (side_a+a["turns"]) % 4)
                second = (b["piece"], (side_b+b["turns"]) % 4)
            else:
                first, second = a["piece"], b["piece"]
            found.add(tuple(sorted((first, second))))
    return found


def rotate_solution(layout, states, grid, turns):
    """Rotate the complete arrangement, for evaluation only."""
    lookup = {(s["piece"], s["turns"]): i for i, s in enumerate(states)}
    moved = np.rot90(np.array(layout).reshape(grid, grid), turns).ravel()
    return [lookup[(states[i]["piece"], (states[i]["turns"]+turns) % 4)]
            for i in moved]


def evaluate(layout, states, grid, truth, rotations=True):
    correct = [None] * len(layout)
    lookup = {(s["piece"], s["turns"]): i for i, s in enumerate(states)}
    for piece, position in enumerate(truth["position"]):
        correct[position] = lookup[(piece, int(truth["turns"][piece]))]
    true_pairs = pairs(correct, states, grid)
    true_sides = pairs(correct, states, grid, physical_sides=True)

    def measure(candidate):
        right_position, right_rotation = [], []
        for position, state_id in enumerate(candidate):
            state = states[state_id]
            right_position.append(truth["position"][state["piece"]] == position)
            right_rotation.append(truth["turns"][state["piece"]] == state["turns"])
        return {
            "placement": float(np.mean(right_position)),
            "rotation": float(np.mean(right_rotation)),
            "joint": float(np.mean(np.array(right_position) & right_rotation)),
            "neighbor": len(pairs(candidate, states, grid) & true_pairs)/len(true_pairs),
            "oriented_neighbor": len(pairs(candidate, states, grid, True) & true_sides)/len(true_sides),
        }

    # Never use this alignment inside the solver: it needs the answers.
    best_layout, best_turn, best_metrics = layout, 0, measure(layout)
    for turns in (range(1, 4) if rotations else []):
        candidate = rotate_solution(layout, states, grid, turns)
        metrics = measure(candidate)
        if (metrics["joint"], metrics["placement"], metrics["rotation"]) > (
                best_metrics["joint"], best_metrics["placement"], best_metrics["rotation"]):
            best_layout, best_turn, best_metrics = candidate, turns, metrics
    return {"strict": measure(layout), "aligned": best_metrics,
            "alignment_ccw_degrees": best_turn*90}, best_layout
