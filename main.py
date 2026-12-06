"""Run: python main.py --image data/astronaut.png --grid 3 --mode classical"""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image, ImageDraw
from puzzle import make_puzzle, make_states, render, evaluate
from features import extract_features, make_costs
from solver import solve

ROOT = Path(__file__).resolve().parent


def run(image, grid=3, seed=0, mode="classical", rotations=True):
    tiles, truth = make_puzzle(image, grid, seed, rotations)
    states = make_states(tiles, rotations)
    start = time.perf_counter()
    features = extract_features(states, use_deep=mode in ["deep", "combined"])
    right, down = make_costs(states, features, mode)
    layout, cost, steps = solve(states, grid, right, down)
    seconds = time.perf_counter()-start
    metrics, aligned = evaluate(layout, states, grid, truth, rotations)
    return {"tiles": tiles, "truth": truth, "states": states, "layout": layout,
            "aligned": aligned, "cost": cost, "steps": steps, "metrics": metrics,
            "seconds": seconds, "grid": grid, "seed": seed, "mode": mode,
            "rotations": rotations}


def step_image(result, count):
    grid = result["grid"]
    canvas = np.full((grid*64, grid*64, 3), 225, dtype=np.uint8)
    for position, state_id in enumerate(result["layout"][:count]):
        row, col = divmod(position, grid)
        canvas[row*64:(row+1)*64, col*64:(col+1)*64] = result["states"][state_id]["image"]
    return canvas


def marked_image(result):
    grid, states, truth = result["grid"], result["states"], result["truth"]
    image = Image.fromarray(render(result["aligned"], states, grid))
    draw = ImageDraw.Draw(image)
    for position, state_id in enumerate(result["aligned"]):
        state = states[state_id]
        correct = (truth["position"][state["piece"]] == position and
                   truth["turns"][state["piece"]] == state["turns"])
        row, col = divmod(position, grid)
        draw.rectangle((col*64+1, row*64+1, col*64+62, row*64+62),
                       outline="green" if correct else "red", width=2)
    return image


def save_result(result, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    grid, states = result["grid"], result["states"]
    observed = make_states(result["tiles"], rotations=False)
    images = {
        "original": result["truth"]["image"],
        "shuffled": render(list(range(grid*grid)), observed, grid),
        "reconstructed": render(result["layout"], states, grid),
        "aligned_for_evaluation": render(result["aligned"], states, grid),
        "errors": np.array(marked_image(result)),
    }
    for name, image in images.items():
        Image.fromarray(image).save(directory/(name+".png"))
    record = {key: result[key] for key in ["grid", "seed", "mode", "rotations", "cost", "seconds", "metrics"]}
    record["F_adj"] = -result["cost"]
    record["solution"] = [{"piece": states[i]["piece"], "ccw_degrees": states[i]["turns"]*90}
                          for i in result["layout"]]
    (directory/"result.json").write_text(json.dumps(record, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Simple greedy image jigsaw")
    parser.add_argument("--image", default=str(ROOT/"data/astronaut.png"))
    parser.add_argument("--grid", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mode", choices=["color", "classical", "deep", "combined"], default="classical")
    parser.add_argument("--no-rotations", action="store_true")
    parser.add_argument("--out", default="output")
    args = parser.parse_args()
    try:
        with Image.open(args.image) as image:
            result = run(image, args.grid, args.seed, args.mode, not args.no_rotations)
        save_result(result, args.out)
        print(json.dumps(result["metrics"], indent=2))
        print(f"Cost: {result['cost']:.4f}. Results saved in: {args.out}")
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"Error: {error}\n")
