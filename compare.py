"""Run the small comparison: python compare.py (includes pretrained CNN)."""
import csv
import json
from PIL import Image
from main import ROOT, run, save_result


if __name__ == "__main__":
    folder = ROOT/"examples"
    folder.mkdir(exist_ok=True)
    rows = []
    for name in ["astronaut", "coffee", "chelsea"]:
        for grid in [2, 3]:
            for mode in ["color", "classical", "deep", "combined"]:
                with Image.open(ROOT/"data"/(name+".png")) as image:
                    result = run(image, grid=grid, seed=0, mode=mode)
                save_result(result, folder/f"{name}_{grid}_{mode}")
                row = {"image": name, "grid": grid, "mode": mode,
                       "seed": 0, "cost": result["cost"], "F_adj": -result["cost"],
                       "seconds": result["seconds"]}
                for group in ["strict", "aligned"]:
                    for metric, value in result["metrics"][group].items():
                        row[group+"_"+metric] = value
                rows.append(row)
                print(f"{name} {grid}x{grid} {mode}: joint={row['aligned_joint']:.1%}", flush=True)
                # Keep completed results even if a later run is interrupted.
                with (folder/"summary.csv").open("w", newline="", encoding="utf-8") as file:
                    writer = csv.DictWriter(file, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
                (folder/"summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
