"""Generate the bundled, reproducible plate example using the normal comparison engine."""
import json
from datetime import datetime, timezone
from pathlib import Path

from evaluation.dataset import make_case
from realitydiff.engine import Engine


def main():
    folder = Path(__file__).resolve().parents[1] / "frontend" / "public" / "demo"
    folder.mkdir(parents=True, exist_ok=True)
    case = make_case("panel", "mixed", 17)
    result, assets = Engine(profile="demo").compare(case.before, case.after)
    result.update(id="demo", environment="Calibration bay", created_at=datetime.now(timezone.utc).isoformat(),
                  benchmark_case=case.name, assets={})
    for key, image in assets.items():
        image.save(folder / f"{key}.png")
        result["assets"][key] = f"/demo/{key}.png"
    case.before.save(folder / "capture_before.png")
    case.after.save(folder / "capture_after.png")
    (folder / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
