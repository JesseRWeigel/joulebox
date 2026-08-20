"""Measure every model that fits, and write the result to data/runs/.

Models are unloaded after measurement so the next one fits without evicting anything this project
did not load. A model that still does not fit is SKIPPED AND RECORDED as skipped, because a
leaderboard missing a row silently is a different leaderboard.
"""
import dataclasses, json, pathlib, sys, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from joulebox import runner, tasks

ROOT = pathlib.Path(__file__).resolve().parent.parent
DEST = ROOT / "data" / "runs"

CANDIDATES = sys.argv[1].split(",") if len(sys.argv) > 1 else [
    "qwen3.5:9b", "gemma4:e4b", "gpt-oss:20b",
]
REPEATS = int(sys.argv[2]) if len(sys.argv) > 2 else 3


def unload(model):
    """Release VRAM so the next model does not have to evict anything to fit."""
    try:
        runner._post("/api/generate", {"model": model, "prompt": "", "keep_alive": 0}, timeout=120)
    except Exception as error:
        print(f"  could not unload {model}: {error}", flush=True)
    time.sleep(3)


skipped = []
for model in CANDIDATES:
    fit = runner.fits_alongside(model)
    if not fit["fits"]:
        print(f"SKIP {model}: {fit['reason']}", flush=True)
        skipped.append({"model": model, **fit})
        continue

    print(f"\n=== {model} ===", flush=True)
    done = [0]

    def progress(attempt, model=model, done=done):
        done[0] += 1
        if done[0] % 10 == 0:
            print(f"  {done[0]} attempts, last {attempt.task_id} "
                  f"{'correct' if attempt.correct else 'wrong  '} {attempt.joules:6.1f} J",
                  flush=True)

    started = time.time()
    try:
        result = runner.run_model(model, repeats=REPEATS, on_progress=progress)
    except Exception as error:
        print(f"  FAILED: {type(error).__name__}: {error}", flush=True)
        skipped.append({"model": model, "fits": True, "reason": f"run failed: {error}"})
        unload(model)
        continue

    result["skipped_models"] = skipped
    result["wall_seconds"] = round(time.time() - started, 1)
    attempts = result["attempts"]
    correct = sum(1 for a in attempts if a["correct"])
    joules = sum(a["joules"] for a in attempts)
    print(f"  {len(attempts)} attempts, {correct} correct, {joules:.0f} J total, "
          f"{result['wall_seconds']:.0f}s wall", flush=True)

    DEST.mkdir(parents=True, exist_ok=True)
    path = DEST / f"{model.replace(':', '-').replace('/', '-')}.json"
    path.write_text(json.dumps(result, indent=1))
    print(f"  wrote {path.name}", flush=True)
    unload(model)

print(f"\ndone. {len(skipped)} model(s) skipped.", flush=True)
