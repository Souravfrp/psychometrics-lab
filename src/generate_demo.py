"""Create fully synthetic item-response data and a synthetic answer key."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit


def generate(output: Path, seed: int = 2026, n_students: int = 1200, n_items: int = 28):
    rng = np.random.default_rng(seed)
    output.mkdir(parents=True, exist_ok=True)
    n_schools = 30
    school = rng.integers(n_schools, size=n_students)
    gender = rng.choice(["B", "G"], size=n_students)
    theta = rng.normal(size=n_students) + rng.normal(0, 0.28, n_schools)[school]
    slopes = rng.uniform(0.5, 1.7, n_items)
    # Inject a reverse-discriminating item to exercise model diagnostics.
    slopes[0] = -0.9
    intercepts = rng.uniform(-1.5, 0.8, n_items)
    probability = expit(theta[:, None] * slopes + intercepts)
    correct = rng.random((n_students, n_items)) < probability
    options = np.array(list("ABCD"))
    keys = rng.choice(options, n_items)
    data = pd.DataFrame({"student_id": [f"S{i+1:05d}" for i in range(n_students)],
                         "school_id": [f"School {i+1:02d}" for i in school],
                         "group": gender})
    for i, key in enumerate(keys):
        distractors = options[options != key]
        response = np.where(correct[:, i], key, rng.choice(distractors, n_students))
        # Explicitly simulated missing response, scored zero by default.
        response = np.where(rng.random(n_students) < 0.025, "NA", response)
        data[f"item_{i+1:02d}"] = response
    data.to_csv(output / "responses.csv", index=False)
    pd.DataFrame({"item": [f"item_{i+1:02d}" for i in range(n_items)], "key": keys}).to_csv(
        output / "answer_key.csv", index=False)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    generate(args.out, args.seed)
