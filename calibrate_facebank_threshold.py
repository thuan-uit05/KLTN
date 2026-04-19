from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def load_facebank(path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = np.load(path, allow_pickle=True)
    return data["names"].astype(str), data["embeddings"].astype(np.float32)


def evaluate_leave_one_out(
    names: np.ndarray,
    embeddings: np.ndarray,
    thresholds: list[float],
) -> None:
    persons = np.array(sorted(set(names)))
    sims = embeddings @ embeddings.T
    np.fill_diagonal(sims, -9.0)

    scores = []
    margins = []
    correct = []

    for idx, true_name in enumerate(names):
        person_scores = []
        for person in persons:
            person_scores.append(float(sims[idx, names == person].max()))

        order = np.argsort(person_scores)[::-1]
        best_idx = order[0]
        second_idx = order[1]

        scores.append(person_scores[best_idx])
        margins.append(person_scores[best_idx] - person_scores[second_idx])
        correct.append(persons[best_idx] == true_name)

    scores = np.asarray(scores)
    margins = np.asarray(margins)
    correct = np.asarray(correct)

    same = (names[:, None] == names[None, :]) & ~np.eye(len(names), dtype=bool)
    diff = names[:, None] != names[None, :]
    all_sims = embeddings @ embeddings.T

    print(f"Facebank embeddings: {len(names)}")
    print(f"Top-1 leave-one-out accuracy: {correct.mean():.3f}")
    print(
        "Same-person cosine p10/p50/mean: "
        f"{np.percentile(all_sims[same], 10):.3f} / "
        f"{np.percentile(all_sims[same], 50):.3f} / "
        f"{all_sims[same].mean():.3f}"
    )
    print(
        "Different-person cosine p95/p99/max: "
        f"{np.percentile(all_sims[diff], 95):.3f} / "
        f"{np.percentile(all_sims[diff], 99):.3f} / "
        f"{all_sims[diff].max():.3f}"
    )
    print()
    print("threshold | accepted | accepted_acc | unknown")
    for threshold in thresholds:
        accepted = scores >= threshold
        accepted_count = int(accepted.sum())
        accepted_acc = float((correct & accepted).sum() / max(1, accepted_count))
        unknown_count = int((~accepted).sum())
        print(
            f"{threshold:9.2f} | "
            f"{accepted_count:8d} | "
            f"{accepted_acc:12.3f} | "
            f"{unknown_count:7d}"
        )

    print()
    print("Tip: if everything is Unknown, lower the recognition threshold first.")
    print("For this facebank, 0.40 is a practical starting point; 0.45 is stricter.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--facebank",
        type=Path,
        default=Path("mobilefacenet_runs_phase1/multi_facebank.npz"),
    )
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=[0.30, 0.35, 0.38, 0.40, 0.42, 0.45],
    )
    args = parser.parse_args()

    names, embeddings = load_facebank(args.facebank)
    evaluate_leave_one_out(names, embeddings, args.thresholds)


if __name__ == "__main__":
    main()
