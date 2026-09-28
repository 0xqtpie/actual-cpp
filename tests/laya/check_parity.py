"""Fail on tokenization, numerical, or decision drift against pinned PyTorch fixtures."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cli", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument(
        "--require-backend",
        help="fail if a fixture uses a different backend, e.g. CUDA0",
    )
    parser.add_argument("--logit-atol", type=float, default=0.04)
    parser.add_argument("--probability-atol", type=float, default=0.01)
    args = parser.parse_args()
    golden = Path(__file__).parent / "golden"
    maximum = {"logit": 0.0, "probability": 0.0, "score": 0.0, "action": 0.0}
    for fixture_path in sorted(golden.glob("*.json")):
        fixture = json.loads(fixture_path.read_text())
        if "questions" not in fixture:
            continue
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json") as request:
            json.dump(
                {k: fixture[k] for k in ("state", "questions")},
                request,
                ensure_ascii=False,
            )
            request.flush()
            run = subprocess.run(
                [
                    str(args.cli.resolve()),
                    "-m",
                    str(args.model),
                    "-f",
                    request.name,
                    "--device",
                    args.device,
                    "-t",
                    "4",
                ],
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
        if run.returncode:
            raise AssertionError(
                f"{fixture_path.name}: runtime failed: {run.stderr[-2000:]}"
            )
        if args.require_backend:
            selected = [
                line.split("Laya backend: ", 1)[1].strip()
                for line in run.stderr.splitlines()
                if "Laya backend: " in line
            ]
            assert selected == [args.require_backend], (fixture_path.name, selected)
        actual = json.loads(run.stdout)
        for qid, expected in fixture["per_question"].items():
            observed = actual["per_question"][qid]
            for key in ("input_ids", "marker_pos", "options"):
                assert observed[key] == expected[key], (fixture_path.name, qid, key)
            for key, category, tolerance in (
                ("raw_logits", "logit", args.logit_atol),
                ("act_logits", "action", args.logit_atol),
            ):
                assert len(observed[key]) == len(expected[key])
                delta = max(
                    abs(a - b)
                    for a, b in zip(observed[key], expected[key], strict=True)
                )
                maximum[category] = max(maximum[category], delta)
                # The checkpoint's action logits are around 1,500; F16 weights
                # require a relative tolerance as well as the absolute bound.
                allowed = tolerance + (
                    0.002 * max(abs(v) for v in expected[key])
                    if category == "action"
                    else 0
                )
                assert delta <= allowed, (fixture_path.name, qid, key, delta, allowed)
            expected_answer = fixture["answers"][qid]
            answer = actual["answers"][qid]
            assert answer.keys() == expected_answer.keys(), (
                qid,
                answer.keys(),
                expected_answer.keys(),
            )
            if "choice" in answer:
                assert answer["choice"] == expected_answer["choice"], (
                    fixture_path.name,
                    qid,
                    "choice",
                )
            if "legend" in answer:
                assert answer["legend"] == expected_answer["legend"]
            pairs = [
                (answer[key], expected_answer[key], "probability")
                for key in ("confidence", "answer_confidence", "noul")
                if key in answer
            ]
            pairs.extend(
                (value, expected_answer["probabilities"][key], "probability")
                for key, value in answer.get("probabilities", {}).items()
            )
            pairs.append(
                (
                    answer["action"]["act_probability"],
                    expected_answer["action"]["act_probability"],
                    "probability",
                )
            )
            if "score" in answer:
                pairs.append((answer["score"], expected_answer["score"], "score"))
            for a, b, category in pairs:
                delta = abs(a - b)
                maximum[category] = max(maximum[category], delta)
                assert delta <= args.probability_atol, (
                    fixture_path.name,
                    qid,
                    category,
                    delta,
                )
        print(f"PASS {fixture_path.stem}")
    print(
        json.dumps(
            {
                "model": str(args.model),
                "device": args.device,
                "required_backend": args.require_backend,
                "max_absolute_error": maximum,
            }
        )
    )


if __name__ == "__main__":
    main()
