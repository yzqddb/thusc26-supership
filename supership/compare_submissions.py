"""Compare two submission files detection by detection.

Used to show that an optimised pipeline reproduces the reference pipeline:
for every image the detections must come back in the same order with the same
labels, and the boxes/scores must agree (exactly, or within a tolerance when the
arithmetic is legitimately reordered, e.g. fp16).

    python -m supership.compare_submissions --reference a.json --submission b.json

Exit code is 0 when the two files agree within the requested tolerance.
"""

import argparse
import json
import sys
from collections import defaultdict


def load(path):
    with open(path, "r", encoding="utf-8") as handle:
        records = json.load(handle)
    grouped = defaultdict(list)
    for record in records:
        grouped[record["image_id"]].append(record)
    return grouped, len(records)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", required=True)
    parser.add_argument("--submission", required=True)
    parser.add_argument("--atol", type=float, default=0.0, help="absolute tolerance on bbox/score")
    parser.add_argument("--rtol", type=float, default=0.0, help="relative tolerance on bbox/score")
    parser.add_argument("--top", type=int, default=10, help="how many mismatches to print")
    return parser.parse_args()


def main():
    args = parse_args()
    ref, ref_count = load(args.reference)
    sub, sub_count = load(args.submission)

    only_ref = sorted(set(ref) - set(sub))
    only_sub = sorted(set(sub) - set(ref))
    shared = sorted(set(ref) & set(sub))

    label_mismatch = 0
    order_mismatch = 0
    value_mismatch = 0
    count_mismatch = 0
    worst = 0.0
    worst_at = None
    examples = []

    for image_id in shared:
        left = ref[image_id]
        right = sub[image_id]
        if len(left) != len(right):
            count_mismatch += 1
            if len(examples) < args.top:
                examples.append((image_id, "count", len(left), len(right)))
            continue
        for index, (a, b) in enumerate(zip(left, right)):
            if a["category_id"] != b["category_id"]:
                label_mismatch += 1
                if len(examples) < args.top:
                    examples.append((image_id, "label", a["category_id"], b["category_id"]))
                break
            delta = max(
                abs(a["score"] - b["score"]),
                max(abs(x - y) for x, y in zip(a["bbox"], b["bbox"])),
            )
            if delta > worst:
                worst = delta
                worst_at = (image_id, index)
            if args.atol or args.rtol:
                scale = max(1.0, max(abs(x) for x in a["bbox"]), abs(a["score"]))
                if delta > args.atol + args.rtol * scale:
                    value_mismatch += 1
                    if len(examples) < args.top:
                        examples.append((image_id, "value", a, b))
                    break
            elif delta != 0.0:
                value_mismatch += 1
                order_mismatch += int(a["score"] != b["score"])
                if len(examples) < args.top:
                    examples.append((image_id, "value", a, b))
                break

    print(f"records: reference={ref_count} submission={sub_count}")
    print(f"images : reference={len(ref)} submission={len(sub)} shared={len(shared)}")
    if only_ref:
        print(f"missing in submission: {len(only_ref)} (first {only_ref[:5]})")
    if only_sub:
        print(f"extra in submission  : {len(only_sub)} (first {only_sub[:5]})")
    print(f"count mismatches  : {count_mismatch}")
    print(f"label mismatches  : {label_mismatch}")
    print(f"value mismatches  : {value_mismatch} (score-order flips: {order_mismatch})")
    print(f"max abs deviation : {worst:.8g}" + (f" at {worst_at}" if worst_at else ""))
    for item in examples:
        print("  example:", item)

    ok = not only_ref and not only_sub and not count_mismatch and not label_mismatch and not value_mismatch
    print("RESULT:", "identical" if ok else "DIFFERENT")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
