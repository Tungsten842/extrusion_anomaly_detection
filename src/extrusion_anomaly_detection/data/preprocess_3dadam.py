import argparse
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import polars as pl
from torchcodec.decoders import decode_image
from torchcodec.encoders import JpegEncoder
from torchvision.transforms import v2
from tqdm import tqdm

# Object-level split of 3D-ADAM. An object is a physical copy of a part:
# normals are grouped by (part, copy letter A-D), defective ones by
# (part, defect, copy letter or "X" when the file name has none).
#
# - normals: per part one copy goes to val, one to test, the others to train
# - each defective object goes entirely to val or to test, never to train
# - val and test: K anomalies per defect type, RATIO normals per anomaly
#
# The random choices are repeated N_ATTEMPTS times (Random(0), Random(1), ...)
# and the attempt with the fewest parts that are not exactly RATIO:1 is kept.

SEED = 0
K = 4
RATIO = 9
EVAL_SPLITS = ("val", "test")
N_ATTEMPTS = 3000


def object_key(part, defect, stem):
    if not defect:
        letter = re.search(r"_([A-Z])$", stem)
        return (part, letter[1]) if letter else None

    match = re.fullmatch(r"\d+(?:_([A-Z]))?", stem)
    if match is None:
        raise ValueError(f"unexpected file name: {part}/{defect}/{stem}")
    return (part, defect, match[1] or "X")


def list_images(raw_dir):
    """RGB images, laid out as <raw_dir>/<part>/<split>/<good|defect>/rgb/<name>.png"""
    rows = []
    for path in sorted(raw_dir.glob("*/*/*/rgb/*.png")):
        part, original_split, folder = path.relative_to(raw_dir).parts[:3]
        defect = "" if folder == "good" else folder
        rows.append(
            {
                "path": path,
                "name": f"{original_split}_{folder}_{path.stem}",
                "part": part,
                "defect": defect,
                "label": int(bool(defect)),
                "key": object_key(part, defect, path.stem),
            }
        )
    return rows


def group_by_object(rows, label):
    groups = defaultdict(list)
    for row in rows:
        if row["label"] == label and row["key"] is not None:
            groups[row["key"]].append(row)
    return groups


def assign_instances(normals, parts):
    """Per part: first shuffled copy -> val, second -> test, the others -> train."""
    rng = random.Random(SEED)
    instances = {}
    for part in parts:
        letters = sorted(letter for p, letter in normals if p == part)
        if len(letters) < 3:
            raise ValueError(f"{part}: at least 3 copies needed, found {letters}")
        rng.shuffle(letters)
        instances[part] = {
            "val": letters[0],
            "test": letters[1],
            "train": sorted(letters[2:]),
        }
    return instances


def split_objects(objects_of, rng):
    """Each defective object goes to val or test: half and half per defect type
    (the extra object of odd types alternates), and objects of the same part are
    kept on different sides when possible."""
    defects = list(objects_of)
    odd_types = [d for d in defects if len(objects_of[d]) % 2]
    rng.shuffle(odd_types)
    extra = {d: EVAL_SPLITS[i % 2] for i, d in enumerate(odd_types)}

    side = {}
    part_count = {s: Counter() for s in EVAL_SPLITS}
    rng.shuffle(defects)
    for defect in defects:
        objects = list(objects_of[defect])
        rng.shuffle(objects)
        limit = {s: len(objects) // 2 for s in EVAL_SPLITS}
        if len(objects) % 2:
            limit[extra[defect]] += 1

        count = Counter()
        for obj in objects:
            allowed = [s for s in EVAL_SPLITS if count[s] < limit[s]]
            fewest = min(part_count[s][obj[0]] for s in allowed)
            s = rng.choice([x for x in allowed if part_count[x][obj[0]] == fewest])
            side[obj] = s
            count[s] += 1
            part_count[s][obj[0]] += 1
    return side


def pick_images(side, objects_of, images_of, capacity, rng):
    """K anomalies per defect type and split, spread over the objects of that type
    (objects of parts with more room for normals first)."""
    used = {s: Counter() for s in EVAL_SPLITS}
    chosen = {s: [] for s in EVAL_SPLITS}
    defects = list(objects_of)
    rng.shuffle(defects)
    for defect in defects:
        for s in EVAL_SPLITS:
            objects = [o for o in objects_of[defect] if side[o] == s]
            if not objects:
                raise ValueError(f"{defect}: no object in {s}")
            rng.shuffle(objects)
            objects.sort(key=lambda o: used[s][o[0]] - capacity[o[0]][s])
            for i, obj in enumerate(objects):
                n = K // len(objects) + (1 if i < K % len(objects) else 0)
                if n:
                    chosen[s] += rng.sample(images_of[obj], n)
                    used[s][obj[0]] += n
    return chosen


def plan_normals(chosen, available, rng):
    """Normals per part and split: RATIO per anomaly of the part (capped by the
    copy size), the rest spread over the other parts, first those without anomalies."""
    plan = {}
    for s in EVAL_SPLITS:
        anomalies = Counter(row["part"] for row in chosen[s])
        give = {p: min(RATIO * anomalies[p], available[p][s]) for p in available}
        deficit = RATIO * len(chosen[s]) - sum(give.values())

        extra = Counter()
        tiers = [
            [p for p in available if anomalies[p] == 0],
            [p for p in available if anomalies[p] > 0],
        ]
        for tier in tiers:
            while deficit > 0:
                candidates = [p for p in tier if give[p] + extra[p] < available[p][s]]
                if not candidates:
                    break
                fewest = min(extra[p] for p in candidates)
                part = rng.choice([p for p in candidates if extra[p] == fewest])
                extra[part] += 1
                deficit -= 1
        if deficit > 0:
            raise ValueError(f"{s}: not enough normals")
        plan[s] = {p: give[p] + extra[p] for p in available}
    return plan


def attempt_score(chosen, plan):
    """(parts that are not exactly RATIO:1, difference in distinct parts val-test)"""
    not_exact = 0
    for s in EVAL_SPLITS:
        anomalies = Counter(row["part"] for row in chosen[s])
        not_exact += sum(1 for p in plan[s] if plan[s][p] != RATIO * anomalies[p])
    n_parts = {s: len({row["part"] for row in chosen[s]}) for s in EVAL_SPLITS}
    return not_exact, abs(n_parts["val"] - n_parts["test"])


def search_anomalies(objects_of, images_of, available):
    capacity = {
        p: {s: available[p][s] // RATIO for s in EVAL_SPLITS} for p in available
    }

    best = None
    for attempt in range(N_ATTEMPTS):
        rng = random.Random(attempt)
        side = split_objects(objects_of, rng)
        chosen = pick_images(side, objects_of, images_of, capacity, rng)
        plan = plan_normals(chosen, available, rng)
        score = attempt_score(chosen, plan)
        if best is None or score < best[0]:
            best = (score, chosen, plan)
    return best[1], best[2]


def sample_normals(normals, instances, plan):
    rng = random.Random(SEED + 1)
    picked = {s: [] for s in EVAL_SPLITS}
    for part in sorted(instances):
        for s in EVAL_SPLITS:
            pool = list(normals[(part, instances[part][s])])
            rng.shuffle(pool)
            picked[s] += pool[: plan[s][part]]
    return picked


def make_splits(rows):
    parts = sorted({row["part"] for row in rows})
    normals = group_by_object(rows, 0)
    anomalies = group_by_object(rows, 1)

    instances = assign_instances(normals, parts)
    available = {
        p: {s: len(normals[(p, instances[p][s])]) for s in EVAL_SPLITS} for p in parts
    }

    objects = sorted(anomalies)
    objects_of = {
        d: [o for o in objects if o[1] == d] for d in sorted({o[1] for o in objects})
    }
    chosen, plan = search_anomalies(objects_of, anomalies, available)
    picked = sample_normals(normals, instances, plan)

    train = [
        row
        for key, group in normals.items()
        if key[1] in instances[key[0]]["train"]
        for row in group
    ]
    splits = {"train": train}
    for s in EVAL_SPLITS:
        splits[s] = chosen[s] + picked[s]
    return {s: sorted(split, key=lambda r: r["path"]) for s, split in splits.items()}


def check_splits(splits):
    """No physical object in two splits, K anomalies per defect type in val and test."""
    split_of = defaultdict(set)
    for s, split_rows in splits.items():
        for row in split_rows:
            split_of[row["key"]].add(s)
    assert all(len(s) == 1 for s in split_of.values()), "object in more than one split"

    assert not any(row["label"] for row in splits["train"]), "anomaly in train"
    defects = {row["defect"] for s in EVAL_SPLITS for row in splits[s] if row["label"]}
    for s in EVAL_SPLITS:
        per_defect = Counter(row["defect"] for row in splits[s] if row["label"])
        assert all(per_defect[d] == K for d in defects), f"{s}: {per_defect}"
        n_normal = sum(1 for row in splits[s] if not row["label"])
        assert n_normal == RATIO * sum(per_defect.values()), f"{s}: {n_normal} normals"


def process_image(row, split, output_dir, transform):
    image = transform(decode_image(row["path"]))

    output_path = output_dir / split / row["part"] / f"{row['name']}.jpg"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    JpegEncoder(image).to_file(output_path, quality=99)

    return str(output_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--raw", type=Path, default=Path("dataset_3dadam_raw/adam3d_cropped")
    )
    parser.add_argument("--output", type=Path, default=Path("dataset_3dadam"))
    args = parser.parse_args()

    rows = list_images(args.raw)
    if not rows:
        raise FileNotFoundError(f"no RGB images in {args.raw}")

    splits = make_splits(rows)
    check_splits(splits)

    transform = v2.Compose(
        [
            v2.Resize(size=512),
            v2.CenterCrop(size=512),
        ]
    )

    args.output.mkdir(parents=True, exist_ok=True)
    for split, split_rows in splits.items():
        output_paths = [
            process_image(row, split, args.output, transform)
            for row in tqdm(split_rows, desc=split)
        ]
        pl.DataFrame(
            {
                "img_path": output_paths,
                "part": [row["part"] for row in split_rows],
                "defect": [row["defect"] for row in split_rows],
                "object": ["_".join(row["key"]) for row in split_rows],
                "label": [row["label"] for row in split_rows],
            }
        ).write_csv(args.output / f"{split}.csv")


if __name__ == "__main__":
    main()
