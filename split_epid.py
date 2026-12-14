"""Split one COCO export by case without copying images or modifying source data."""
from argparse import ArgumentParser
import json
from pathlib import Path
import random


def partition(data, seed):
    cases = set()
    ids = set()
    for image in data["images"]:
        if image.get("case_id") in (None, ""):
            raise ValueError(
                "Every image needs a case_id. Never infer cases from frame order."
            )
        cases.add(str(image["case_id"]))
        if image["id"] in ids:
            raise ValueError("Duplicate COCO image id")
        ids.add(image["id"])
    if any(ann["image_id"] not in ids for ann in data["annotations"]):
        raise ValueError("An annotation references an unknown image")
    ordered = sorted(cases)
    if len(ordered) < 10:
        raise ValueError("At least 10 distinct cases are required for a 7:2:1 split")
    random.Random(seed).shuffle(ordered)
    first, second = round(len(ordered) * 0.7), round(len(ordered) * 0.9)
    result = {}
    for name, group in [
        ("train", ordered[:first]),
        ("val", ordered[first:second]),
        ("test", ordered[second:]),
    ]:
        members = set(group)
        images = [image for image in data["images"] if str(image["case_id"]) in members]
        chosen = {im["id"] for im in images}
        anns = [ann for ann in data["annotations"] if ann["image_id"] in chosen]
        result[name] = dict(data, images=images, annotations=anns)
    return result


def write_splits(source, root, seed):
    split = partition(json.loads(Path(source).read_text(encoding="utf8")), seed)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if any((root / f"{name}.json").exists() for name in split):
        raise FileExistsError(
            "Split files already exist. Choose a new output directory."
        )
    for name, content in split.items():
        with (root / f"{name}.json").open("x", encoding="utf8") as handle:
            json.dump(content, handle, ensure_ascii=False)
        print(
            name,
            len(content["images"]),
            "images",
            len({str(im["case_id"]) for im in content["images"]}),
            "cases",
        )


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    write_splits(args.source, args.output, args.seed)
