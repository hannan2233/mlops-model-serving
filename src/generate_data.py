"""Generate the bundled sample dataset: data/sentiment.csv.

The dataset is a small, curated sample of short product/movie review
sentences labelled positive / negative / neutral. It is built from
hand-written sentence templates with slot combinations so every row is
unique, and it is fully deterministic (fixed seed). It exists so the
repo trains end-to-end with no download; swap it for any CSV with
``text`` and ``label`` columns to train on real data.

Usage:
    python -m src.generate_data            # writes data/sentiment.csv
    python -m src.generate_data --n 360    # rows per run (default 360)
"""
from __future__ import annotations

import argparse
import csv
import itertools
import random
from pathlib import Path

POSITIVE = [
    ("I absolutely love this {item}, it exceeded all my expectations", "love"),
    ("This {item} is fantastic and works perfectly every time", "fantastic"),
    ("Really impressed with the quality, highly recommend it to everyone", "impressed"),
    ("The {item} is amazing, I use it every day and it never disappoints", "amazing"),
    ("Excellent value for money and brilliant performance overall", "excellent"),
    ("I am so happy with this purchase, it is exactly what I wanted", "happy"),
    ("Beautifully made and a joy to use, I would buy it again", "beautiful"),
    ("Outstanding quality, fast delivery and great customer service", "outstanding"),
    ("This is the best {item} I have ever owned, five stars", "best"),
    ("Wonderful experience from start to finish, totally worth it", "wonderful"),
    ("Superb design and flawless performance, I am delighted", "superb"),
    ("I love how easy this is to use and how well it works", "love"),
    ("Great product, great price, and it arrived sooner than expected", "great"),
    ("The quality is top notch and it feels really premium", "premium"),
    ("Delightful surprise, far better than I hoped it would be", "delightful"),
    ("Perfect in every way, I cannot recommend it highly enough", "perfect"),
    ("Really pleased with this, it does exactly what it promises", "pleased"),
    ("A brilliant buy, solid, reliable and beautifully finished", "brilliant"),
    ("I am thrilled with the results, it works wonderfully", "thrilled"),
    ("Fantastic experience, the whole thing is just excellent", "fantastic"),
]

NEGATIVE = [
    ("I am really disappointed with this {item}, it stopped working quickly", "disappointed"),
    ("Terrible quality, a complete waste of money, do not buy it", "terrible"),
    ("This {item} is awful and broke within a few days of use", "awful"),
    ("Very poor performance and frustrating to use at all", "poor"),
    ("I hate this product, it does not work as advertised", "hate"),
    ("Cheaply made, flimsy and unreliable, I regret buying it", "cheap"),
    ("Awful experience, it arrived damaged and customer service was useless", "awful"),
    ("The worst {item} I have ever bought, save your money", "worst"),
    ("Extremely disappointing, it failed on the very first day", "disappointing"),
    ("Bad design, uncomfortable and completely overpriced", "bad"),
    ("This is rubbish, it broke straight away and feels cheap", "rubbish"),
    ("I am unhappy with this purchase and would not recommend it", "unhappy"),
    ("Frustrating and unreliable, it keeps failing when I need it", "frustrating"),
    ("Poor quality materials and sloppy finish, very unimpressed", "poor"),
    ("A total letdown, nothing like the description promised", "letdown"),
    ("It stopped working after a week, absolutely dreadful", "dreadful"),
    ("Not worth the price at all, weak performance and bad build", "worthless"),
    ("Horrible product, I want my money back immediately", "horrible"),
    ("Disgusting quality and terrible packaging, avoid it", "disgusting"),
    ("Useless, confusing and badly made, I threw it away", "useless"),
]

NEUTRAL = [
    ("The {item} arrived on time and the packaging was fine", "arrived"),
    ("It works as described, nothing special but nothing wrong either", "described"),
    ("An average product, it does the job without any fuss", "average"),
    ("The {item} is okay for the price, I have no strong feelings", "okay"),
    ("It is a standard model with the usual features included", "standard"),
    ("Delivery took three days and the item matches the photos", "delivery"),
    ("The size is as listed and the colour is roughly as shown", "size"),
    ("It functions normally and the instructions were clear enough", "functions"),
    ("A fairly ordinary product, neither good nor bad overall", "ordinary"),
    ("The {item} came with a manual and a one year warranty", "manual"),
    ("It is fine for occasional use and easy enough to set up", "fine"),
    ("The product is as expected, with no surprises either way", "expected"),
    ("Middle of the road, it works and that is about it", "middle"),
    ("The packaging was plain and the item itself is unremarkable", "plain"),
    ("It does what it says on the box, nothing more or less", "box"),
    ("An acceptable purchase, I would neither praise nor criticise it", "acceptable"),
    ("The item is lightweight and the battery lasts a normal amount of time", "lightweight"),
    ("It arrived in a plain box with the standard accessories", "arrived"),
    ("Fairly typical for this price range, no complaints and no praise", "typical"),
    ("The {item} is functional and looks like the pictures online", "functional"),
]

ITEMS = ["phone", "headphones", "laptop", "coffee maker", "blender", "watch",
         "camera", "speaker", "tablet", "kettle", "toaster", "vacuum cleaner"]
OPENERS = ["", "Honestly, ", "To be fair, ", "In my opinion, ", "After a week of use, "]
CLOSERS = ["", ". Overall it is fine",
           ". That is my honest take", ". Take that as you will"]


def build_rows(n_per_class: int = 120, seed: int = 42) -> list[dict[str, str]]:
    """Build unique rows by combining templates, items, openers and closers."""
    rng = random.Random(seed)
    # template_id identifies the base sentence a row was built from.
    # train.py splits on it (templates 0-13 train, 14-19 test) so the
    # test set uses phrasing the model never saw in training — a plain
    # random row split would leak near-duplicate sentences across the
    # split and inflate the score.
    rows: list[dict[str, str]] = []
    for label, templates in (("positive", POSITIVE), ("negative", NEGATIVE),
                             ("neutral", NEUTRAL)):
        combos = list(itertools.product(enumerate(templates), ITEMS, OPENERS, CLOSERS))
        rng.shuffle(combos)
        for (tid, (template, _tag)), item, opener, closer in combos[:n_per_class]:
            text = opener + template.format(item=item) + closer
            text = text.strip()
            if not text.endswith("."):
                text += "."
            rows.append({"text": text, "label": label, "template_id": tid})
    rng.shuffle(rows)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=120,
                        help="rows per class (default 120, total 360)")
    parser.add_argument("--out", type=Path, default=Path("data/sentiment.csv"))
    args = parser.parse_args()

    rows = build_rows(args.n)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["text", "label", "template_id"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
