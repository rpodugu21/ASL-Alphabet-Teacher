"""Shared helpers for real-image evaluation scripts."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


@dataclass(frozen=True)
class ImageAnalysis:
    label: str
    path: Path
    width: int
    height: int
    result: dict[str, Any]


def parse_float_list(value: str) -> tuple[float, ...]:
    import argparse
    import math

    try:
        values = tuple(sorted({float(part.strip()) for part in value.split(",")}))
    except ValueError as error:
        raise argparse.ArgumentTypeError("Expected comma-separated numbers.") from error
    if not values or not all(math.isfinite(number) for number in values):
        raise argparse.ArgumentTypeError("Provide finite comma-separated numbers.")
    return values


def sample_labeled_images(
    dataset: Path,
    sample_count: int,
    seed: int,
) -> list[tuple[str, Path]]:
    if not dataset.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {dataset}")
    if sample_count < 0:
        raise ValueError("Sample count must be zero or a positive integer.")

    images_by_label: dict[str, list[Path]] = {}
    for class_dir in sorted(path for path in dataset.iterdir() if path.is_dir()):
        label = class_dir.name.upper()
        if len(label) != 1 or label not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            raise ValueError(f"Expected a letter-named class folder, found: {class_dir}")
        images = sorted(
            path for path in class_dir.rglob("*")
            if path.is_file()
            and path.suffix.lower() in IMAGE_SUFFIXES
            and path.name.lower().startswith("color_")
        )
        if images:
            images_by_label[label] = images

    if not images_by_label:
        raise FileNotFoundError(
            f"No color images found in letter-named folders under {dataset}"
        )

    total = sum(len(images) for images in images_by_label.values())
    if sample_count == 0 or sample_count >= total:
        return [
            (label, path)
            for label, images in images_by_label.items()
            for path in images
        ]

    labels = sorted(images_by_label)
    if sample_count < len(labels):
        raise ValueError(
            f"At least {len(labels)} samples are required to include every class."
        )

    randomizer = random.Random(seed)
    quotas = {label: 0 for label in labels}
    for _ in range(sample_count):
        available = [
            label for label in labels
            if quotas[label] < len(images_by_label[label])
        ]
        if not available:
            break
        minimum = min(quotas[label] for label in available)
        least_sampled = [label for label in available if quotas[label] == minimum]
        quotas[randomizer.choice(least_sampled)] += 1

    samples = []
    for label in labels:
        samples.extend(
            (label, path)
            for path in sorted(
                randomizer.sample(images_by_label[label], quotas[label])
            )
        )
    return samples


def analyze_images(
    samples: list[tuple[str, Path]],
    yolo_weights: Path,
    hand_model: Path,
) -> list[ImageAnalysis]:
    import numpy as np
    from PIL import Image, ImageOps

    from classification.asl_classification import HandAnalyzer

    analyzer = HandAnalyzer(
        yolo_weights,
        hand_model,
        min_score=0.25,
        image_size=416,
    )
    analyses = []
    try:
        for label, image_path in samples:
            with Image.open(image_path) as image:
                rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
            height, width = rgb.shape[:2]
            result = analyzer.analyze(rgb, image_name=image_path.name)
            analyses.append(ImageAnalysis(label, image_path, width, height, result))
    finally:
        analyzer.close()
    return analyses


def write_svg_chart(
    output_path: Path,
    *,
    title: str,
    subtitle: str,
    x_label: str,
    x_values: list[float],
    series: list[tuple[str, list[float | None], str]],
) -> None:
    import html

    width, height = 1000, 590
    left, right = 105, 955
    plot_top, plot_bottom = 125, 390
    colors = [color for _, _, color in series]
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        "<style>text{font-family:Arial,sans-serif;fill:#172033}"
        ".title{font-size:25px;font-weight:bold}.subtitle{font-size:14px;fill:#475569}"
        ".axis{font-size:12px;fill:#475569}.legend{font-size:13px}"
        ".grid{stroke:#dbe3ec;stroke-width:1}.line{fill:none;stroke-width:3}"
        ".point{stroke:white;stroke-width:1.5}</style>",
        '<rect width="100%" height="100%" fill="#f8fafc"/>',
        f'<text x="45" y="42" class="title">{html.escape(title)}</text>',
        f'<text x="45" y="68" class="subtitle">{html.escape(subtitle)}</text>',
    ]

    for tick in (0, 25, 50, 75, 100):
        y = plot_bottom - (plot_bottom - plot_top) * tick / 100
        svg.extend((
            f'<line x1="{left}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}" class="grid"/>',
            f'<text x="{left - 12}" y="{y + 4:.1f}" text-anchor="end" '
            f'class="axis">{tick}%</text>',
        ))
    svg.extend((
        f'<line x1="{left}" y1="{plot_top}" x2="{left}" y2="{plot_bottom}" '
        'stroke="#64748b"/>',
        f'<line x1="{left}" y1="{plot_bottom}" x2="{right}" y2="{plot_bottom}" '
        'stroke="#64748b"/>',
    ))

    minimum, maximum = min(x_values), max(x_values)

    def x_position(value: float) -> float:
        if minimum == maximum:
            return (left + right) / 2
        return left + (value - minimum) / (maximum - minimum) * (right - left)

    def y_position(value: float) -> float:
        return plot_bottom - value * (plot_bottom - plot_top)

    for value in x_values:
        x = x_position(value)
        svg.append(
            f'<text x="{x:.1f}" y="{plot_bottom + 22}" text-anchor="middle" '
            f'class="axis">{value:g}</text>'
        )
    svg.append(
        f'<text x="{(left + right) / 2:.1f}" y="445" text-anchor="middle" '
        f'class="axis">{html.escape(x_label)}</text>'
    )

    for index, (name, values, color) in enumerate(series):
        points = [
            (x_position(x), y_position(value))
            for x, value in zip(x_values, values)
            if value is not None
        ]
        if points:
            coordinates = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
            svg.append(
                f'<polyline points="{coordinates}" class="line" stroke="{color}"/>'
            )
            for x, y in points:
                svg.append(
                    f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{color}" '
                    'class="point"/>'
                )
        svg.append(
            f'<line x1="55" y1="{485 + index * 30}" '
            f'x2="77" y2="{485 + index * 30}" stroke="{color}" stroke-width="3"/>'
            f'<text x="85" y="{490 + index * 30}" class="legend">'
            f'{html.escape(name)}</text>'
        )
    svg.append("</svg>")
    output_path.write_text("\n".join(svg), encoding="utf-8")
