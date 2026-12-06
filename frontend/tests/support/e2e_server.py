from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from image_yolo_faces import webui
from image_yolo_faces.ingest import FaceEncoder, ModelLike
from image_yolo_faces.workspaces import (
    DEFAULT_WORKSPACE_NAME,
    ensure_workspace_layout,
    workspace_photos_dir,
    workspace_report_path,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        while True:
            chunk = file_handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def make_fixture_image(path: Path, color: tuple[int, int, int], label: str) -> None:
    image = Image.new("RGB", (96, 96), color)
    drawer = ImageDraw.Draw(image)
    drawer.rectangle((10, 10, 86, 86), outline=(255, 255, 255), width=4)
    drawer.text((18, 40), label, fill=(255, 255, 255))
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def seed_workspace(workspace_root: Path) -> Path:
    ensure_workspace_layout(workspace_root, DEFAULT_WORKSPACE_NAME)
    ensure_workspace_layout(workspace_root, "archive")

    photos_dir = workspace_photos_dir(workspace_root, DEFAULT_WORKSPACE_NAME)

    repo_root = Path(__file__).resolve().parents[3]
    seed_fixture = repo_root / "frontend" / "tests" / "fixtures" / "zebra.png"
    if not seed_fixture.exists():
        raise FileNotFoundError(seed_fixture)

    apple_image = photos_dir / "apple.png"
    zebra_image = photos_dir / "zebra.png"
    shutil.copyfile(seed_fixture, zebra_image)
    make_fixture_image(apple_image, (154, 103, 44), "apple")

    apple_bbox = [16.0, 16.0, 72.0, 72.0]
    apple_bbox_secondary = [24.0, 20.0, 80.0, 76.0]
    zebra_bbox = [18.0, 18.0, 74.0, 74.0]

    report = {
        "group_by_person": False,
        "images": [
            {
                "image": "apple.png",
                "face_count": 2,
                "faces": [
                    {
                        "bbox": apple_bbox,
                        "confidence": 0.97,
                        "person_id": 1,
                    },
                    {
                        "bbox": apple_bbox_secondary,
                        "confidence": 0.91,
                        "person_id": 1,
                    },
                ],
                "added_at": 1_000_000_000,
                "hashes": {"sha256": sha256_file(apple_image)},
            },
            {
                "image": "zebra.png",
                "face_count": 2,
                "faces": [
                    {
                        "bbox": zebra_bbox,
                        "confidence": 0.96,
                        "person_id": 1,
                    },
                    {
                        "bbox": zebra_bbox,
                        "confidence": 0.95,
                        "person_id": 2,
                    },
                ],
                "added_at": 2_000_000_000,
                "hashes": {"sha256": sha256_file(zebra_image)},
            },
        ],
        "next_person_id": 3,
        "people": [
            {
                "person_id": 1,
                "name": "Zulu",
                "face_count": 3,
                "centroid": [1.0],
                "aliases": [],
                "faces": [
                    {
                        "image": "apple.png",
                        "face_index": 0,
                        "bbox": apple_bbox,
                        "confidence": 0.97,
                        "person_id": 1,
                    },
                    {
                        "image": "apple.png",
                        "face_index": 1,
                        "bbox": apple_bbox_secondary,
                        "confidence": 0.91,
                        "person_id": 1,
                    },
                    {
                        "image": "zebra.png",
                        "face_index": 0,
                        "bbox": zebra_bbox,
                        "confidence": 0.96,
                        "person_id": 1,
                    },
                ],
            },
            {
                "person_id": 2,
                "name": "Alpha",
                "face_count": 1,
                "centroid": [1.0],
                "aliases": [],
                "faces": [
                    {
                        "image": "zebra.png",
                        "face_index": 1,
                        "bbox": zebra_bbox,
                        "confidence": 0.95,
                        "person_id": 2,
                    }
                ],
            },
        ],
    }

    report_path = workspace_report_path(workspace_root, DEFAULT_WORKSPACE_NAME)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report_path


def fake_scan_image_entry(
    model: ModelLike,
    face_encoder: FaceEncoder | None,
    image_path: Path,
    confidence: float,
    added_at_ns: int,
    group_by_person: bool,
    person_threshold: float,
    people: list[dict[str, Any]],
    next_person_id: int,
    storage_root: Path | None = None,
) -> tuple[dict[str, Any], int]:
    del (
        model,
        face_encoder,
        confidence,
        group_by_person,
        person_threshold,
        people,
        storage_root,
    )

    return (
        {
            "image": image_path.name,
            "face_count": 0,
            "faces": [],
            "added_at": added_at_ns,
            "hashes": {},
        },
        next_person_id,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspaces-root", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", required=True, type=int)
    args = parser.parse_args()

    workspaces_root = Path(args.workspaces_root)
    workspaces_root.mkdir(parents=True, exist_ok=True)
    seed_workspace(workspaces_root)

    webui.scan_image_entry = fake_scan_image_entry  # ty: ignore[invalid-assignment]
    appclass = webui.App(workspaces_root)
    app = appclass.create_app()

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
