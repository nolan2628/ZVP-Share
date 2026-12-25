from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.build_site import build_poses_site  # noqa: E402
from scripts.process_issue_submission import build_pose_submission_payload  # noqa: E402
from scripts.zppose_tool import (  # noqa: E402
    ZVP_POSE_HEADER_SIZE,
    ZVP_POSE_PIXELS,
    build_zppose_bundle_from_rle,
    validate_pose_meta,
    validate_poses_tree,
    verify_zppose_bundle,
)


def test_poses_tree_is_valid_and_has_starter_packs() -> None:
    items = validate_poses_tree(REPO_ROOT / "poses")
    assert len(items) >= 6
    total_views = sum(len(it["entries"]) for it in items)
    assert total_views >= 16
    for it in items:
        for e in it["entries"]:
            assert len(e["pixels"]) == ZVP_POSE_PIXELS


def test_zppose_merge_roundtrip_and_corrupt_crc_rejected() -> None:
    items = validate_poses_tree(REPO_ROOT / "poses")
    merged_rle = []
    for it in items[:2]:
        for e in it["entries"]:
            merged_rle.append(
                {
                    "name": e["name"],
                    "category": e["category"],
                    "flags": e["flags"],
                    "angle": e["angle"],
                    "rle_bytes": e["rle_bytes"],
                }
            )

    blob = build_zppose_bundle_from_rle(merged_rle)
    parsed = verify_zppose_bundle(blob, decode_pixels=True)
    assert len(parsed) == len(merged_rle)

    bad_hdr = bytearray(blob)
    bad_hdr[28] ^= 0xFF
    with pytest.raises(ValueError, match="Header CRC32"):
        verify_zppose_bundle(bytes(bad_hdr), decode_pixels=False)

    bad_data = bytearray(blob)
    bad_data[-1] ^= 0xFF
    with pytest.raises(ValueError, match="Data CRC32"):
        verify_zppose_bundle(bytes(bad_data), decode_pixels=False)

    with pytest.raises(ValueError, match="Header"):
        verify_zppose_bundle(blob[: ZVP_POSE_HEADER_SIZE - 1], decode_pixels=False)


def test_validate_pose_meta_bounds() -> None:
    bad = {
        "id": "INVALID ID",
        "name": "Test",
        "category": "Half",
        "author": "alice",
        "license": "CC0-1.0",
    }
    with pytest.raises(ValueError, match="pose id"):
        validate_pose_meta(bad)

    bad["id"] = "valid-pose"
    bad["category"] = "UnknownCat"
    with pytest.raises(ValueError, match="category"):
        validate_pose_meta(bad)


def test_build_site_outputs_valid_poses_catalog_and_bundles() -> None:
    build_poses_site(REPO_ROOT)
    pcat_path = REPO_ROOT / "site" / "data" / "poses_catalog.json"
    assert pcat_path.is_file()
    pcat = json.loads(pcat_path.read_text(encoding="utf-8"))
    assert pcat["count"] >= 6
    assert pcat["total_views"] >= 16
    assert len(pcat["poses"]) == pcat["count"]

    for pk in pcat["poses"]:
        assert (REPO_ROOT / "site" / pk["file"]).is_file()
        assert (REPO_ROOT / "site" / pk["preview"]).is_file()
        assert len(pk["views"]) == pk["view_count"]
        for v in pk["views"]:
            assert (REPO_ROOT / "site" / v["preview"]).is_file()
            assert len(v["rle_b64"]) > 16

    for b in pcat["bundles"]:
        raw = (REPO_ROOT / "site" / b["file"]).read_bytes()
        entries = verify_zppose_bundle(raw, decode_pixels=False)
        assert len(entries) == b["count"]


def test_process_pose_issue_submission(tmp_path: Path) -> None:
    sample_zppose = (REPO_ROOT / "poses" / "tangshuipian-feisty" / "bundle.zppose").read_bytes()
    att_url = "https://github.com/user-attachments/files/123/soft.zplook"
    body = f"""### 姿势包唯一 ID (pose_id)
alice-sunset-walk

### 中文显示名称 (Name)
日落漫步半身

### 英文显示名称 (English Name，可选)
Sunset Walk Portrait

### 姿势分类 (Category)
Half

### 开源再分发协议 (License)
CC0-1.0

### 拍摄构图说明与焦段建议
适合 50mm 黄金时段半身抓拍。

### 姿势包文件 (.zppose 附件)
[walk.zppose]({att_url})
"""
    tdir, meta, raw = build_pose_submission_payload(
        body=body,
        poses_dir=tmp_path,
        issue_author="alice-dev",
        fetcher=lambda url: sample_zppose,
    )
    assert tdir == tmp_path / "alice-sunset-walk"
    assert meta["id"] == "alice-sunset-walk"
    assert meta["name"] == "日落漫步半身"
    assert meta["name_en"] == "Sunset Walk Portrait"
    assert meta["author"] == "alice-dev"
    assert raw == sample_zppose

    with pytest.raises(ValueError, match="已存在"):
        build_pose_submission_payload(
            body=body.replace("alice-sunset-walk", "tangshuipian-feisty"),
            poses_dir=REPO_ROOT / "poses",
            issue_author="alice-dev",
            fetcher=lambda url: sample_zppose,
        )
