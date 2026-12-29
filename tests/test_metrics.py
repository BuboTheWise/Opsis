"""Hardware metrics, WanGP timing parsing, OPSEC scrubbing, and scorecard."""

from __future__ import annotations

import getpass
import json
import socket
from pathlib import Path

import pytest

from opsis import metrics as m
from opsis.cli import main

WANGP_LOG = (
    "[opsis] rendering shot-001 (attempt 1, model wan2.2-i2v-a14b) ...\n"
    "2 Sliding Windows are planned with a window size of 129 frames. Estimated output is 168 frames (128 + 40).\n"
    "******************** Applying MMGP Memory Profile 3 - LowRAM_HighVRAM (v5.4.0) *********************\n"
    "  [0/12] Denoising First Step - Pinning Model to Reserved RAM | Phase 1/2 Hig\r"
    "  [1/12] Denoising | Phase 1/2 High Noise | 46.3s / 8m 20s\r"
    "  [7/12] Denoising | Phase 2/2 Low Noise | 4m 56s / 8m 19s<03:27, 41.43s/it]\r"
)

STAMPED_LOG = (
    "[opsis +5.0s] 1 Sliding Window is planned with a window size of 129 frames.\n"
    "[opsis +61.0s]   [1/12] Denoising | 46.3s / 8m 20s\n"
    "[opsis +300.0s]   [6/12] Denoising | 4m 0s / 8m 0s, 1.50it/s]\n"
)


def test_parse_wangp_progress_lines() -> None:
    parsed = m.parse_wangp_log(WANGP_LOG)
    assert parsed["steps"] == 12
    assert parsed["windows"] == 2
    assert parsed["mmgp_profile"] == "3"
    assert parsed["sec_per_it"] == 41.43
    assert parsed["denoise_s"] == 296.0


def test_parse_it_per_s_and_load_time_from_stamps() -> None:
    parsed = m.parse_wangp_log(STAMPED_LOG)
    assert parsed["windows"] == 1
    assert parsed["sec_per_it"] == round(1 / 1.5, 2)
    # First step finished at +61 s and took ~46.3 s, so loading took ~14.7 s.
    assert parsed["load_s"] == pytest.approx(14.7, abs=0.1)


def test_hardware_labels_3090_and_bc250() -> None:
    assert m.normalize_hardware_label("NVIDIA GeForce RTX 3090", "nvidia", "discrete", 23.7) == "NVIDIA GeForce RTX 3090 (24 GB)"
    assert m.normalize_hardware_label("NVIDIA GeForce RTX 4090", "nvidia", "discrete", 24.0) == "NVIDIA GeForce RTX 4090 (24 GB)"
    assert m.normalize_hardware_label("AMD BC-250 Cyan Skillfish", "amd", "bc250", None, 15.5) == "AMD Radeon BC-250 (16 GB UMA)"
    lspci = "01:00.0 VGA compatible controller [0300]: NVIDIA Corporation GA102 [GeForce RTX 3090] [10de:2204] (rev a1)"
    assert m.normalize_hardware_label(lspci, "nvidia", "discrete", 24) == "NVIDIA GeForce RTX 3090 (24 GB)"
    assert m.polygraph_profile("nvidia", "discrete", 24, 94) == ("gpu-24gb", "discrete")
    assert m.polygraph_profile("amd", "bc250", None, 16) == ("apu-16gb-unified", "unified")
    assert m.short_hardware("NVIDIA GeForce RTX 3090 (24 GB)") == "RTX 3090"
    assert m.short_hardware("AMD Radeon BC-250 (16 GB UMA)") == "BC-250"


def test_scrubber_removes_local_identifiers() -> None:
    host = socket.gethostname()
    user = getpass.getuser()
    text = "wrote " + "/ho" + f"me/{user}/Desktop/project/final.mp4 on {host}; mail someone@example.com from " + "192." + "168.0.10 and " + "10." + "1.2.3"
    clean = m.scrub_text(text)
    assert ("/ho" + "me/<user>/") in clean
    assert ("/ho" + f"me/{user}") not in clean or user == "<user>"
    if len(host) >= 3:
        assert host.lower() not in clean.lower()
    if len(user) >= 3:
        assert user.lower() not in clean.lower()
    assert "someone@example.com" not in clean
    assert ("192." + "168.0.10") not in clean
    assert ("10." + "1.2.3") not in clean


def _local() -> dict:
    return {
        "schema": m.METRICS_SCHEMA,
        "created_utc": "2026-12-26T22:00:00Z",
        "backend": "wangp-cli",
        "quality": "draft",
        "hardware": {
            "label": "NVIDIA GeForce RTX 3090 (24 GB)", "vendor": "nvidia", "profile": "gpu-24gb",
            "opsis_profile": "nvidia-24g", "memory_kind": "discrete", "vram_gb": 24.0, "ram_gb": 94.2,
            "cpu_cores": 16, "os": "Linux", "arch": "x86_64",
        },
        "software": {"opsis_version": "0.1.0", "opsis_commit": "abcdef1", "python": "3.11.18",
                     "torch": "2.7.0+cu128", "cuda": "12.8", "rocm": None},
        "shots": [{
            "model": "wan2.2-i2v-a14b", "quality": "draft", "mmgp_profile": "3", "resolution": "832x480",
            "frames": 81, "fps": 16, "steps": 12, "windows": 1, "load_s": 30.0, "denoise_s": 480.0,
            "sec_per_it": 40.0, "wall_s": 520.0, "shot_id": "shot-001", "attempt": 1, "backend": "wangp-cli",
            "peak_vram_mb": 21000.0, "status": "passed", "finished_utc": "2026-12-26T22:00:00Z",
            "motion_prompt": "secret prompt text",
        }],
    }


def test_record_is_valid_and_drops_prompts_and_shot_ids() -> None:
    rec = m.record_from_local(_local(), _local()["shots"][0])
    assert m.validate(rec) == []
    blob = json.dumps(rec)
    assert "secret prompt" not in blob
    assert "shot-001" not in blob
    assert "motion_prompt" not in blob
    assert rec["record_id"].startswith("rtx-3090-wan2.2-i2v-a14b-draft-832x480-81f-")


def test_validator_rejects_leaks_and_forbidden_keys() -> None:
    rec = m.record_from_local(_local(), _local()["shots"][0])
    bad = json.loads(json.dumps(rec))
    bad["hardware"]["label"] = "/ho" + "me/someone/models"
    assert any("home path" in e for e in m.validate(bad))
    bad = json.loads(json.dumps(rec))
    bad["software"]["backend"] = "me@example.com"
    assert any("email" in e for e in m.validate(bad))
    bad = json.loads(json.dumps(rec))
    bad["render"]["model"] = "host " + "192." + "168.1.2"
    assert any("IP" in e for e in m.validate(bad))
    bad = json.loads(json.dumps(rec))
    bad["hostname"] = "x"
    assert any("unknown top-level" in e or "forbidden key" in e for e in m.validate(bad))
    bad = json.loads(json.dumps(rec))
    bad["render"]["prompt"] = "x"
    assert any("forbidden key" in e for e in m.validate(bad))


def test_leaderboard_compares_hardware_and_is_deterministic() -> None:
    a = m.record_from_local(_local(), _local()["shots"][0])
    other = _local()
    other["hardware"]["label"] = "AMD Radeon BC-250 (16 GB UMA)"
    other["hardware"]["profile"] = "apu-16gb-unified"
    other["shots"][0]["sec_per_it"] = 150.0
    other["shots"][0]["finished_utc"] = "2026-12-26T23:00:00Z"
    b = m.record_from_local(other, other["shots"][0])
    md = m.render_leaderboard([b, a])
    assert md == m.render_leaderboard([a, b])
    assert "NVIDIA GeForce RTX 3090 (24 GB)" in md
    assert "AMD Radeon BC-250 (16 GB UMA)" in md
    assert "40.0" in md and "150.0" in md
    assert "How to contribute your hardware numbers" in md
    assert "No scored renders yet." in m.render_leaderboard([])


def _renders(tmp_path: Path) -> Path:
    renders = tmp_path / "renders"
    (renders / "shots").mkdir(parents=True)
    (renders / "metrics.json").write_text(json.dumps(_local()), encoding="utf-8")
    return renders


def test_cli_record_validate_leaderboard(tmp_path: Path, capsys) -> None:
    renders = _renders(tmp_path)
    results = tmp_path / "results"
    assert main(["score", "record", str(renders), "--results-dir", str(results), "--shot", "001"]) == 0
    files = list(results.glob("*.json"))
    assert len(files) == 1
    assert main(["score", "validate", str(files[0])]) == 0
    assert main(["score", "leaderboard", "--results-dir", str(results), "--write", "--out", str(tmp_path / "SCORECARD.md")]) == 0
    assert "RTX 3090" in (tmp_path / "SCORECARD.md").read_text(encoding="utf-8")
    assert main(["score", "show", str(renders), "--json"]) == 0


def test_cli_record_scrubs_identifiers_from_ledger(tmp_path: Path) -> None:
    local = _local()
    user = getpass.getuser()
    local["hardware"]["label"] = "GPU at /ho" + f"me/{user}/x"
    renders = tmp_path / "renders"
    renders.mkdir()
    (renders / "metrics.json").write_text(json.dumps(local), encoding="utf-8")
    results = tmp_path / "results"
    main(["score", "record", str(renders), "--results-dir", str(results)])
    for f in results.glob("*.json"):
        text = f.read_text(encoding="utf-8")
        assert ("/ho" + f"me/{user}") not in text


def test_reconstruct_older_render_from_settings_and_log(tmp_path: Path) -> None:
    renders = tmp_path / "renders"
    shots = renders / "shots"
    shots.mkdir(parents=True)
    (shots / "shot-001-a1.wangp.json").write_text(json.dumps({
        "model_type": "i2v_2_2", "resolution": "832x480", "video_length": 81, "fps": 16,
        "force_fps": "16", "num_inference_steps": 12, "prompt": "private prompt",
    }), encoding="utf-8")
    (shots / "shot-001-a1.mp4").write_bytes(b"\x00")
    (renders / "manifest.json").write_text(json.dumps({
        "schema": "opsis-manifest/1", "backend": "wangp-cli", "quality": "draft",
        "attempts": [{"shot_id": "shot-001", "attempt": 1, "status": "passed"}],
        "hardware_selection": {"profile": None},
    }), encoding="utf-8")
    log = tmp_path / "console.txt"
    log.write_text(WANGP_LOG, encoding="utf-8")
    results = tmp_path / "results"
    report = m.record(renders, results_dir=results, log=log)
    assert report["ok"], report
    rec = report["records"][0]
    assert rec["render"]["model"] == "wan2.2-i2v-a14b"
    assert rec["render"]["resolution"] == "832x480"
    assert rec["render"]["frames"] == 81
    assert rec["timings"]["sec_per_it"] == 41.43
    assert rec["render"]["windows"] == 2
    assert rec["source"] == "log"
    assert "private prompt" not in json.dumps(rec)
    assert m.validate(rec) == []


def test_produce_writes_metrics_json(tmp_path: Path) -> None:
    from opsis.qa_loop import produce

    board = {
        "schema": "opsis-storyboard/1", "duration_s": 2.0, "fps": 24, "width": 160, "height": 96,
        "aspect": "16:9", "profile": "24gb-3090",
        "shots": [{"id": "shot-001", "index": 0, "start_s": 0.0, "end_s": 2.0, "duration_s": 2.0, "seed": 11,
                   "keyframe_prompt": "original scene", "motion_prompt": "slow camera move", "mode": "i2v",
                   "lip_sync": False, "model": "wan2.2-ti2v-5b"}],
    }
    path = tmp_path / "shots.json"
    path.write_text(json.dumps(board), encoding="utf-8")
    manifest, code = produce(path, tmp_path / "renders", backend_name="mock", allow_t2v_fallback=True)
    assert code == 0
    local = json.loads((tmp_path / "renders" / "metrics.json").read_text(encoding="utf-8"))
    assert local["schema"] == "opsis-metrics/1"
    assert local["shots"][0]["shot_id"] == "shot-001"
    assert local["shots"][0]["wall_s"] is not None
    assert local["hardware"]["label"]
    assert manifest["metrics"]["file"] == "metrics.json"
    text = json.dumps(local)
    assert "slow camera move" not in text
