"""asset_intake: every provider call is a fake transport; nothing here touches the network."""

import json
import struct
from pathlib import Path

import pytest

from slate_stage import budget
from slate_stage.tools import asset_intake as ai


def make_glb(textured: bool, verts: int = 12) -> bytes:
    doc = {
        "asset": {"version": "2.0"},
        "accessors": [{"count": verts, "type": "VEC3", "componentType": 5126}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
    }
    if textured:
        doc["textures"], doc["images"] = [{"source": 0}], [{"uri": "x.png"}]
    body = json.dumps(doc).encode()
    body += b" " * (-len(body) % 4)
    return (
        b"glTF"
        + struct.pack("<II", 2, 20 + len(body))
        + struct.pack("<II", len(body), 0x4E4F534A)
        + body
    )


class FakeTransport:
    status_url = "https://queue.fal.run/s"
    glb_url = "https://v3.fal.media/x.glb"

    def __init__(self, glb: bytes, ledger=None):
        self.glb, self.ledger, self.calls, self.downloads = glb, ledger, [], []
        self.ledger_rows_at_download = None

    def request(self, method, url, headers, body):
        self.calls.append((method, url))
        if method == "POST":
            return {"status_url": self.status_url, "response_url": "https://queue.fal.run/r",
                    "request_id": "req1", "result": "task1"}  # fmt: skip
        if url == "https://queue.fal.run/r":
            return {"model_mesh": {"url": self.glb_url}}
        status = "SUCCEEDED" if "meshy" in url else "COMPLETED"
        return {"status": status, "model_urls": {"glb": self.glb_url}}

    def download(self, url):
        self.downloads.append(url)
        if self.ledger is not None:
            self.ledger_rows_at_download = budget._rows(self.ledger)
        return self.glb

    def as_transport(self):
        return ai.Transport(self.request, self.download)


@pytest.fixture
def ledger(tmp_path):
    return tmp_path / "ledger.jsonl"


@pytest.fixture
def image(tmp_path):
    path = tmp_path / "src.png"
    path.write_bytes(b"not-really-a-png")
    return path


def run(argv, ledger, tp=None, env=None):
    return ai.main(
        [*argv, "--ledger", str(ledger)], env=env or {}, transport=tp, sleep=lambda s: None
    )


def test_local_is_free_and_writes_sidecar(tmp_path, ledger):
    asset = tmp_path / "hero_cutout.glb"
    asset.write_bytes(make_glb(textured=False, verts=12))
    assert run(["--asset", str(asset)], ledger) == 0
    side = json.loads((tmp_path / "hero_cutout.glb.intake.json").read_text())
    assert side["provider"] == "local" and side["actual_usd"] == 0.0
    assert side["vertex_count"] == 12 and side["untextured"] is True
    assert side["sha256"] == ai.sha256_bytes(asset.read_bytes())
    assert "warning" in side
    assert not ledger.exists()


def test_local_rejects_non_glb(tmp_path, ledger):
    asset = tmp_path / "bad.glb"
    asset.write_bytes(b"nope")
    assert run(["--asset", str(asset)], ledger) == 1


def test_dry_run_no_network_no_ledger(image, ledger, capsys):
    fake = FakeTransport(b"")
    argv = ["--provider", "fal", "--image", str(image), "--dry-run"]
    code = run(argv, ledger, fake.as_transport(), env={"FAL_KEY": "sekrit-value"})
    out = capsys.readouterr().out
    assert code == 0 and fake.calls == [] and not ledger.exists()
    plan = json.loads(out)
    assert plan["key_present"] is True and plan["estimated_usd"] == 0.5
    assert plan["remaining_usd"] == budget.ART_CAP_USD
    assert "sekrit-value" not in out


def test_dry_run_missing_key_reports_false(image, ledger, capsys):
    assert run(["--provider", "meshy", "--image", str(image), "--dry-run"], ledger) == 0
    assert json.loads(capsys.readouterr().out)["key_present"] is False


@pytest.mark.parametrize(("provider", "var"), [("fal", "FAL_KEY"), ("meshy", "MESHY_API_KEY")])
def test_missing_key_exits_2(provider, var, image, ledger, capsys):
    fake = FakeTransport(make_glb(True))
    code = run(["--provider", provider, "--image", str(image)], ledger, fake.as_transport())
    assert code == 2 and var in capsys.readouterr().err
    assert fake.calls == [] and not ledger.exists()


def test_cap_exceeded_refuses_before_transport(image, ledger):
    budget.append_art(category="x", provider="p", usd=29.9, path=ledger)
    fake = FakeTransport(make_glb(True))
    code = run(["--provider", "fal", "--image", str(image)], ledger, fake.as_transport(),
               env={"FAL_KEY": "k"})  # fmt: skip
    assert code == 1 and fake.calls == [] and fake.downloads == []
    assert budget.art_usd(ledger) == 29.9


def test_dry_run_over_cap_exits_1(image, ledger):
    budget.append_art(category="x", provider="p", usd=29.9, path=ledger)
    assert run(["--provider", "meshy", "--image", str(image), "--dry-run"], ledger) == 1


@pytest.mark.parametrize(("provider", "var"), [("fal", "FAL_KEY"), ("meshy", "MESHY_API_KEY")])
def test_paid_success_records_ledger_before_download(provider, var, tmp_path, image, ledger):
    fake = FakeTransport(make_glb(True, verts=30), ledger)
    if provider == "meshy":
        fake.glb_url = "https://assets.meshy.ai/m.glb"
    out = tmp_path / "sub" / "gen.glb"
    code = run(["--provider", provider, "--image", str(image), "--out", str(out),
                "--rig-target", "blender_rigify_basic_human", "--pose-mode", "t-pose"],
               ledger, fake.as_transport(), env={var: "k"})  # fmt: skip
    assert code == 0
    rows = fake.ledger_rows_at_download
    assert rows and rows[0]["category"] == "3d_asset" and rows[0]["provider"] == provider
    assert budget.art_usd(ledger) == ai.EST_USD[provider]
    side = json.loads((tmp_path / "sub" / "gen.glb.intake.json").read_text())
    assert side["provider"] == provider and side["actual_usd"] == ai.EST_USD[provider]
    assert side["source_image_sha256"] == ai.sha256_file(image)
    assert side["untextured"] is False and side["vertex_count"] == 30
    assert side["rig"] == {"target": "blender_rigify_basic_human", "pose_mode": "t-pose"}
    assert out.read_bytes() == fake.glb


def test_provider_failure_spends_nothing(image, ledger):
    class Failing(FakeTransport):
        def request(self, method, url, headers, body):
            if method == "GET":
                return {"status": "FAILED"}
            return super().request(method, url, headers, body)

    fake = Failing(make_glb(True))
    code = run(["--provider", "fal", "--image", str(image)], ledger, fake.as_transport(),
               env={"FAL_KEY": "k"})  # fmt: skip
    assert code == 1 and not ledger.exists() and fake.downloads == []


def paid_fal(image, ledger, fake, tmp_path):
    out = tmp_path / "gen.glb"
    argv = ["--provider", "fal", "--image", str(image), "--out", str(out)]
    return run(argv, ledger, fake.as_transport(), env={"FAL_KEY": "k"}), out


@pytest.mark.parametrize("payload", [b"<html>error page</html>", b"glTF" + b"\0" * 8 + b"[]"])
def test_paid_non_glb_download_is_not_persisted(payload, tmp_path, image, ledger, capsys):
    fake = FakeTransport(payload)
    code, out = paid_fal(image, ledger, fake, tmp_path)
    assert code == 1 and "already recorded" in capsys.readouterr().err
    assert not out.exists() and not Path(f"{out}.intake.json").exists()


def test_malformed_glb_json_is_refused_not_traceback(tmp_path):
    body = b"[]  "
    glb = b"glTF" + struct.pack("<II", 2, 20 + len(body)) + struct.pack("<II", 4, 0x4E4F534A) + body
    with pytest.raises(ai.IntakeError):
        ai.inspect_glb(glb)
    asset = tmp_path / "a.glb"
    asset.write_bytes(glb)
    assert run(["--asset", str(asset)], tmp_path / "l.jsonl") == 1


@pytest.mark.parametrize(
    "bad",
    ["http://queue.fal.run/s", "file:///etc/passwd", "data:text/plain,x", "https://evil.example/s",
     "https://queue.fal.run.evil.example/s", "https://u:p@queue.fal.run/s",
     "https://queue.fal.run/s\nx", "https://queue.fal.run:8443/s"],
)  # fmt: skip
def test_untrusted_status_url_refused_before_key_is_sent(bad, tmp_path, image, ledger):
    fake = FakeTransport(make_glb(True))
    fake.status_url = bad
    code, out = paid_fal(image, ledger, fake, tmp_path)
    assert code == 1 and [m for m, _ in fake.calls] == ["POST"]  # key never sent to the bad URL
    assert not ledger.exists() and not out.exists()


@pytest.mark.parametrize("bad", ["http://v3.fal.media/x.glb", "https://evil.example/x.glb"])
def test_untrusted_download_url_refused_before_spend(bad, tmp_path, image, ledger):
    fake = FakeTransport(make_glb(True))
    fake.glb_url = bad
    code, _ = paid_fal(image, ledger, fake, tmp_path)
    assert code == 1 and fake.downloads == [] and not ledger.exists()


def test_default_transport_refuses_non_https():
    with pytest.raises(ai.IntakeError):
        ai._urllib_request("GET", "file:///x", {}, None)
    with pytest.raises(ai.IntakeError):
        ai._urllib_download("http://x/y")


def test_no_bpy_import():
    assert "bpy" not in Path(ai.__file__).read_text().replace("``bpy``", "")


def test_within_line_budget():
    assert len(Path(ai.__file__).read_text().splitlines()) <= 400
