import importlib
import importlib.metadata
import io
import html
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def api(tmp_path_factory):
    root = tmp_path_factory.mktemp("api")
    patch = pytest.MonkeyPatch()
    patch.setenv("DATABASE_URL", f"sqlite:///{root / 'api.db'}")
    patch.setenv("OTK_BASE_PATH", "")
    patch.setenv("OTK_ASCN_DATA_ROOT", str(root.parent))
    config = importlib.import_module("otk_api.api.config")
    for name in ("UPLOAD_DIR", "RESULTS_DIR"):
        path = root / name
        path.mkdir()
        patch.setattr(config, name, path)
    main = importlib.import_module("otk_api.api.main")
    patch.setattr(main, "ASCN_DATA_ROOT", root.parent)
    patch.setattr(main.resource_manager, "get_available_models", lambda: {"test_model": root / "model.pkl"})
    patch.setattr(main.resource_manager, "get_best_model", lambda: ("test_model", root / "model.pkl"))
    patch.setattr(main.resource_manager, "select_device", lambda model_path=None: ("cpu", None))
    with TestClient(main.app) as client:
        yield client, main
    patch.undo()


@pytest.fixture
def ascn(tmp_path):
    pd.DataFrame({
        "sample": ["S1"], "chr": ["1"], "startpos": [65419],
        "endpos": [71585], "nMajor": [3], "nMinor": [1],
    }).to_csv(tmp_path / "batch_ascat_segments.csv", index=False)
    pd.DataFrame({"sample": ["S1"], "purity": [0.8], "ploidy": [2.2]}).to_csv(
        tmp_path / "batch_ascat_pp.csv", index=False
    )
    metadata = tmp_path / "metadata.csv"
    pd.DataFrame({"sample": ["S1"], "type": ["LUAD"]}).to_csv(metadata, index=False)
    return tmp_path, metadata


def wait_for_job(client, job_id):
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        response = client.get(f"/api/v1/jobs/{job_id}")
        assert response.status_code == 200
        if response.json()["status"] in ("completed", "failed"):
            return response.json()
        time.sleep(0.05)
    pytest.fail(f"Job {job_id} did not finish")


def test_api_version_in_health_and_openapi(api):
    client, _ = api
    import otk_api

    health = client.get("/api/v1/health")
    assert health.status_code == 200
    assert health.json()["version"] == otk_api.__version__
    assert client.get("/openapi.json").json()["info"]["version"] == otk_api.__version__


def test_license_page_reads_installed_package_license(api, monkeypatch, tmp_path):
    client, main = api
    license_text = (Path(__file__).resolve().parents[1] / "LICENSE").read_text()
    installed_license = tmp_path / "LICENSE"
    installed_license.write_text(license_text)
    monkeypatch.setattr(main, "__file__", str(Path(main.__file__).parent / "installed" / "main.py"))
    package = SimpleNamespace(files=[installed_license], locate_file=lambda path: path)
    monkeypatch.setattr(importlib.metadata, "distribution", lambda name: package)

    response = client.get("/web/license?lang=en")

    assert response.status_code == 200
    assert "Error loading license" not in response.text
    rendered = html.unescape(response.text)
    assert license_text in rendered


@pytest.mark.parametrize("predict", [False, True])
@pytest.mark.parametrize("synchronous", [False, True])
def test_ascn_endpoints_and_job_download(api, ascn, monkeypatch, predict, synchronous):
    client, main = api
    directory, metadata = ascn
    from otk_preprocess.workflow import run_preprocessing_workflow

    calls = []

    def fake_prediction_job(job_id, input_path, output_dir, model_path, device_type, gpu_id,
                            timeout=None, threshold=None):
        calls.append((model_path, device_type, gpu_id))
        data = pd.read_csv(input_path)
        result = data[["sample", "gene_id", "segVal", "type"]].copy()
        result["prediction"] = 1
        output_path = Path(output_dir) / "predictions.csv"
        result.to_csv(output_path, index=False)
        return {"success": True, "results_path": str(output_path), "stats": {}}

    monkeypatch.setattr(main, "run_prediction_job", fake_prediction_job)
    payload = {
        "input_path": str(directory), "gene_build": "hg38",
        "extra_info": str(metadata), "overlap": 0.5,
    }
    if predict:
        payload["model"] = "test_model"
    endpoint = "/api/v1/preprocess-predict" if predict else "/api/v1/preprocess"
    if synchronous:
        endpoint += "-sync"
    response = client.post(endpoint, json=payload)
    assert response.status_code == 200, response.text
    if synchronous:
        job_id = response.headers["x-job-id"]
        result = response.content
    else:
        job_id = response.json()["id"]
        result = None
    status = wait_for_job(client, job_id)
    assert status["status"] == "completed", status
    download = client.get(f"/api/v1/jobs/{job_id}/download")
    assert download.status_code == 200
    if result is not None:
        assert result == download.content
    actual = pd.read_csv(io.BytesIO(download.content))
    expected = run_preprocessing_workflow(directory, "hg38", metadata, 0.5)
    if predict:
        expected = expected[["sample", "gene_id", "segVal", "type"]].copy()
        expected["prediction"] = 1
        assert calls and calls[0][1:] == ("cpu", None)
        assert "predictions_" in download.headers["content-disposition"]
    else:
        assert not calls
        assert "preprocessed_" in download.headers["content-disposition"]
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False, atol=1e-10)
    assert directory.is_dir()


def test_request_validation_and_async_failure(api, ascn):
    client, _ = api
    directory, metadata = ascn
    assert client.post("/api/v1/preprocess", json={"input_path": str(metadata)}).status_code == 400
    assert client.post("/api/v1/preprocess", json={"input_path": str(directory), "overlap": 1.1}).status_code == 422
    assert client.post("/api/v1/preprocess", json={"input_path": str(directory), "gene_build": "mm10"}).status_code == 422
    assert client.post("/api/v1/preprocess-predict", json={"input_path": str(directory), "model": "missing"}).status_code == 400
    (directory / "batch_ascat_pp.csv").unlink()
    response = client.post("/api/v1/preprocess", json={"input_path": str(directory)})
    assert response.status_code == 200
    job = wait_for_job(client, response.json()["id"])
    assert job["status"] == "failed"
    assert job["message"]
    assert client.get(f"/api/v1/jobs/{job['id']}/download").status_code == 400
    sync = client.post("/api/v1/preprocess-sync", json={"input_path": str(directory)})
    assert sync.status_code == 400
    assert client.get(f"/api/v1/jobs/{sync.headers['x-job-id']}").json()["status"] == "failed"


def test_ascn_paths_are_limited_to_configured_data_root(api, ascn, monkeypatch):
    client, main = api
    directory, metadata = ascn
    monkeypatch.setattr(main, "ASCN_DATA_ROOT", directory)

    outside = directory.parent / "outside.csv"
    outside.write_text("sample,gender\nS1,XY\n")
    response = client.post("/api/v1/preprocess", json={
        "input_path": str(directory), "extra_info": str(outside),
    })
    assert response.status_code == 403
    response = client.post("/api/v1/preprocess", json={"input_path": str(outside.parent)})
    assert response.status_code == 403


@pytest.mark.parametrize("linked_name", ["batch_ascat_segments.csv", "batch_ascat_pp.csv"])
def test_ascn_symlinks_cannot_escape_data_root(api, ascn, linked_name):
    client, _ = api
    directory, _ = ascn
    with tempfile.TemporaryDirectory() as outside:
        outside_path = Path(outside)
        for name in ("batch_ascat_segments.csv", "batch_ascat_pp.csv"):
            (outside_path / name).write_bytes((directory / name).read_bytes())
        (directory / linked_name).unlink()
        (directory / linked_name).symlink_to(outside_path / linked_name)

        response = client.post("/api/v1/preprocess-sync", json={"input_path": str(directory)})

        assert response.status_code == 403
        assert "symbolic link" in response.json()["detail"]


def test_real_csv_worker_input_error_returns_400(api, ascn, monkeypatch):
    client, main = api
    model_file = Path(__file__).resolve().parents[1] / "otk_api/models/xgb_new/best_model.pkl"
    monkeypatch.setattr(main.resource_manager, "get_available_models", lambda: {"xgb_new": model_file})
    monkeypatch.setenv("OTK_MODELS_DIR", str(model_file.parent.parent))

    response = client.post(
        "/api/v1/predict-sync",
        data={"model": "xgb_new"},
        files={"file": ("input.csv", "sample,gene_id,segVal\nS1,G1,3\n", "text/csv")},
    )

    assert response.status_code == 400, response.text
    assert "measured biological features" in response.json()["detail"]


def test_sync_prediction_timeout_returns_504(api, monkeypatch):
    client, main = api
    timeouts = []

    def timed_out_job(**kwargs):
        timeouts.append(kwargs["timeout"])
        return {"success": False, "error_type": "TimeoutError", "error": "timed out"}

    monkeypatch.setattr(main, "run_prediction_job", timed_out_job)
    import otk_api.api.predictor_wrapper as wrapper
    monkeypatch.setattr(wrapper, "run_prediction_job", timed_out_job)
    response = client.post(
        "/api/v1/predict-sync",
        data={"model": "test_model", "timeout": "1"},
        files={"file": ("input.csv", "sample,gene_id,segVal\nS1,G1,3\n", "text/csv")},
    )

    assert response.status_code == 504
    assert timeouts == [1]


def test_slow_sync_prediction_does_not_block_health(api, monkeypatch):
    client, main = api
    release = threading.Event()
    started = threading.Event()

    def slow_job(**kwargs):
        started.set()
        release.wait(timeout=5)
        raise AssertionError("health check did not run while prediction was blocked")

    monkeypatch.setattr(main, "run_prediction_job", slow_job)
    import otk_api.api.predictor_wrapper as wrapper
    monkeypatch.setattr(wrapper, "run_prediction_job", slow_job)
    payload = (
        "sample,gene_id,segVal\nS1,G1,3\n",
        {"model": "test_model"},
    )
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(client.post, "/api/v1/predict-sync", data=payload[1],
                                 files={"file": ("input.csv", payload[0], "text/csv")})
        try:
            assert started.wait(timeout=2)
            health = client.get("/api/v1/health")
            assert health.status_code == 200
        finally:
            release.set()
        response = future.result(timeout=5)
    assert response.status_code == 500


def test_upload_filename_cannot_escape_upload_directory(api, monkeypatch):
    client, main = api
    monkeypatch.setattr(main, "run_prediction_job", lambda **kwargs: {
        "success": True, "results_path": str(Path(kwargs["output_dir"]) / "predictions.csv"),
    })
    import otk_api.api.predictor_wrapper as wrapper
    monkeypatch.setattr(wrapper, "run_prediction_job", lambda **kwargs: {
        "success": True, "results_path": str(Path(kwargs["output_dir"]) / "predictions.csv"),
    })
    response = client.post(
        "/api/v1/predict",
        files={"file": ("../escaped.csv", "sample,gene_id,segVal\nS1,G1,3\n", "text/csv")},
    )
    assert response.status_code == 200
    job_id = response.json()["id"]
    stored = list(main.UPLOAD_DIR.glob(f"{job_id}_*"))
    assert len(stored) == 1
    assert stored[0].name == f"{job_id}_escaped.csv"
    assert stored[0].parent == main.UPLOAD_DIR


def test_upload_size_limit_is_enforced_while_streaming(api, monkeypatch):
    client, main = api
    monkeypatch.setattr(main, "MAX_FILE_SIZE", 16)
    existing = set(main.UPLOAD_DIR.iterdir())
    response = client.post(
        "/api/v1/predict",
        files={"file": ("input.csv", "sample,gene_id,segVal\nS1,G1,3\n", "text/csv")},
    )
    assert response.status_code == 400
    assert "File size exceeds limit" in response.json()["detail"]
    assert set(main.UPLOAD_DIR.iterdir()) == existing


def test_ascn_prediction_input_errors_return_client_error(api, ascn, monkeypatch):
    client, main = api
    directory, metadata = ascn

    def failed_prediction_job(**kwargs):
        return {
            "success": False,
            "error_type": "ValueError",
            "error": "Prediction requires measured biological features",
        }

    monkeypatch.setattr(main, "run_prediction_job", failed_prediction_job)
    response = client.post("/api/v1/preprocess-predict-sync", json={
        "input_path": str(directory),
        "model": "test_model",
        "extra_info": str(metadata),
    })
    assert response.status_code == 400
    assert "measured biological features" in response.json()["detail"]
    job = client.get(f"/api/v1/jobs/{response.headers['x-job-id']}").json()
    assert job["status"] == "failed"


def test_ascn_prediction_timeout_returns_504(api, ascn, monkeypatch):
    client, main = api
    directory, metadata = ascn

    def timed_out_job(**kwargs):
        assert kwargs["timeout"] == 1
        return {"success": False, "error_type": "TimeoutError", "error": "timed out"}

    monkeypatch.setattr(main, "run_prediction_job", timed_out_job)
    response = client.post("/api/v1/preprocess-predict-sync", json={
        "input_path": str(directory), "model": "test_model", "timeout": 1,
    })
    assert response.status_code == 504, response.text
    assert client.get(f"/api/v1/jobs/{response.headers['x-job-id']}").json()["status"] == "failed"


def test_real_model_matches_preprocessing_prediction_entrypoint(api, ascn, monkeypatch):
    client, main = api
    directory, metadata = ascn
    model_dir = Path(__file__).resolve().parents[1] / "otk_api" / "models"
    model_file = model_dir / "xgb_new" / "best_model.pkl"
    monkeypatch.setattr(main.resource_manager, "get_available_models", lambda: {"xgb_new": model_file})
    monkeypatch.setenv("OTK_MODELS_DIR", str(model_dir))
    from otk.preprocessing import predict_input

    expected = predict_input(directory, model="xgb_new", gene_build="hg38",
                             extra_info=metadata, overlap=0.5)
    response = client.post("/api/v1/preprocess-predict-sync", json={
        "input_path": str(directory), "model": "xgb_new", "extra_info": str(metadata),
        "gene_build": "hg38", "overlap": 0.5,
    })
    assert response.status_code == 200, response.text
    actual = pd.read_csv(io.BytesIO(response.content))
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False, atol=1e-10)


def test_cli_runs_preprocessing_through_real_xgb_model(ascn, monkeypatch, tmp_path):
    from click.testing import CliRunner

    from otk.cli import cli
    from otk.preprocessing import predict_input

    directory, metadata = ascn
    model_dir = Path(__file__).resolve().parents[1] / "otk_api" / "models"
    monkeypatch.setenv("OTK_MODELS_DIR", str(model_dir))
    expected = predict_input(
        directory,
        model="xgb_new",
        gene_build="hg38",
        extra_info=metadata,
        overlap=0.5,
    )
    output = tmp_path / "predictions.csv"
    result = CliRunner().invoke(cli, [
        "predict",
        "--input", str(directory),
        "--output", str(output),
        "--model", "xgb_new",
        "--gene-build", "hg38",
        "--extra-info", str(metadata),
        "--overlap", "0.5",
    ])
    assert result.exit_code == 0, result.output
    actual = pd.read_csv(output)
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False, atol=1e-10)


def test_cleanup_preserves_source_directory_and_metadata(api, ascn):
    client, main = api
    directory, metadata = ascn
    response = client.post("/api/v1/preprocess-sync", json={
        "input_path": str(directory), "extra_info": str(metadata),
    })
    assert response.status_code == 200
    job_id = response.headers["x-job-id"]
    db = main.models.SessionLocal()
    try:
        job = db.query(main.Job).filter(main.Job.id == job_id).one()
        job.created_at = datetime.utcnow() - timedelta(days=4)
        db.commit()
    finally:
        db.close()
    cleanup = importlib.import_module("otk_api.api.cleanup")
    cleanup.cleanup_old_jobs()
    assert directory.is_dir()
    assert metadata.is_file()
    assert (directory / "batch_ascat_segments.csv").is_file()
    assert client.get(f"/api/v1/jobs/{job_id}").json()["status"] == "cleaned"
    assert client.get(f"/api/v1/jobs/{job_id}/download").status_code == 400


@pytest.mark.parametrize("synchronous", [False, True])
def test_existing_prediction_endpoints_still_accept_csv(api, monkeypatch, synchronous):
    client, main = api

    def fake_prediction_job(job_id, input_path, output_dir, model_path, device_type, gpu_id,
                            timeout=None, threshold=None):
        assert threshold == 0.25
        output = Path(output_dir) / "predictions.csv"
        output.write_text("sample,gene_id,prediction\nS1,G1,1\n")
        return {"success": True, "results_path": str(output), "stats": {}}

    monkeypatch.setattr(main, "run_prediction_job", fake_prediction_job)
    if synchronous:
        import otk_api.api.predictor_wrapper as wrapper
        monkeypatch.setattr(wrapper, "run_prediction_job", fake_prediction_job)
    endpoint = "/api/v1/predict-sync" if synchronous else "/api/v1/predict"
    response = client.post(endpoint, data={"model": "test_model", "threshold": "0.25"},
                           files={"file": ("input.csv", "sample,gene_id,segVal\nS1,G1,3\n", "text/csv")})
    assert response.status_code == 200, response.text
    if synchronous:
        assert b"S1,G1,1" in response.content
    else:
        job_id = response.json()["id"]
        assert wait_for_job(client, job_id)["status"] == "completed"
        download = client.get(f"/api/v1/jobs/{job_id}/download")
        assert b"S1,G1,1" in download.content
        assert "predictions_" in download.headers["content-disposition"]


def test_sync_prediction_uses_same_default_fallback_as_async(api, monkeypatch):
    client, main = api
    selected = []

    def fake_prediction_job(job_id, input_path, output_dir, model_path, device_type, gpu_id,
                            timeout=None, threshold=None):
        selected.append(Path(model_path).name)
        output = Path(output_dir) / "predictions.csv"
        output.write_text("sample,gene_id,prediction\nS1,G1,1\n")
        return {"success": True, "results_path": str(output), "stats": {}}

    monkeypatch.setattr(main, "run_prediction_job", fake_prediction_job)
    import otk_api.api.predictor_wrapper as wrapper
    monkeypatch.setattr(wrapper, "run_prediction_job", fake_prediction_job)
    monkeypatch.setattr(main.resource_manager, "get_selected_model", lambda: "missing_default")
    monkeypatch.setattr(
        main.resource_manager,
        "get_best_model",
        lambda: ("fallback", Path("/models/fallback/best_model.pkl")),
    )

    response = client.post(
        "/api/v1/predict-sync",
        files={"file": ("input.csv", "sample,gene_id,segVal\nS1,G1,3\n", "text/csv")},
    )

    assert response.status_code == 200, response.text
    assert selected == ["best_model.pkl"]


@pytest.mark.parametrize("endpoint", ["/api/v1/predict", "/api/v1/predict-sync"])
@pytest.mark.parametrize("threshold", ["-0.1", "1.1", "nan", "inf"])
def test_csv_prediction_rejects_invalid_threshold(api, endpoint, threshold):
    client, _ = api

    response = client.post(
        endpoint,
        data={"model": "test_model", "threshold": threshold},
        files={"file": ("input.csv", "sample,gene_id,segVal\nS1,G1,3\n", "text/csv")},
    )

    assert response.status_code == 422, response.text


def test_ascn_prediction_forwards_threshold(api, ascn, monkeypatch):
    client, main = api
    directory, metadata = ascn
    thresholds = []

    def fake_prediction_job(**kwargs):
        thresholds.append(kwargs["threshold"])
        output = Path(kwargs["output_dir"]) / "predictions.csv"
        pd.read_csv(Path(kwargs["input_path"]))[["sample", "gene_id"]].assign(
            prediction=1
        ).to_csv(output, index=False)
        return {"success": True, "results_path": str(output), "stats": {}}

    monkeypatch.setattr(main, "run_prediction_job", fake_prediction_job)
    response = client.post("/api/v1/preprocess-predict-sync", json={
        "input_path": str(directory), "extra_info": str(metadata),
        "model": "test_model", "threshold": 0.25,
    })

    assert response.status_code == 200, response.text
    assert thresholds == [0.25]


@pytest.mark.parametrize("threshold", [-0.1, 1.1])
def test_ascn_prediction_rejects_invalid_threshold(api, ascn, threshold):
    client, _ = api
    directory, _ = ascn

    response = client.post("/api/v1/preprocess-predict-sync", json={
        "input_path": str(directory), "model": "test_model", "threshold": threshold,
    })

    assert response.status_code == 422, response.text
