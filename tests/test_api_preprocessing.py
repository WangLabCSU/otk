import importlib
import io
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def api(tmp_path_factory):
    root = tmp_path_factory.mktemp("api")
    patch = pytest.MonkeyPatch()
    patch.setenv("DATABASE_URL", f"sqlite:///{root / 'api.db'}")
    patch.setenv("OTK_BASE_PATH", "")
    config = importlib.import_module("otk_api.api.config")
    for name in ("UPLOAD_DIR", "RESULTS_DIR"):
        path = root / name
        path.mkdir()
        patch.setattr(config, name, path)
    main = importlib.import_module("otk_api.api.main")
    patch.setattr(main.resource_manager, "get_available_models", lambda: {"test_model": root / "model.pkl"})
    patch.setattr(main.resource_manager, "get_best_model", lambda: ("test_model", root / "model.pkl"))
    patch.setattr(main.resource_manager, "select_device", lambda: ("cpu", None))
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
    health = client.get("/api/v1/health")
    assert health.status_code == 200
    assert health.json()["version"] == "1.1.0"
    assert client.get("/openapi.json").json()["info"]["version"] == "1.1.0"


@pytest.mark.parametrize("predict", [False, True])
@pytest.mark.parametrize("synchronous", [False, True])
def test_ascn_endpoints_and_job_download(api, ascn, monkeypatch, predict, synchronous):
    client, main = api
    directory, metadata = ascn
    predictor_module = importlib.import_module("otk.predict.predictor")
    from otk_preprocess.workflow import run_preprocessing_workflow

    calls = []

    class FakePredictor:
        def __init__(self, path, gpu):
            calls.append((path, gpu))

        def run(self, data, output_path):
            result = data[["sample", "gene_id", "segVal", "type"]].copy()
            result["prediction"] = 1
            result.to_csv(output_path, index=False)
            return result

    monkeypatch.setattr(predictor_module, "Predictor", FakePredictor)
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
        assert calls and calls[0][1] == -1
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

    def fake_prediction_job(job_id, input_path, output_dir, model_path, device_type, gpu_id):
        output = Path(output_dir) / "predictions.csv"
        output.write_text("sample,gene_id,prediction\nS1,G1,1\n")
        return {"success": True, "results_path": str(output), "stats": {}}

    monkeypatch.setattr(main, "run_prediction_job", fake_prediction_job)
    if synchronous:
        import otk_api.api.predictor_wrapper as wrapper
        monkeypatch.setattr(wrapper, "run_prediction_job", fake_prediction_job)
    endpoint = "/api/v1/predict-sync" if synchronous else "/api/v1/predict"
    response = client.post(endpoint, data={"model": "test_model"},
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
