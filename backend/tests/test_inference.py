"""Run from backend/:  python -m tests.test_inference   (needs weights at MODEL_WEIGHTS_PATH)"""
import numpy as np

from services import cloud_removal_inference as inf


def main():
    assert inf.MODEL_AVAILABLE, "weights not found"
    rng = np.random.default_rng(0)
    x = rng.random((15, 256, 256)).astype(np.float32) * 0.4
    prior = rng.random((13, 256, 256)).astype(np.float32) * 0.4
    x[:, :20, :20] = np.nan                                   # scene edge
    for p in (None, prior):
        pred, mode = inf.predict_reflectance(x, p)
        assert mode == "neural" and pred.shape == (13, 256, 256) and np.isfinite(pred).all()
        out = inf.run_cloud_removal(x, None, np.ones((256, 256), np.float32), p)
        assert out["cleaned_b64"] and out["reference_b64"] is None
    # the baseline must never read the displayed reference
    cloud = np.ones((256, 256), np.float32)
    assert np.allclose(inf._baseline_reconstruct(np.zeros_like(prior), prior, cloud), prior[[3, 2, 1]])
    print("ok, input channels:", inf._model_in_ch)


if __name__ == "__main__":
    main()
