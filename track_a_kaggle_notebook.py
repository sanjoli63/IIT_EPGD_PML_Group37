"""Shared notebook entry points for local and Kaggle Track A inference."""
from __future__ import annotations

from pathlib import Path

from track_a_chunk_inference import image_files, infer_chunk, merge_chunks
from track_a_detector import DEFAULT_DATA_ROOT


def default_paths() -> tuple[Path, Path, Path]:
    repo = Path(__file__).resolve().parent
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.is_dir():
        return (repo / "person_disjoint_svm_baseline" / "svm.joblib",
                kaggle_input / "e-pgd-pml-fall-2026-a" / "track_a_data" / "test",
                Path("/kaggle/working") / "track_a_chunks")
    return (repo / "person_disjoint_svm_baseline" / "svm.joblib",
            DEFAULT_DATA_ROOT / "test", repo / "track_a_chunks")


def run_chunk(model: Path, test_dir: Path, output_dir: Path, chunk_index: int,
              chunk_size: int = 1000, workers: int = 2,
              checkpoint_every: int = 100, stride: int = 80,
              pyramid: float = 1.25, *, classifier: Path,
              regressor: Path, top_k: int = 100) -> dict:
    if not model.is_file():
        raise FileNotFoundError(f"Trained model not found: {model}. Set MODEL_PATH in the notebook.")
    if not classifier.is_file():
        raise FileNotFoundError(f"Trained classifier not found: {classifier}. Set CLASSIFIER_PATH in the notebook.")
    if not regressor.is_file():
        raise FileNotFoundError(f"Trained regressor not found: {regressor}. Set REGRESSOR_PATH in the notebook.")
    if not test_dir.is_dir():
        raise FileNotFoundError(f"Test image directory not found: {test_dir}. Set TEST_DIR in the notebook.")
    output = output_dir / f"chunk_{chunk_index:04d}.csv"
    return infer_chunk(model, test_dir, output, chunk_index, chunk_size, checkpoint_every,
                       stride, pyramid, workers=workers, resume=True,
                       classifier_path=classifier, regressor_path=regressor, top_k=top_k)


def merge_submission(test_dir: Path, output_dir: Path, sample_submission: Path,
                     chunk_size: int = 1000) -> Path:
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    count = (len(image_files(test_dir)) + chunk_size - 1) // chunk_size
    chunks = [output_dir / f"chunk_{index:04d}.csv" for index in range(count)]
    return merge_chunks(chunks, test_dir, output_dir / "submission.csv", sample_submission)
