"""Local model registry for storing and managing model versions."""

from __future__ import annotations

import json
import math
import re
import tempfile
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib

VALID_STATUSES = {"candidate", "active", "retired"}


@dataclass
class RegisteredModel:
    model_id: str
    version: int
    model_type: str
    artifact_path: str
    metrics: dict[str, float]
    preprocessing_state: dict[str, Any]
    metadata: dict[str, Any]
    status: str
    created_at: str


class ModelRegistry:
    """Stores trained models, metadata and preprocessing state locally."""

    def __init__(self, registry_path: str | Path = "artifacts/model_registry"):
        self.registry_path = Path(registry_path)
        self.registry_path.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _validate_model_id(model_id: str) -> str:
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("model_id must be a non-empty string.")

        model_id = model_id.strip()

        if not re.fullmatch(r"[A-Za-z0-9_-]+", model_id):
            raise ValueError(
                "model_id may contain only letters, numbers, hyphens and underscores."
            )

        return model_id

    @staticmethod
    def _validate_status(status: str) -> str:
        if status not in VALID_STATUSES:
            raise ValueError(
                f"Invalid status '{status}'. Choose from: {sorted(VALID_STATUSES)}"
            )
        return status

    @staticmethod
    def _validate_json_data(data: dict, field_name: str) -> None:
        if not isinstance(data, dict):
            raise TypeError(f"{field_name} must be a dictionary.")

        try:
            json.dumps(data, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{field_name} must contain JSON-serializable values."
            ) from exc

    @staticmethod
    def _validate_metrics(metrics: dict[str, float]) -> dict[str, float]:
        if not isinstance(metrics, dict):
            raise TypeError("metrics must be a dictionary.")

        validated = {}

        for name, value in metrics.items():
            if not isinstance(name, str) or not name.strip():
                raise TypeError("Metric names must be non-empty strings.")

            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"Metric '{name}' must be numeric.")
            if not math.isfinite(value):
                raise ValueError(f"Metric '{name}' must be finite.")

            validated[name] = float(value)

        return validated

    def _model_directory(self, model_id: str) -> Path:
        return self.registry_path / model_id

    def _version_directory(self, model_id: str, version: int) -> Path:
        return self._model_directory(model_id) / f"v{version}"

    def _get_next_version(self, model_id: str) -> int:
        model_directory = self._model_directory(model_id)

        if not model_directory.exists():
            return 1

        versions = []

        for path in model_directory.iterdir():
            if path.is_dir() and re.fullmatch(r"v\d+", path.name):
                versions.append(int(path.name[1:]))

        return max(versions, default=0) + 1

    def register_model(
        self,
        model: Any,
        model_type: str,
        model_id: str,
        metrics: dict[str, float],
        preprocessing_state: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        status: str = "candidate",
    ) -> RegisteredModel:
        """Register a trained model as a new version."""

        model_id = self._validate_model_id(model_id)

        if model is None or not callable(getattr(model, "predict", None)):
            raise ValueError("A trained model with a predict() method is required.")

        if not isinstance(model_type, str) or not model_type.strip():
            raise ValueError("model_type must be a non-empty string.")

        status = self._validate_status(status)

        preprocessing_state = preprocessing_state or {}
        metadata = metadata or {}

        self._validate_json_data(preprocessing_state, "preprocessing_state")
        self._validate_json_data(metadata, "metadata")
        metrics = self._validate_metrics(metrics)

        model_directory = self._model_directory(model_id)
        model_directory.mkdir(parents=True, exist_ok=True)

        version = self._get_next_version(model_id)
        version_directory = self._version_directory(model_id, version)
        version_directory.mkdir(parents=True, exist_ok=False)

        artifact_path = version_directory / "model.joblib"
        metadata_path = version_directory / "metadata.json"

        try:
            # Save the model artifact.
            with tempfile.NamedTemporaryFile(
                dir=version_directory,
                suffix=".tmp",
                delete=False,
            ) as temp_file:
                temp_artifact = Path(temp_file.name)

            try:
                joblib.dump(model, temp_artifact)
                temp_artifact.replace(artifact_path)
            finally:
                temp_artifact.unlink(missing_ok=True)

            registered = RegisteredModel(
                model_id=model_id,
                version=version,
                model_type=model_type.strip(),
                artifact_path=str(artifact_path.resolve()),
                metrics=metrics,
                preprocessing_state=preprocessing_state,
                metadata=metadata,
                status=status,
                created_at=datetime.now(UTC).isoformat(),
            )

            # Save metadata as JSON.
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=version_directory,
                suffix=".tmp",
                delete=False,
            ) as temp_file:
                json.dump(asdict(registered), temp_file, indent=4, allow_nan=False)
                temp_metadata = Path(temp_file.name)

            try:
                temp_metadata.replace(metadata_path)
            finally:
                temp_metadata.unlink(missing_ok=True)

            return registered

        except Exception:
            # Do not leave an incomplete version behind.
            import shutil

            shutil.rmtree(version_directory, ignore_errors=True)
            raise

    def get_model(self, model_id: str, version: int) -> Any:
        """Load a registered model artifact."""

        model_id = self._validate_model_id(model_id)

        if isinstance(version, bool) or not isinstance(version, int) or version < 1:
            raise ValueError("version must be a positive integer.")

        version_directory = self._version_directory(model_id, version)
        artifact_path = version_directory / "model.joblib"

        if not artifact_path.is_file():
            raise FileNotFoundError(
                f"Model '{model_id}' version {version} was not found."
            )

        # Only load artifacts from a trusted registry.
        return joblib.load(artifact_path)

    def get_metadata(self, model_id: str, version: int) -> RegisteredModel:
        """Retrieve metadata for a registered model version."""

        model_id = self._validate_model_id(model_id)
        version_directory = self._version_directory(model_id, version)
        metadata_path = version_directory / "metadata.json"

        if not metadata_path.is_file():
            raise FileNotFoundError(
                f"Metadata for '{model_id}' version {version} was not found."
            )

        with metadata_path.open("r", encoding="utf-8") as file:
            data = json.load(file)

        return RegisteredModel(**data)

    def list_models(self, model_id: str | None = None) -> list[RegisteredModel]:
        """List all registered models, optionally filtered by model ID."""

        if model_id is not None:
            model_id = self._validate_model_id(model_id)
            model_directories = [self._model_directory(model_id)]
        else:
            model_directories = [
                path for path in self.registry_path.iterdir() if path.is_dir()
            ]

        registered_models = []

        for directory in model_directories:
            if not directory.is_dir():
                continue

            for version_directory in directory.iterdir():
                if not re.fullmatch(r"v\d+", version_directory.name):
                    continue

                metadata_path = version_directory / "metadata.json"

                if metadata_path.is_file():
                    with metadata_path.open("r", encoding="utf-8") as file:
                        data = json.load(file)

                    registered_models.append(RegisteredModel(**data))

        return sorted(
            registered_models,
            key=lambda item: (item.model_id, item.version),
        )

    def update_status(
        self,
        model_id: str,
        version: int,
        status: str,
    ) -> RegisteredModel:
        """Update a model version's lifecycle status."""

        model_id = self._validate_model_id(model_id)
        status = self._validate_status(status)

        registered = self.get_metadata(model_id, version)

        # Only one version of a model can be active at a time.
        if status == "active":
            for existing in self.list_models(model_id):
                if existing.status == "active" and existing.version != version:
                    self.update_status(
                        model_id,
                        existing.version,
                        "retired",
                    )

        registered.status = status

        metadata_path = self._version_directory(model_id, version) / "metadata.json"

        with metadata_path.open("w", encoding="utf-8") as file:
            json.dump(asdict(registered), file, indent=4, allow_nan=False)

        return registered
