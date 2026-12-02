from __future__ import annotations

import os
import pickle
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from katabatic.models.base_model import Model

if TYPE_CHECKING:
    from katabatic.artifacts.base import ArtifactStore
    from katabatic.artifacts.refs import ModelRef


class CopyFloorModel(Model):
    """
    Privacy-floor baseline: the "synthetic" rows are copies of the training rows.

    Utility and fidelity look near-perfect while privacy is the worst possible
    (distance to closest record is 0), so it marks the extreme any real
    generator should stay away from.
    """

    ARTIFACT_STATE_FILES = ("copyfloor_state.pkl",)

    def __init__(self, random_state: int = 42):
        super().__init__()
        self.check_dependencies()
        self.random_state = random_state
        self.train_df: pd.DataFrame | None = None
        self._rng = np.random.default_rng(random_state)

    @classmethod
    def get_required_dependencies(cls) -> list[str]:
        return ["numpy", "pandas"]

    def train(
        self,
        data_dir: str,
        *args,
        synthetic_dir: str | None = None,
        artifact_state_dir: str | None = None,
        **kwargs,
    ) -> CopyFloorModel:
        train_full = os.path.join(data_dir, "train_full.csv")
        x_path = os.path.join(data_dir, "x_train.csv")
        y_path = os.path.join(data_dir, "y_train.csv")

        if os.path.exists(train_full):
            df = pd.read_csv(train_full)
        else:
            if not (os.path.exists(x_path) and os.path.exists(y_path)):
                raise FileNotFoundError(
                    f"Could not find training data in {data_dir}. "
                    "Expected train_full.csv or x_train.csv/y_train.csv."
                )
            X = pd.read_csv(x_path)
            y = pd.read_csv(y_path)
            if y.shape[1] != 1:
                raise ValueError(
                    "y_train.csv must have exactly one column (the target)."
                )
            df = pd.concat([X, y], axis=1)

        if df.empty:
            raise ValueError("Cannot train CopyFloorModel on an empty dataset.")

        self.train_df = df.reset_index(drop=True)
        self.is_fitted = True

        synth_dir = synthetic_dir
        if not synth_dir:
            dataset_name = os.path.basename(os.path.normpath(data_dir)) or "dataset"
            synth_dir = os.path.join("synthetic", dataset_name, "copyfloor")
        os.makedirs(synth_dir, exist_ok=True)

        target_col = df.columns[-1]
        df_s = self.sample(n_samples=len(df))
        df_s[df.columns[:-1]].to_csv(
            os.path.join(synth_dir, "x_synth.csv"), index=False
        )
        df_s[[target_col]].to_csv(
            os.path.join(synth_dir, "y_synth.csv"), index=False, header=True
        )

        print(f"[CopyFloor] Synthetic data saved to: {synth_dir}")
        self._maybe_save_artifact_state(artifact_state_dir)
        return self

    def sample(
        self, n_samples: int | None = None, *args, seed: int | None = None, **kwargs
    ) -> pd.DataFrame:
        if not self.is_fitted or self.train_df is None:
            raise RuntimeError("Call train() before sample().")

        rng = np.random.default_rng(seed) if seed is not None else self._rng
        n = len(self.train_df) if n_samples is None else int(n_samples)
        if n <= 0:
            raise ValueError("n_samples must be greater than 0.")

        idx = rng.choice(len(self.train_df), size=n, replace=n > len(self.train_df))
        return self.train_df.iloc[idx].reset_index(drop=True)

    def _save_artifact_state(self, artifact_state_dir: str) -> None:
        os.makedirs(artifact_state_dir, exist_ok=True)
        state = {"random_state": self.random_state, "train_df": self.train_df}
        with open(
            os.path.join(artifact_state_dir, self.ARTIFACT_STATE_FILES[0]), "wb"
        ) as f:
            pickle.dump(state, f)

    @classmethod
    def load_from_ref(cls, store: ArtifactStore, ref: ModelRef) -> CopyFloorModel:
        state_path = cls._require_state_file(store, ref)
        with open(state_path, "rb") as f:
            state = pickle.load(f)  # nosec B301: loading our own saved model artifact
        instance = cls(random_state=state["random_state"])
        instance.train_df = state["train_df"]
        instance.is_fitted = True
        return instance
