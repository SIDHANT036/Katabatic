import pandas as pd

from katabatic.experimental.models.copyfloor.models import CopyFloorModel


def test_copyfloor_returns_training_rows(tmp_path):
    df = pd.DataFrame({"a": [1, 2, 3, 4], "b": ["x", "y", "x", "y"], "y": [0, 1, 0, 1]})
    df.to_csv(tmp_path / "train_full.csv", index=False)
    out = tmp_path / "out"

    model = CopyFloorModel().train(str(tmp_path), synthetic_dir=str(out))
    synth = model.sample(10, seed=1)

    assert len(synth) == 10
    merged = synth.merge(df.drop_duplicates(), how="left", indicator=True)
    assert (merged["_merge"] == "both").all()
    assert (out / "x_synth.csv").exists()
    assert (out / "y_synth.csv").exists()
