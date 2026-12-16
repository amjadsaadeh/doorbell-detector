"""Refuse to train anything but the model the `champion` alias names.

Used by `ops/agx/pipeline.sh champion`. A champion-only run is a plain
`dvc repro`, which trains whatever params.yaml says, so this checks first that
params.yaml still describes the champion's model. The dataset may differ; the
features, head and hyperparameters may not.
"""

import subprocess
import sys

import mlflow
import yaml

from tracking import CHAMPION_ALIAS, REGISTERED_MODEL_NAME


def model_definition(params: dict) -> dict:
    """The part of params.yaml that says which model gets trained."""
    head = params["training"]["head"]
    features = dict(params["feature_extraction"])
    # Where the arrays are cached, not what they are.
    features.pop("features_dir", None)
    return {
        "training.head": head,
        **{f"feature_extraction.{k}": v for k, v in features.items()},
        **{f"model.{head}.{k}": v for k, v in params["model"][head].items()},
    }


def differences(champion: dict, current: dict) -> list[str]:
    old, new = model_definition(champion), model_definition(current)
    return [
        f"{key}: champion={old.get(key)!r} current={new.get(key)!r}"
        for key in sorted(old.keys() | new.keys())
        if old.get(key) != new.get(key)
    ]


def main() -> None:
    client = mlflow.MlflowClient()
    version = client.get_model_version_by_alias(REGISTERED_MODEL_NAME, CHAMPION_ALIAS)
    tags = client.get_run(version.run_id).data.tags
    # An experiment's overrides are not in its commit, so params.yaml at that
    # commit would describe a different model than the one registered.
    if tags.get("dvc_exp") != "workspace" or tags.get("dirty") != "false":
        sys.exit(
            f"champion v{version.version} comes from an experiment or a dirty tree; "
            "commit its params and retrain it with a full run first"
        )
    commit = tags["mlflow.source.git.commit"]
    champion = yaml.safe_load(
        subprocess.check_output(["git", "show", f"{commit}:params.yaml"], text=True)
    )
    with open("params.yaml") as f:
        current = yaml.safe_load(f)
    diff = differences(champion, current)
    if diff:
        sys.exit(
            f"params.yaml does not describe champion v{version.version} ({commit[:7]}):\n  "
            + "\n  ".join(diff)
        )
    print(
        f"champion v{version.version} ({commit[:7]}): "
        f"{current['training']['head']}-{current['feature_extraction']['type']}"
    )


if __name__ == "__main__":
    main()
