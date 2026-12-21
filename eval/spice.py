import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from pycocoevalcap.spice import spice

from unified_model.config import METRIC_WEIGHTS


def score_spice(references, predictions):
    distribution = Path(spice.__file__).resolve().parent
    model_dir = METRIC_WEIGHTS / "stanford"
    jars = [distribution / "spice-1.0.jar", *sorted(model_dir.glob("*.jar"))]
    jars += sorted(p for p in (distribution / "lib").glob("*.jar") if not p.name.startswith("stanford-"))
    classpath = os.pathsep.join(str(p) for p in jars)
    samples = [
        {"image_id": idx, "test": predictions[idx][0], "refs": references[idx]} for idx in sorted(references)
    ]
    with TemporaryDirectory() as tmp:
        source = Path(tmp) / "captions.json"
        scores = Path(tmp) / "scores.json"
        source.write_text(json.dumps(samples))
        subprocess.run(
            [
                "java",
                "-Xmx8G",
                "-cp",
                classpath,
                "edu.anu.spice.SpiceScorer",
                str(source),
                "-out",
                str(scores),
                "-subset",
                "-silent",
            ],
            check=True,
        )
        return float(np.mean([row["scores"]["All"]["f"] for row in json.loads(scores.read_text())]))
