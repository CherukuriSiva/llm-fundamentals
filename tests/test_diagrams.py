"""The diagram generator runs, keeps the face-camera corner empty, and writes valid Excalidraw files."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIAGRAMS = ROOT / "diagrams"
SCENES = ["what_is_llm", "parameters_taxi", "positional_information", "attention_it_dog", "llm_workflow",
          "tokenization_embeddings", "neural_network", "self_attention", "transformer_architecture", "training_loop",
          "training_vs_inference", "autoregressive_generation"]


def test_generator_passes_face_camera_check() -> None:
    result = subprocess.run([sys.executable, str(DIAGRAMS / "generate_diagrams.py")], cwd=ROOT, capture_output=True,
                            text=True, timeout=300)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]


def test_every_scene_has_png_and_excalidraw() -> None:
    for name in SCENES:
        assert (DIAGRAMS / f"{name}.png").exists(), name
        assert (DIAGRAMS / "excalidraw" / f"{name}.excalidraw").exists(), name


def test_excalidraw_files_are_well_formed() -> None:
    required = {"id", "type", "x", "y", "width", "height", "strokeColor", "backgroundColor", "seed", "version",
                "versionNonce", "isDeleted", "groupIds", "angle", "opacity", "roughness", "strokeWidth"}
    for path in (DIAGRAMS / "excalidraw").glob("*.excalidraw"):
        data = json.loads(path.read_text())
        assert data["type"] == "excalidraw" and data["version"] == 2
        ids = {e["id"] for e in data["elements"]}
        assert len(ids) == len(data["elements"]), f"duplicate ids in {path.name}"
        for element in data["elements"]:
            assert required <= element.keys(), (path.name, element["type"], required - element.keys())
            if element["type"] == "text":
                assert element["text"] and element["fontSize"] > 0
                if element["containerId"]:
                    assert element["containerId"] in ids
            if element["type"] in ("arrow", "line"):
                assert element["points"][0] == [0, 0] and len(element["points"]) >= 2


def test_chart_video_frames_are_1920x1080() -> None:
    import matplotlib.image as mpimg

    frames = list((DIAGRAMS / "video").glob("*.png"))
    assert frames, "run the examples, then diagrams/generate_diagrams.py"
    for frame in frames:
        assert mpimg.imread(frame).shape[:2] == (1080, 1920), frame.name
