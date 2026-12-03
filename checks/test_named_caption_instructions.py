"""Named instructions are data, not a second captioning pipeline (WI-747)."""
import json

import pytest

from fizgig.web import captions
from fizgig.krea2.caption_text import CAPTION_TASKS, recaption_instruction


def save(prefs, name, text, target="", **extra):
    changes, reply = captions.change_instruction_preset(
        prefs, {"action": "save_preset", "name": name, "text": text,
                "exhaustive_override": target, **extra})
    return {**prefs, **changes}, reply


def test_saved_copy_restart_update_and_builtin_restore():
    prefs = {"caption_qwen_instructions": {"exhaustive": "my edited original", "custom": "mine"}}
    text = "Describe the scar.\n\nUse {concept}. Café."
    prefs, reply = save(prefs, "Scar", text, "object_exhaustive")
    assert reply == {"ok": True, "key": "saved:Scar"}
    prefs, _ = save(prefs, "Copy", text, "object_exhaustive")
    prefs = json.loads(json.dumps(prefs))
    tasks = {t["key"]: t for t in captions.options(prefs, "")["instruction_tasks"]}
    assert tasks["saved:Scar"]["instruction"] == text
    assert tasks["saved:Copy"]["exhaustive_override"] == "object_exhaustive"
    assert tasks["exhaustive"]["instruction"] == "my edited original"
    changes, _ = captions.change_instruction_preset(
        prefs, {"action": "update_preset", "name": "Scar", "text": "new", "exhaustive_override": ""})
    assert changes["caption_instruction_presets"]["Copy"]["instruction"] == text
    assert changes["caption_instruction_presets"]["Scar"]["instruction"] == "new"
    assert captions.instruction_override(prefs, "exhaustive", "") == {"custom": "mine"}
    assert prefs["caption_qwen_instructions"]["exhaustive"] == "my edited original"


def test_override_is_direct_and_local_and_none_preserves_existing():
    prefs = {"caption_qwen_instructions": {"exhaustive": "original edit", "object_exhaustive": "edited object"}}
    prefs, _ = save(prefs, "Target", "Every detail of {concept}", "object_exhaustive")
    prefs, _ = save(prefs, "Active", "Main prompt", "saved:Target")
    prefs, _ = save(prefs, "Default", "Other main prompt")
    effective = captions.recaption_overrides(prefs, "saved:Active")
    assert recaption_instruction("exhaustive", effective, "scar")[1] == "Every detail of scar"
    assert recaption_instruction("object_exhaustive", effective)[1] == "edited object"
    assert recaption_instruction("training", effective)[1] == CAPTION_TASKS["training"][1]
    assert captions.recaption_overrides(prefs, "saved:Default") == prefs["caption_qwen_instructions"]
    assert captions.recaption_overrides(prefs, "Exhaustive detail (person or character)") == prefs["caption_qwen_instructions"]
    assert prefs["caption_qwen_instructions"]["exhaustive"] == "original edit"


def test_replace_and_reference_removal_are_explicit():
    prefs, _ = save({}, "Target", "original")
    prefs, _ = save(prefs, "Uses target", "main", "saved:Target")
    before = json.dumps(prefs)
    new, reply = save(prefs, "target", "replacement")
    assert reply == {"exists": True} and json.dumps(new) == before
    new, reply = save(prefs, "target", "replacement", overwrite=True)
    assert reply["key"] == "saved:Target"
    assert captions.recaption_overrides(new, "saved:Uses target")["exhaustive"] == "replacement"
    changes, reply = captions.change_instruction_preset(new, {"action": "delete_preset", "name": "Target"})
    assert not changes and reply == {"references": ["Uses target"]}
    changes, reply = captions.change_instruction_preset(
        new, {"action": "delete_preset", "name": "Target", "clear_references": True})
    assert reply["ok"]
    assert changes["caption_instruction_presets"] == {
        "Uses target": {"instruction": "main", "exhaustive_override": ""}}


@pytest.mark.parametrize("name,text,target", [
    ("", "text", ""), ("Custom", "text", ""), ("name", " ", ""),
    ("name", "text", "saved:missing"), ("name", "text", "saved:name"),
    ("name\ninvalid", "text", ""), ("saved:name", "text", "")])
def test_invalid_presets_are_rejected(name, text, target):
    with pytest.raises(ValueError):
        save({}, name, text, target)


def test_deleted_selection_is_not_silently_substituted():
    with pytest.raises(ValueError, match="no longer exists"):
        captions.recaption_overrides({}, "saved:Missing")


def test_override_reaches_existing_trainer_command(tmp_path):
    import sys
    from fizgig.families import form, launch
    from fizgig.families.registry import get
    desc, models = get("zimage"), {}
    for mf in desc.model_files:
        f = tmp_path / f"{mf.pref_key}.safetensors"
        f.write_bytes(b"0")
        models[mf.pref_key] = str(f)
    cap = tmp_path / "qwen3vl.safetensors"
    cap.write_bytes(b"0")
    prefs, _ = save({}, "Detailed scar", "Details of {concept}")
    prefs, _ = save(prefs, "Scar", "Main", "saved:Detailed scar")
    v = {**form.DEFAULTS, "LORA_NAME": "t", "LORA_OUTPUT_DIR": str(tmp_path / "out"),
         "DATASET_CONFIG": str(tmp_path / "d.toml"), "KREA2_AUTO_RECAPTION": True}
    def command(values):
        inp = form.inputs(desc, values, models=models, python=sys.executable, repo_dir=str(tmp_path),
                          image_folder="", cache_root=str(tmp_path / "c"), samples_dir=str(tmp_path / "s"),
                          captioner=str(cap), caption_overrides=captions.recaption_overrides(prefs, "saved:Scar"),
                          caption_concept="scar")
        return next(s.cmd for s in launch.plan(desc, inp).stages if s.name == "Training")
    cmd = command(v)
    assert cmd[cmd.index("--recaption_instruction_detailed") + 1] == "Details of scar"
    assert cmd[cmd.index("--recaption_instruction") + 1] == CAPTION_TASKS["training"][1]
    cmd = command({**v, "RECAPTION_SECOND": CAPTION_TASKS["object_exhaustive"][0]})
    assert cmd[cmd.index("--recaption_instruction_detailed") + 1] == CAPTION_TASKS["object_exhaustive"][1]


def test_capture_selection_is_opt_in_and_keeps_concept():
    assert captions.recaption_selection({"task": "Training caption (person or character)", "concept": "x"}) == {"task": ""}
    assert captions.recaption_selection({"task": "saved:Scar", "concept": "scar"}) == {"task": "saved:Scar", "concept": "scar"}
    assert captions.recaption_selection(None) == {"task": ""}


def test_server_plan_uses_submitted_selection_not_global_state(tmp_path, monkeypatch):
    """Exercise the actual server planner, not an already-resolved override handed to launch.plan."""
    from fizgig.web import server
    from fizgig.families import form
    from fizgig.families.registry import get

    desc = get("zimage")
    models = {}
    for mf in desc.model_files:
        f = tmp_path / f"{mf.pref_key}.safetensors"
        f.write_bytes(b"0")
        models[mf.pref_key] = str(f)
    cap = tmp_path / "qwen.safetensors"
    cap.write_bytes(b"0")
    prefs, _ = save({"caption_qwen_instructions": {"exhaustive": "Global detail"}}, "Detail", "Details of {concept}")
    prefs, _ = save(prefs, "Scar", "Main", "saved:Detail")
    prefs, _ = save(prefs, "Other", "Other main")
    monkeypatch.setattr(server, "load_prefs", lambda: {**prefs, **models, "krea2_text_encoder": str(cap)})
    monkeypatch.setattr(server, "load_state", lambda: {"captions": {"task": "saved:Other", "concept": "WRONG"}})
    monkeypatch.setattr(server, "DATASET_DIR", str(tmp_path))
    v = {**form.DEFAULTS, "LORA_NAME": "t", "LORA_OUTPUT_DIR": str(tmp_path / "out"),
         "KREA2_AUTO_RECAPTION": True,
         "__caption_instruction": {"task": "saved:Scar", "concept": "scar"}}
    def command(values):
        _, _, plan = server._plan("zimage", values, "", models=models)
        return next(s.cmd for s in plan.stages if s.name == "Training")
    def detailed(cmd):
        return cmd[cmd.index("--recaption_instruction_detailed") + 1]
    assert detailed(command(v)) == "Details of scar"
    assert detailed(command({**v, "__caption_instruction": {"task": ""}})) == "Global detail"
    assert detailed(command({**v, "RECAPTION_SECOND": CAPTION_TASKS["object_exhaustive"][0]})) == CAPTION_TASKS["object_exhaustive"][1]
    assert "--recaption_instruction_detailed" not in command({**v, "KREA2_AUTO_RECAPTION": False})
    assert server._capture_caption_selection(v)["__caption_instruction"] == v["__caption_instruction"]
    assert server._capture_caption_selection({}, previous=v)["__caption_instruction"] == v["__caption_instruction"]
    assert server._capture_caption_selection({}, previous={})["__caption_instruction"] == {"task": ""}
    assert server._capture_caption_selection({})["__caption_instruction"]["task"] == "saved:Other"
