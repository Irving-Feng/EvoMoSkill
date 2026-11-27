"""Public library API smoke tests; no model or benchmark dependencies."""
from evomoskill import RoutedSkill, SharedSkill, SkillLibrary


def test_library_save_reload_and_scope(tmp_path):
    root = tmp_path / "library"
    library = SkillLibrary(str(root), kmax=2)
    library.shared = SharedSkill(content="Verify the final answer.")
    library.add_routed(RoutedSkill(
        id="r001",
        content="Return the supported four-digit year.",
        route_card="Questions asking for a year or date.",
        signature_keywords=["year", "date"],
        family="qa_date",
        ab_verified=True,
    ))
    library.save()

    restored = SkillLibrary.load_or_init(str(root), kmax=2)
    assert restored.K == 1
    assert "Verify the final answer" in restored.context_for(None)
    assert "four-digit year" in restored.context_for("r001")
    assert (root / "routed" / "r001.md").is_file()
    assert (root / "route_cards.json").is_file()


def test_existing_library_load_is_non_mutating(tmp_path, monkeypatch):
    root = tmp_path / "library"
    SkillLibrary(str(root), kmax=2).save()

    def fail_mkdir(*args, **kwargs):
        raise AssertionError("loading an existing library must not create directories")

    monkeypatch.setattr("evomoskill.library.os.makedirs", fail_mkdir)
    restored = SkillLibrary.load_or_init(str(root), kmax=2)
    assert restored.K == 0


def test_eval_clone_preserves_metadata_and_isolates_nested_state(tmp_path):
    library = SkillLibrary(str(tmp_path / "library"), kmax=3)
    library.shared = SharedSkill(
        content="INCUMBENT",
        version=4,
        evidence=[{"source": {"task_ids": ["train-1"]}}],
        lineage=[{"details": {"operations": ["birth"]}}],
        last_epoch=2,
    )
    library.routed.append(RoutedSkill(
        id="r001",
        content="ORIGINAL EXPERT",
        route_card="original card",
        signature_keywords=["original"],
        support_task_ids=["train-1"],
        evidence=[{"source": {"task_ids": ["train-1"]}}],
        status="apprentice",
        lineage=[{"details": {"operations": ["birth"]}}],
        teaches_since_real_gain=3,
        ab_verified=True,
        family="qa_person",
    ))
    library.assignments = [{"task_id": "train-1", "steps": [{"route": "r001"}]}]
    library.meta = {"nested": {"accepted": ["shared"]}}
    library.precedents = {"qa_person": [{"lessons": [{"text": "Be concise."}]}]}
    library.router_cache = {"goal": "r001"}

    plain_clone = library.eval_clone()
    plain_clone.router_cache["another goal"] = "none"
    assert library.router_cache == {"goal": "r001"}

    override_keywords = ["candidate"]
    added_keywords = ["added"]
    added_support = ["train-2"]
    clone = library.eval_clone(
        shared_override="CANDIDATE",
        routed_overrides={"r001": {
            "content": "CANDIDATE EXPERT",
            "signature_keywords": override_keywords,
        }},
        add_routed=[{
            "id": "r002",
            "content": "ADDED EXPERT",
            "route_card": "added card",
            "signature_keywords": added_keywords,
            "support_task_ids": added_support,
        }],
    )

    assert clone.shared.content == "CANDIDATE"
    assert clone.shared.version == 4
    assert clone.shared.last_epoch == 2
    assert library.shared.content == "INCUMBENT"
    overridden = clone.by_id("r001")
    assert overridden.content == "CANDIDATE EXPERT"
    assert overridden.route_card == "original card"
    assert overridden.status == "active"
    assert overridden.teaches_since_real_gain == 3
    assert overridden.ab_verified is True
    assert overridden.family == "qa_person"
    assert clone.router_cache == {}

    clone.shared.evidence[0]["source"]["task_ids"].append("clone-only")
    clone.shared.lineage[0]["details"]["operations"].append("clone-only")
    overridden.evidence[0]["source"]["task_ids"].append("clone-only")
    overridden.lineage[0]["details"]["operations"].append("clone-only")
    overridden.support_task_ids.append("clone-only")
    overridden.signature_keywords.append("clone-only")
    clone.assignments[0]["steps"][0]["route"] = "clone-only"
    clone.meta["nested"]["accepted"].append("clone-only")
    clone.precedents["qa_person"][0]["lessons"][0]["text"] = "clone-only"
    added = clone.by_id("r002")
    added.signature_keywords.append("clone-only")
    added.support_task_ids.append("clone-only")

    assert library.shared.evidence == [{"source": {"task_ids": ["train-1"]}}]
    assert library.shared.lineage == [{"details": {"operations": ["birth"]}}]
    original = library.by_id("r001")
    assert original.content == "ORIGINAL EXPERT"
    assert original.status == "apprentice"
    assert original.evidence == [{"source": {"task_ids": ["train-1"]}}]
    assert original.lineage == [{"details": {"operations": ["birth"]}}]
    assert original.support_task_ids == ["train-1"]
    assert original.signature_keywords == ["original"]
    assert library.assignments == [{"task_id": "train-1", "steps": [{"route": "r001"}]}]
    assert library.meta == {"nested": {"accepted": ["shared"]}}
    assert library.precedents == {"qa_person": [{"lessons": [{"text": "Be concise."}]}]}
    assert override_keywords == ["candidate"]
    assert added_keywords == ["added"]
    assert added_support == ["train-2"]


def test_context_detox_is_consistent_and_optional(tmp_path, monkeypatch):
    library = SkillLibrary(str(tmp_path / "library"), kmax=1)
    library.shared.content = "BASE"
    library.routed.append(RoutedSkill(
        id="r001", content="EXPERT", route_card="general"))
    contexts = (
        ("context_for", ("r001",), "BASE\n\nEXPERT"),
        ("context_for_qa", (None,), "BASE"),
        ("context_for_qa_v5", ("r001", None), "BASE\n\nEXPERT"),
    )
    calls = []

    def detox(text):
        calls.append(text)
        return f"CLEAN({text})", 1

    monkeypatch.setattr("evomoskill.teacher.has_format_markers", lambda text: True)
    monkeypatch.setattr("evomoskill.teacher.detox_skill_body", detox)
    for method_name, args, raw in contexts:
        assert getattr(library, method_name)(*args) == f"CLEAN({raw})"
    assert calls == [raw for _name, _args, raw in contexts]

    library.detox_on_inject = False
    calls.clear()
    for method_name, args, raw in contexts:
        assert getattr(library, method_name)(*args) == raw
    assert calls == []
