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
