from app.config import Settings


def test_settings_accept_overrides(tmp_path):
    settings = Settings(
        llm_provider="none",
        enable_dense=False,
        docs_dir=tmp_path / "docs",
        trace_path=tmp_path / "traces.jsonl",
    )
    assert settings.llm_provider == "none"
    assert settings.enable_dense is False
    assert settings.final_top_k == 5
    assert settings.docs_dir == tmp_path / "docs"
