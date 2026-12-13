
from scout import config


def test_project_paths():
    assert config.PROJECT_ROOT.exists()
    assert config.FIXTURES_DIR == config.PROJECT_ROOT / "fixtures"
    assert config.SAMPLES_DIR == config.PROJECT_ROOT / "samples"


def test_budget_constants():
    assert config.MAX_HTTP_REQUESTS > 0
    assert config.MAX_RETRIES >= 0
    assert config.MAX_CONCURRENCY >= 1


def test_provider_name_is_supported():
    assert config.LLM_PROVIDER in {"openai", "gemini"}
