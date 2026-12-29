from milvus_ai_apps.config import Settings


def test_settings_load_milvus_credentials_from_env(monkeypatch) -> None:
    monkeypatch.setenv("MILVUS_APP_STORE_BACKEND", "milvus")
    monkeypatch.setenv("MILVUS_APP_MILVUS_URI", "http://localhost:19530")
    monkeypatch.setenv("MILVUS_APP_MILVUS_USER", "root")
    monkeypatch.setenv("MILVUS_APP_MILVUS_PASSWORD", "secret#1")
    monkeypatch.setenv("MILVUS_APP_MILVUS_DB", "default")

    settings = Settings(_env_file=None)

    assert settings.store_backend == "milvus"
    assert settings.milvus_uri == "http://localhost:19530"
    assert settings.milvus_user == "root"
    assert settings.milvus_password == "secret#1"
    assert settings.milvus_db == "default"
    assert "secret" not in repr(settings)