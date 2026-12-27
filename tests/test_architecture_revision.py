from pathlib import Path
import yaml


def test_primary_compose_is_the_single_full_stack_definition():
    compose = yaml.safe_load(Path("docker-compose.yml").read_text(encoding="utf-8"))
    services = compose["services"]
    expected = {
        "neuro-fuzzy-api", "neuro-fuzzy-worker", "neuro-fuzzy-migrate",
        "postgres", "minio", "redis", "nats", "keycloak",
    }
    assert set(services) == expected
    assert services["neuro-fuzzy-api"]["depends_on"]["neuro-fuzzy-migrate"]["condition"] == "service_completed_successfully"
    assert services["neuro-fuzzy-worker"]["depends_on"]["neuro-fuzzy-migrate"]["condition"] == "service_completed_successfully"
    assert services["neuro-fuzzy-api"]["environment"]["INFRA_ENABLED"] == "true"
    assert "neuro_fuzzy_data" in services["neuro-fuzzy-api"]["volumes"][0]
    assert "neuro_fuzzy_data" in services["neuro-fuzzy-worker"]["volumes"][0]


def test_docker_image_contains_application_and_alembic_migrations():
    dockerfile = Path("Dockerfile").read_text(encoding="utf-8")
    assert "COPY app ./app" in dockerfile
    assert "COPY migrations ./migrations" in dockerfile
    assert "COPY alembic.ini ./alembic.ini" in dockerfile
    assert "alembic upgrade head" not in dockerfile  # migration is a one-shot Compose service


def test_dockerignore_excludes_secrets_and_local_artifacts():
    dockerignore = Path(".dockerignore").read_text(encoding="utf-8")
    assert ".env" in dockerignore
    assert ".data" in dockerignore
    assert "*.zip" in dockerignore


def test_sample_environment_documents_required_secrets():
    env = Path(".env.example").read_text(encoding="utf-8")
    assert "POSTGRES_PASSWORD=" in env
    assert "MINIO_ROOT_PASSWORD=" in env
    assert "KEYCLOAK_ADMIN_PASSWORD=" in env
    assert "KEYCLOAK_ISSUER=" in env
