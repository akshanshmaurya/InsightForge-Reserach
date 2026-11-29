import importlib
import logging
from pathlib import Path
import sys
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.database import Base
import app.main as app_main
from app.models.db_models import User
import app.services.auth_service as auth_service_mod


def test_jwt_secret_generated_without_hardcoded_fallback_and_verifies_in_process(monkeypatch, caplog):
    monkeypatch.delenv("JWT_SECRET_KEY", raising=False)
    caplog.set_level(logging.WARNING)

    mod_one = importlib.reload(auth_service_mod)
    secret_one = mod_one.SECRET_KEY
    assert isinstance(secret_one, str) and len(secret_one) >= 32
    assert any("will not survive" in rec.message for rec in caplog.records)

    token = mod_one.auth_service.create_access_token({"sub": "usr_test", "email": "test@example.com"})
    payload = mod_one.auth_service.decode_token(token)
    assert payload is not None
    assert payload["sub"] == "usr_test"

    mod_two = importlib.reload(auth_service_mod)
    secret_two = mod_two.SECRET_KEY
    assert secret_two != secret_one


def test_seed_demo_users_uses_random_password_when_env_unset_without_printing(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("DEMO_USER_PASSWORD", raising=False)
    db_file = tmp_path / "seed_auth.db"
    test_engine = create_engine(f"sqlite:///{db_file.as_posix()}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=test_engine)
    TestSession = sessionmaker(bind=test_engine)

    monkeypatch.setattr(app_main, "SessionLocal", TestSession)
    monkeypatch.setattr(app_main.settings, "STUDY_MODE", True)

    app_main.seed_initial_demo_data()
    captured = capsys.readouterr()

    session = TestSession()
    try:
        users = session.query(User).all()
        assert len(users) == 4
        for u in users:
            assert u.password_hash
            assert u.salt
            assert u.password_hash not in captured.out
            assert not auth_service_mod.auth_service.verify_password("", u.password_hash, u.salt)
    finally:
        session.close()
        test_engine.dispose()
