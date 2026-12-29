from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_cockpit_starts_without_active_incident() -> None:
    app_path = Path(__file__).resolve().parents[1] / "src/sentinel/ui/app.py"
    app = AppTest.from_file(str(app_path), default_timeout=180)
    app.run()

    assert not app.exception
    assert app.title
    assert app.info
