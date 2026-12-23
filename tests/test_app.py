from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def test_application_et_formulaire():
    app = AppTest.from_file(str(ROOT / "app/streamlit_app.py"), default_timeout=60).run()
    assert not app.exception
    assert len(app.tabs) == 4
    assert not app.error
    app.button[0].click().run()
    assert not app.exception
    assert not app.error


def test_selection_annees_vide():
    app = AppTest.from_file(str(ROOT / "app/streamlit_app.py"), default_timeout=60).run()
    app.multiselect[0].set_value([]).run()
    assert not app.exception
