from streamlit.testing.v1 import AppTest


def test_search_and_select(monkeypatch):
    monkeypatch.setenv("ICD_CLIENT_ID", "")
    app = AppTest.from_file("../app.py", default_timeout=30).run()
    assert not app.exception
    app.text_input[0].input("(vAta)").run()
    app.selectbox[0].select_index(0).run()
    assert not app.exception
    assert app.subheader

    app.button[1].click().run()
    assert "ICD_CLIENT_ID" in app.error[0].value
