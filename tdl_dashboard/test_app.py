from streamlit.testing.v1 import AppTest
pages = ["Overview","Detection","Localization","Topology tests","Robustness","Sensor complexes","Training and cost","Assessment"]
at = AppTest.from_file("app.py", default_timeout=60).run()
print("exceptions on load:", [e.value for e in at.exception])
for p in pages:
    at.sidebar.radio[0].set_value(p).run()
    print(p, "exceptions:", [e.value[:200] for e in at.exception])
# interact
at.sidebar.radio[0].set_value("Localization").run()
for rb in at.radio: 
    pass
print([ (r.label, r.value) for r in at.radio])
[r for r in at.radio if r.label=="Events"][0].set_value("No machine-wide").run()
print("after interaction:", [e.value[:200] for e in at.exception])
at.sidebar.radio[0].set_value("Robustness").run()
at.selectbox[0].set_value("noise_0.5").run()
print("robust interact:", [e.value[:200] for e in at.exception])
at.sidebar.radio[0].set_value("Topology tests").run()
for o in at.selectbox[0].options: 
    at.selectbox[0].set_value(o).run()
    assert not at.exception, at.exception
print("topology ok")
at.sidebar.radio[0].set_value("Sensor complexes").run()
for f in ["0.1","0.2"]:
    [r for r in at.radio if r.label.startswith("Correlation")][0].set_value(f).run(); assert not at.exception
print("complexes ok")
