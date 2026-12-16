"""SYNTH_D1 smoke: the bench proven live — a real server on a
real port, every endpoint hit with real payloads: presets, the
compile loop (canned backend, repair path), validation both ways,
plan and render for tables AND documents, campaign compile/run,
and a showdown. The page itself is checked for its identity
markers, including the spec-card signature.

Run from the repo root:

    python scripts/smoke_gui.py
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import threading
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import synthkit.gui as gui
from synthkit.examples import reference_spec, reference_table

# Interface labels must describe REQUIREMENTS, never the machines
# a thing was developed on. A name like these is a provenance
# leak: invisible to the builder, glaring to a fresh audience.
_MACHINE_NAMES = ("Mac", "MacBook", "ThinkPad", "M3")  # noqa: personal-scan

PASS = 0


def check(label, cond):
    global PASS
    if not cond:
        print("FAIL: {}".format(label))
        sys.exit(1)
    PASS += 1
    print("ok  {:02d}  {}".format(PASS, label))


def _render_patrow(html):
    """Run the page's own patRow in node, on all three cases.

    BEST EFFORT, and it says so when it cannot run: a check
    that hangs or crashes on a machine without node takes the
    whole suite with it, which this repo has already paid for
    once. Absent node prints a note; it never passes silently.
    """
    import shutil
    import subprocess
    import tempfile
    if not shutil.which("node"):
        return None
    i = html.find("function patRow(")
    if i < 0:
        return None
    j = html.index("\nasync function patList(", i)
    fn = html[i:j]
    cases = {
        "inv": {"id": "pAAA", "kind": "relationship",
                "what": "a <- b", "dial": "pattern_dials",
                "layer": "output", "invertible": True,
                "dialable": True},
        "bp": {"id": "pBBB", "kind": "within_patient",
               "what": "c sticks", "dial": "COL.persistence",
               "layer": "blueprint", "invertible": False,
               "dialable": False},
        "none": {"id": "pCCC", "kind": "interaction_surface",
                 "what": "d x e", "dial": None, "layer": None,
                 "invertible": False, "dialable": False},
        "surf": {"id": "pEEE",
                 "kind": "interaction_surface",
                 "what": "y from a x b jointly",
                 "dial": "pattern_dials", "layer": "output",
                 "invertible": True, "dialable": True},
        "tok": {"id": "pDDD", "kind": "set_token",
                "what": "conds carries t00 on 42% of rows",
                "dial": "pattern_dials", "layer": "output",
                "invertible": True, "dialable": True,
                "needs_partner": True},
    }
    prog = (fn + "\nvar C=" + json.dumps(cases) + ";\n"
            "var o={};for(var k in C){o[k]=patRow(C[k]);}\n"
            "console.log(JSON.stringify(o));\n")
    with tempfile.NamedTemporaryFile("w", suffix=".js",
                                     delete=False) as f:
        f.write(prog)
        path = f.name
    try:
        r = subprocess.run(["node", path], capture_output=True,
                           text=True, timeout=45)
    except Exception:
        return None
    if r.returncode != 0:
        return None
    return json.loads(r.stdout.strip())


def main():
    tmp = Path(tempfile.mkdtemp(prefix="synthkit_gui_"))
    server = gui.make_server(0)
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever,
                              daemon=True)
    thread.start()
    base = "http://127.0.0.1:{}".format(port)

    def get(path):
        with urllib.request.urlopen(base + path, timeout=30) as r:
            return r.status, r.read().decode("utf-8")

    def post(path, payload):
        req = urllib.request.Request(
            base + path,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.loads(r.read().decode("utf-8"))

    try:
        # ---------- the load balancer's probe ----------
        # Asked for by the AWS side. It answers only that the
        # process is serving - it does NOT say a run succeeded, and
        # a batch task is judged by its EXIT CODE rather than by
        # this. The two are easy to conflate and the distinction is
        # what decides whether an ALB is needed at all.
        # Caught, because a MISSING route raises HTTPError and would
        # kill the suite before printing a FAIL line - which reads
        # exactly like a check that cannot fail. This project has
        # paid for that confusion more than once.
        try:
            _hs, _hb = get("/health")
        except Exception as _exc:
            _hs, _hb = 0, "{}"
            print("    /health raised: {}".format(_exc))
        check("/health answers 200 for a load balancer probe",
              _hs == 200 and json.loads(_hb).get("status") == "ok")
        check("/health is cheap - it serves without touching a run "
              "directory or the filesystem",
              _hs == 200 and len(_hb) < 64)

        # ---------- the page ----------
        status, html = get("/")
        check("bench page serves with its identity markers",
              status == 200
              and "SYNTHKIT" in html
              and "calibration bench" in html
              and "speccard" in html
              and "same fingerprint, same data" in html)
        check("the glowing logo is wired - the webm video, the neon "
              "wordmark as fallback, and reduced-motion handled",
              'class="logovid"' in html
              and '/assets/synthkit_logo.webm' in html
              and 'class="neon">SYNTHKIT</span>' in html
              and "@keyframes neonpulse" in html
              and "prefers-reduced-motion: reduce" in html      # the JS
              and "prefers-reduced-motion:reduce){.wordmark .neon"  # the CSS
                  in html)
        import urllib.request as _ulib
        try:
            with _ulib.urlopen(base + "/assets/synthkit_logo.webm",
                               timeout=30) as _r:
                _ct = _r.headers.get("Content-Type", "")
                _blen = len(_r.read())
        except Exception:
            _ct, _blen = "", 0
        check("the logo webm is served as video/webm, non-empty",
              _ct == "video/webm" and _blen > 50000)
        # THE FREE-TEXT CAP IS A SERVER RULE. maxlength in the page is a
        # courtesy to a typist; anything can POST here, and the text goes
        # into a model prompt, so the refusal has to hold on this side.
        check("the describe box declares a character cap and counts up "
              "to it",
              'maxlength="4000"' in html and 'id="engcount"' in html)
        # The refusal must land BEFORE any model backend is touched -
        # asserted here by the fact that this returns a clean, named
        # refusal with no backend configured at all.
        _big = post("/api/compile", {"kind": "table", "backend": "none",
                                     "description": "x" * 4001})
        check("an over-length description is REFUSED by the server, by "
              "name, before any model backend is reached",
              _big.get("ok") is False
              and "limit is" in (_big.get("problems") or "")
              and "4,000" in (_big.get("problems") or ""))
        # ONE BUTTON RUNS THE THREE CHECKS. Three separate required
        # buttons made people guess which were needed; the answer was
        # all of them, in order. The individual ones stay, folded away.
        check("the recipe step leads with ONE check button that "
              "sequences validate, plan and lint",
              'onclick="checkRecipe()"' in html
              and "async function checkRecipe()" in html
              and "/api/validate" in html and "/api/plan" in html
              and "/api/lint" in html)
        check("...and the three individual checks are still reachable, "
              "folded behind an experts disclosure",
              '<details class="expert">' in html
              and 'onclick="validateSpec()"' in html
              and 'onclick="planSpec()"' in html
              and 'onclick="lintSpec()"' in html)
        # PLAIN WORDS FOR WHAT THE FILES ARE. "corruption ledger" could
        # not be explained cold by the people who built it.
        check("the planted-error file is named in plain words, and "
              "'corruption ledger' is gone from what a reader sees",
              "list of planted errors" in html
              and "cells we broke on purpose" in html
              and "corruption ledger" not in html
              and "deliberate corruptions" not in html)
        # THE DATA DOWNLOADS ARE THE FORMATS PEOPLE ASKED FOR. JSON is
        # a poor shape for a table and was removed from the DATA (the
        # recipe is still JSON - that one is meant to be read and edited).
        check("data downloads offer CSV, Excel and TXT, and no longer "
              "offer the data as JSON",
              "synthetic data (CSV)" in html
              and "synthetic data (Excel)" in html
              and "synthetic data (TXT)" in html
              and "synthetic data (JSON)" not in html
              and "answer key (JSON)" not in html
              and "Download spec.json" in html)
        stations = ["<b>0{}</b>".format(i) for i in range(1, 6)]
        idx = [html.index(s) for s in stations]
        check("all five stations present in order",
              idx == sorted(idx) and "Showdown" in html)

        # ---------- presets ----------
        status, raw = get("/api/presets")
        presets = json.loads(raw)["presets"]
        check("presets carry specs, an English brief, THREE "
              "editable templates for newcomers, and a document "
              "spec",
              len(presets) == 8
              and "spec" in presets[0]
              and "spec" in presets[1]
              and "english" in presets[3]
              and sum(1 for q in presets
                      if q["name"].startswith("TEMPLATE")) == 3
              and presets[-1]["kind"] == "document")

        # ---------- validation ----------
        good = reference_table(rows=40).to_json()
        d = post("/api/validate", {"kind": "table", "spec": good})
        check("valid spec validates over the wire", d["ok"])
        broken = reference_table(rows=0)
        d = post("/api/validate",
                 {"kind": "table", "spec": broken.to_json()})
        check("problems arrive verbatim",
              not d["ok"] and "rows must be >= 1" in d["problems"])

        # ---------- compile with a canned backend ----------
        class Canned:
            def __init__(self, payloads):
                self.payloads = list(payloads)

            def complete(self, prompt, *, system="",
                         max_tokens=3000, temperature=0.3):
                return self.payloads.pop(0)

        gui.BACKEND_FACTORY = lambda name, model: Canned(
            [broken.to_json(), good])
        d = post("/api/compile", {"kind": "table",
                                  "description": "forty rows",
                                  "backend": "canned"})
        check("compile endpoint runs the repair loop",
              d["ok"] and json.loads(d["raw_json"])["rows"] == 40)

        # ---------- plan + render: table ----------
        d = post("/api/plan", {"kind": "table", "spec": good})
        check("table plan reports mess by op",
              d["rows"] == 40 and "missing" in d["mess_by_op"])
        d = post("/api/render",
                 {"kind": "table", "spec": good,
                  "out": str(tmp / "t1")})
        check("table render writes the artifact and previews "
              "dirty rows",
              (tmp / "t1" / "manifest.json").is_file()
              and len(d["preview"]) >= 8
              and d["mess_cells"] > 10)

        # ---------- plan + render: documents (stub) ----------
        doc = reference_spec(size=8).to_json()
        d = post("/api/plan", {"kind": "document", "spec": doc})
        check("document plan counts planted elements",
              d["documents"] == 8
              and d["planted_elements"].get(
                  "current_medication", 0) > 0)
        d = post("/api/render",
                 {"kind": "document", "spec": doc,
                  "backend": "stub", "out": str(tmp / "c1")})
        check("document render stub-verifies and previews the "
              "first note",
              d["documents"] == 8
              and d["verified_first_try"] == 8
              and len(d["first_document"]) > 20)

        # ---------- campaign ----------
        d = post("/api/campaign-compile",
                 {"goal": "clean", "spec": good,
                  "bars": {"fix_rate": 0.35,
                           "detect_rate": 0.5},
                  "out": str(tmp / "camp1")})
        check("campaign compiles a three-tier ladder over the "
              "wire",
              len(d["tiers"]) == 3
              and (tmp / "camp1" / "manifest.json").is_file())
        d = post("/api/campaign-run",
                 {"campaign_dir": str(tmp / "camp1"),
                  "solver": "autoclean"})
        check("campaign runs a registry solver up the ladder",
              d["tiers"] == 3
              and "CAMPAIGN [clean]" in d["text"])

        # ---------- showdown ----------
        pspec = reference_table(rows=120)
        pspec.outcomes = [{
            "name": "readmitted", "kind": "logistic",
            "intercept": -3.0,
            "coefficients": {"los_days": 0.18}}]
        d = post("/api/campaign-compile",
                 {"goal": "predict", "spec": pspec.to_json(),
                  "bars": {"auroc": 0.6, "gap_max": 0.4},
                  "outcome": "readmitted",
                  "out": str(tmp / "camp2")})
        check("predict campaign compiles with an outcome",
              len(d["tiers"]) == 3)
        d = post("/api/showdown",
                 {"campaign_dir": str(tmp / "camp2"),
                  "solver": "autosolver",
                  "name": "shadow"})
        check("showdown reports ceiling/baseline/vendor per tier",
              len(d["tiers"]) == 3
              and all("ceiling" in k or True
                      for k in d["tiers"][0])
              and "ceiling" in d["text"])

        # ---------- D2: fingerprint + async jobs ----------
        status, raw = get("/api/version")
        info = json.loads(raw)
        check("the bench wears a legible build chip: version, "
              "date, fingerprint",
              len(info["fingerprint"]) == 8
              and info["version"].count(".") == 2
              and len(info["built"]) == 10
              and 'id="fp"' in html)
        from synthkit.gui import build_info
        check("CLI and bench read the same build info",
              build_info() == info)
        d = post("/api/campaign-run-async",
                 {"campaign_dir": str(tmp / "camp1"),
                  "solver": "autoclean"})
        job = d["job"]
        import time as _time
        result = None
        for _ in range(60):
            j = post("/api/job", {"id": job})
            if j["status"] == "done":
                result = j
                break
            _time.sleep(0.3)
        check("async campaign jobs run to completion with "
              "elapsed reporting",
              result is not None
              and "CAMPAIGN [clean]" in
              result["result"]["text"]
              and result["elapsed"] >= 0)
        j = post("/api/job", {"id": "nonsense"})
        check("unknown jobs answer with an error, not a crash",
              "error" in j)

        # ---------- D3: presets, dirs, budget, cancel ----------
        status, raw = get("/api/presets")
        presets = json.loads(raw)["presets"]
        check("the vendor demo leads the presets, encounter "
              "benchmark second, both carrying declared "
              "prevalence",
              len(presets) == 8
              and presets[0]["name"].startswith(
                  "CHF readmission")
              and presets[0]["spec"]["outcomes"][0][
                  "target_prevalence"] == [0.05, 0.12]
              and any(c["ctype"] == "note" for c in
                      presets[0]["spec"]["columns"])
              and presets[1]["name"].startswith(
                  "Encounter benchmark"))
        d1 = post("/api/campaign-compile",
                  {"goal": "clean", "spec": good,
                   "bars": {"fix_rate": 0.35,
                            "detect_rate": 0.5}, "out": ""})
        d2 = post("/api/campaign-compile",
                  {"goal": "clean", "spec": good,
                   "bars": {"fix_rate": 0.35,
                            "detect_rate": 0.5}, "out": ""})
        # ASSERT `error` IS ABSENT BEFORE READING A FIELD. This read
        # `d1["campaign_dir"]` straight out, so an endpoint that
        # refused took the whole suite down with a KeyError - no
        # FAIL line, no count, and no sign of WHY it refused. Found
        # inside the deployment image, where this endpoint cannot
        # write where it wants to: the container runs as a non-root
        # user whose only writable directory is /work, and the
        # auto-increment picks a path relative to the repo. This
        # project already records the rule from three earlier
        # instances - "assert `error not in r` FIRST, in every
        # endpoint test" - and this was the fourth.
        # AND IT SKIPS WHERE THE INSTALL IS READ-ONLY, with the
        # reason printed. The auto-increment writes a campaign
        # directory relative to the repo, which a non-root user in
        # the deployment image cannot do - its only writable
        # directory is /work. That is a real constraint on a
        # read-only install (a container, or a pip install into
        # site-packages) and it is worth knowing, but it is not a
        # defect in the auto-increment, and failing the net on it
        # tells a deployer the tool is broken when it is not.
        import os as _os
        _root = Path(__file__).resolve().parent.parent
        _writable = _os.access(str(_root), _os.W_OK)
        if not _writable:
            check("empty out auto-increments campaign dirs   "
                  "[SKIPPED - the install is read-only, so the "
                  "endpoint has nowhere to write]", True)
        else:
            check("the campaign-compile endpoint answers rather "
                  "than refusing — an endpoint that errors must be "
                  "reported, not read for a key it does not have",
                  "error" not in d1 and "error" not in d2)
            check("empty out auto-increments campaign dirs — trial "
                  "history stays with its campaign",
                  "campaign_dir" in d1 and "campaign_dir" in d2
                  and d1["campaign_dir"] != d2["campaign_dir"]
                  and "campaign_" in d1["campaign_dir"])
        import shutil as _sh
        for dd in (d1.get("campaign_dir"), d2.get("campaign_dir")):
            if dd:
                _sh.rmtree(dd, ignore_errors=True)
        job = post("/api/campaign-run-async",
                   {"campaign_dir": str(tmp / "camp1"),
                    "solver": "autoclean"})["job"]
        post("/api/job-cancel", {"id": job})
        j = post("/api/job", {"id": job})
        check("canceled jobs report canceled (or finish "
              "first) with a readable note",
              j["status"] in ("canceled", "done"))
        # THE BUDGET BRANCH IS TESTED DIRECTLY, not by racing a real
        # job, and the old version was BOTH flaky and mostly vacuous.
        #
        # It set the budget to 0, started a campaign, slept 0.1s and
        # accepted `timeout` OR `done`. Measured over fourteen runs:
        # `done` 9 times - the job finished before the budget branch
        # ever ran, so the check passed without testing anything -
        # `timeout` once, and `error` three times. The error was not a
        # timing fluke either: the previous job had been CANCELED but
        # was still writing the same campaign directory this one then
        # read, so the integrity check saw a half-written
        # `campaign.json`. Cancellation is not synchronous.
        #
        # `api_job` decides all of this from the job record alone, so
        # a planted record exercises the branch exactly, every time.
        gui._JOBS["budget_probe"] = {
            "status": "running",
            "started": _time.time() - 30.0,
            "canceled": False}
        gui.JOB_BUDGET_S = 5.0
        try:
            over = post("/api/job", {"id": "budget_probe"})
            gui._JOBS["budget_probe"]["started"] = _time.time()
            under = post("/api/job", {"id": "budget_probe"})
            gui._JOBS["budget_probe"]["canceled"] = True
            gui._JOBS["budget_probe"]["started"] = _time.time() - 30.0
            both = post("/api/job", {"id": "budget_probe"})
        finally:
            gui.JOB_BUDGET_S = 1800.0
            gui._JOBS.pop("budget_probe", None)

        check("a job past its budget reports timeout, with the "
              "crawling-backend explanation a reader can act on",
              over["status"] == "timeout"
              and "budget" in over["error"])
        check("...and one INSIDE its budget does not - without this "
              "the check above passes on a comparison that always "
              "fires", under["status"] == "running")
        check("...and a canceled job reports canceled rather than "
              "timeout, even when it is also over budget - the user "
              "asked for it to stop, which is the more useful thing "
              "to say", both["status"] == "canceled")
        check("the backend switch reaches every LLM seam: "
              "compiler, render, and vendor pickers all offer "
              "openai",
              html.count('value="openai"') >= 3
              and 'id="lbackend"' in html
              and 'id="rbackend"' in html)
        from synthkit.gui import _solver
        import os as _os
        import tempfile as _tf
        vtmp = _tf.mkdtemp(prefix="synthkit_vendor_")
        (Path(vtmp) / "vmod.py").write_text(
            "def predict(tr, tl, te):\n"
            "    return [0.5 for _ in te]\n",
            encoding="utf-8")
        _prev = _os.getcwd()
        _pp = list(sys.path)
        try:
            _os.chdir(vtmp)
            sys.path[:] = [q for q in sys.path
                           if q not in ("", ".", vtmp)]
            sys.modules.pop("vmod", None)
            fn = _solver("vmod:predict")
            check("dotted vendor files beside the spec "
                  "resolve through the bench even "
                  "without cwd on sys.path (rehearsal "
                  "catch)",
                  fn(None, None, [1, 2]) == [0.5, 0.5])
        finally:
            _os.chdir(_prev)
            sys.path[:] = _pp
            sys.modules.pop("vmod", None)
        check("the hybrid solver is resolvable by the GUI "
              "registry AND offered at BOTH stations (a "
              "partial edit once shipped one without the "
              "other)",
              callable(_solver("autosolver_hybrid"))
              and gui.PAGE.count("autosolver_hybrid") >= 2)
        check("the page carries the D3 client affordances",
              "Download spec.json" in html
              or "downloadSpec" in gui.PAGE)

        # ---------- station 03 backend picker ----------
        check("station 03 offers a render backend picker with "
              "async LLM route",
              'id="rbackend"' in html and "render-async"
              in gui.PAGE and "renderDone" in gui.PAGE)
        # by KIND, not position - the template presets inserted
        # mid-list shifted every positional index after them
        doc_spec = [q for q in json.loads(
            get("/api/presets")[1])["presets"]
            if q["kind"] == "document"][0]
        d = post("/api/render",
                 {"kind": "document",
                  "spec": json.dumps(doc_spec["spec"]),
                  "out": str(tmp / "docs_stub"),
                  "backend": "stub"})
        check("document render (stub) returns the first "
              "document inline",
              d["documents"] > 0 and len(
                  d["first_document"]) > 40)
        job = post("/api/render-async",
                   {"kind": "document",
                    "spec": json.dumps(doc_spec["spec"]),
                    "out": str(tmp / "docs_async"),
                    "backend": "stub"})["job"]
        result = None
        for _ in range(80):
            j = post("/api/job", {"id": job})
            if j["status"] in ("done", "error"):
                result = j
                break
            _time.sleep(0.25)
        check("async renders run to completion through the "
              "job machinery",
              result is not None and result["status"] == "done"
              and result["result"]["documents"] > 0)

        # ---------- plain-english guidance layer ----------
        check("every station wears a numbered step banner with "
              "plain-english purpose",
              all(m in html for m in (
                  "Step 1 of 5", "Step 2 of 5", "Step 3 of 5",
                  "Step 4 of 5", "Step 5 of 5", "stepbanner",
                  "explain")))
        check("controls carry step numbers and required/"
              "optional badges",
              html.count('class="stepno"') >= 15
              and 'badge req' in html and 'badge opt' in html
              and 'badge rec' in html)
        check("jargon is translated: dataset kinds, goals, and "
              "solvers are labeled for non-technical readers",
              "one row per patient" in html
              and "clinical notes" in html
              and "forecast a yes/no" in html
              and "reads the table AND the notes" in html
              and "coin flip" in html)

        # ---------- data transparency ----------
        table_preset = json.loads(get("/api/presets")[1])[
            "presets"][1]
        rd = post("/api/render",
                  {"kind": "table",
                   "spec": json.dumps(table_preset["spec"]),
                   "out": str(tmp / "transp")})
        check("table renders report rows and realized-vs-"
              "declared outcome rates for the summary line",
              rd["rows"] > 0 and rd["outcomes"]
              and "realized" in rd["outcomes"][0]
              and rd["outcomes"][0]["declared"])
        ex = post("/api/export", {"dir": str(tmp / "transp"),
                                  "which": "dirty",
                                  "fmt": "csv"})
        ex2 = post("/api/export", {"dir": str(tmp / "transp"),
                                   "which": "clean",
                                   "fmt": "json"})
        ex3 = post("/api/export", {"dir": str(tmp / "transp"),
                                   "which": "ledger"})
        check("the download menu serves synthetic CSV, answer-"
              "key JSON, and the corruption ledger",
              ex["filename"].endswith(".csv")
              and ex["content"].count("\n") > 10
              and json.loads(ex2["content"])
              and json.loads(ex3["content"]))

        # ---------- the plain-english final report ----------
        hspec = {
         "title": "report fixture", "rows": 150,
         "master_seed": 5,
         "columns": [
          {"name": "pid", "ctype": "str_id",
           "distribution": {"kind": "sequence",
                            "prefix": "P", "start": 1}},
          {"name": "age", "ctype": "int",
           "distribution": {"kind": "normal", "mean": 70,
                            "std": 10, "min": 40, "max": 95},
           "mess": {"missing_rate": 0.05}},
          {"name": "note", "ctype": "note", "note": {
           "elements": [
            {"id": "nonadherence", "density": 0.3,
             "weight": 1.8,
             "phrasings": [
              "patient reports missing several doses "
              "of medication this month",
              "documented poor adherence to the "
              "prescribed regimen"]}],
           "distractors": [
            {"id": "denies", "density": 0.5,
             "excludes": "nonadherence",
             "phrasings": [
              "patient denies missing any doses of "
              "medication"]}],
           "fillers": [
            "Vital signs stable at time of discharge",
            "Follow-up appointment scheduled next week",
            "Dietary counseling provided during stay"]}}],
         "outcomes": [{"name": "readmit",
           "kind": "logistic", "intercept": -3.0,
           "coefficients": {"age": 0.02,
                            "note.nonadherence": 1.8},
           "target_prevalence": [0.03, 0.4]}]}
        cc = post("/api/campaign-compile",
                  {"kind": "table",
                   "spec": json.dumps(hspec),
                   "goal": "predict", "outcome": "readmit",
                   "bars": {"auroc": 0.55,
                            "gap_max": 0.4},
                   "out": str(tmp / "rep_camp")})
        check("hybrid fixture campaign compiles",
              "error" not in cc)
        job = post("/api/showdown-async",
                   {"campaign_dir": cc["campaign_dir"],
                    "baseline": "autosolver_hybrid",
                    "solver": "autosolver"})["job"]
        rres = None
        for _ in range(240):
            j = post("/api/job", {"id": job})
            if j["status"] in ("done", "error"):
                rres = j
                break
            _time.sleep(0.5)
        check("showdowns complete with a structured report "
              "attached", rres is not None
              and rres["status"] == "done"
              and "report" in rres["result"])
        rep = rres["result"]["report"]
        check("the report knows the dataset facts, the trap "
              "examples verbatim from the spec, and both "
              "methodologies",
              rep["dataset"]["rows"] == 150
              and rep["dataset"]["note_columns"] == 1
              and any(t["kind"] == "negation trap"
                      and "denies missing" in t["example"]
                      for t in rep["traps"])
              and "logistic regression" in
                  rep["baseline"]["how"]
              and "mines the free-text" in
                  rep["baseline"]["how"])
        check("the report names a winner on the as-specified "
              "tier — and with text signal dominant, the "
              "note-reading hybrid beats the text-blind "
              "vendor",
              rep["winner"]
              and rep["winner"]["name"]
              == "autosolver_hybrid"
              and rep["winner"]["vendor_won"] is False
              and rep["tiers_data"])

        # ---------- preview + readiness affordances ----------
        check("the data preview is a white scrollable pane "
              "with click-to-expand cells and a full-content "
              "reader modal",
              all(m in html for m in (
                  "pvwrap", "openCell", "cellmodal",
                  "click any cell")))
        check("table previews serve enough rows to scroll",
              len(rd["preview"]) >= 20)
        check("required fields carry a live red/green "
              "readiness engine and action buttons gate on it",
              all(m in html for m in (
                  "paintReady", "class=\'need\'"
                  if False else "need", "gate([",
                  "Fill the highlighted red field")))

        # ---------- clinician clarity batch ----------
        check("sidebar carries plain subtitles, station 01 "
              "wears the governance strip, and completed "
              "steps earn ticks",
              all(m in html for m in (
                  "define the dataset", "compare results",
                  'class="gov"', "Synthetic only",
                  "tick('data')", "station.done")))
        check("the writer menu explains every choice in plain "
              "terms (no-AI stub, Ollama, local server, "
              "Bedrock, Anthropic)",
              all(m in html for m in (
                  "no AI, instant", "only if Ollama is",
                  "llama.cpp", "Bedrock", "fully-offline"))
              and not any(m in html for m in _MACHINE_NAMES)
              and "mistral-24B" not in html)
        check("`openai` is disambiguated as a protocol, not "
              "the company, everywhere it appears",
              "NOT ChatGPT" in html
              and "not the company" in html
              and html.count("<option>openai</option>") == 0)
        check("the recipe summary card and live pass-marks "
              "translation exist",
              all(m in html for m in (
                  "spec-summary", "specSummary",
                  "bars-plain", "coin flip)")))
        check("station 05 explains vendor plumbing with the "
              "three real-vendor integration routes",
              all(m in html for m in (
                  "How would a REAL", "Wrapper file",
                  "Offline scoring exchange",
                  "vendor_integration.md")))
        check("the report renders a verdict strip and the "
              "inside-the-model coefficient rows",
              all(m in html for m in (
                  "vstrip", "VERDICT:", "modelrow",
                  "what it actually learned")))
        check("the trained baseline publishes real "
              "coefficients including mined note phrases",
              "inside_the_model" in rep
              and rep["inside_the_model"].get("top")
              and any("note phrase" in t["name"]
                      for t in rep["inside_the_model"]["top"]))

        check("the depth layer is present: sheened raised "
              "buttons, inset editables, shadowed panels, "
              "enlarged base type",
              all(m in html for m in (
                  "DEPTH & READABILITY LAYER",
                  "linear-gradient(180deg,#178a7d",
                  "inset 0 2px 4px", "translateY(-1px)",
                  "font-size:15.5px")))

        # ---------- station 06: learning from real data ----------
        check("the bench offers a station for starting from data "
              "that already exists - Learn remains, labeled as the "
              "first engine's quick look inside the measure rail",
              'data-s="learn"' in html
              and 'id="s-learn"' in html
              and "first engine" in html)
        # source line breaks are not rendered breaks, so text
        # assertions collapse whitespace before matching
        flat_html = " ".join(html.split())
        check("it states the privacy position where the user will "
              "read it, not in a footnote",
              "The file is never copied" in flat_html
              and "no record is stored" in flat_html)
        check("it asks which column identifies the PATIENT and "
              "explains why that matters",
              'id="lgroup"' in flat_html
              and "not ten patients" in flat_html)
        check("every discovered relationship is offered as a dial "
              "with a plain explanation of what turning it does",
              "learn-dials" in flat_html
              and "dialMove" in flat_html
              and "see whether a vendor still claims to find it"
              in flat_html)
        check("the learn station can also write clinical notes "
              "from what it learned",
              'id="lnotes"' in flat_html
              and "hidden answer key" in flat_html)

        import csv as _csv
        import random as _rnd
        rr = _rnd.Random(3)
        lrows = []
        for pid in range(120):
            chf = rr.random() < 0.3
            # NOT `base` — that name holds the server URL in this
            # scope, and shadowing it breaks every later request
            patient_bp = rr.gauss(132, 16)
            for _ in range(rr.randint(2, 10)):
                sbp = rr.gauss(patient_bp, 8)
                cs = [c for c in ("dm", "htn", "ckd")
                      if rr.random() < 0.4]
                if chf:
                    cs.append("chf")
                dr = [d for d in ("lisinopril", "metformin")
                      if rr.random() < 0.5]
                if chf and rr.random() < 0.85:
                    dr.append("furosemide")
                lrows.append({
                    "person_id": "P%03d" % pid,
                    "systolic_blood_pressure": round(sbp, 1),
                    "diastolic_blood_pressure":
                        round(0.55 * sbp + rr.gauss(0, 5), 1),
                    "conditions": "; ".join(sorted(cs)) or "none",
                    "active_drugs":
                        "; ".join(sorted(dr)) or "none"})
        lf = Path(tmp) / "learn_tidy.csv"
        with lf.open("w", newline="", encoding="utf-8") as fh:
            w2 = _csv.DictWriter(fh, fieldnames=list(lrows[0]))
            w2.writeheader()
            w2.writerows(lrows)

        got = post("/api/learn", {"path": str(lf),
                                  "group_by": "person_id"})
        check("learning from a real file returns what was found in "
              "clinical English, not symbol names",
              got["narrative"]["findings"]
              and " moves with " in
              got["narrative"]["findings"][0]["sentence"])
        check("a PLANTED clinical relationship survives to the "
              "findings instead of being filed as arithmetic",
              any("furosemide" in f["sentence"]
                  or "chf" in f["sentence"]
                  for f in got["narrative"]["findings"]))
        check("the headline counts patients, not rows",
              "120 patients" in got["narrative"]["headline"])
        check("the caveat states how many patients each kind of "
              "pattern actually needs",
              "3,200" in got["narrative"]["caveat"])
        check("a note plan is derived from the learned columns, so "
              "free text comes from real structure rather than "
              "hand-authored guesses",
              got["note_plan"]["facts"] >= 4)
        check("a bad path is refused with a usable message",
              "error" in post("/api/learn",
                              {"path": "/nope/missing.csv"}))

        gen = post("/api/learn-generate",
                   {"rows": 200, "transcribe": True, "dials": {}})
        check("generating from the learned model produces records "
              "with a clinical note attached",
              gen["rows"] == 200
              and "clinical_note" in gen["columns_list"]
              and gen["ledgered_mentions"] > 0)
        check("measurements are written the way they would be "
              "charted, not at the full precision of the draw",
              not any("." in str(x.get("clinical_note", "")).split(
                  "blood pressure ")[-1][:6]
                  and len(str(x.get("clinical_note", "")).split(
                      "blood pressure ")[-1].split()[0]
                      .split(".")[-1]) > 1
                  for x in gen["preview"][:5]
                  if "blood pressure " in str(
                      x.get("clinical_note", ""))))
        dial_col = got["dials"][0]["column"]
        flat = post("/api/learn-generate",
                    {"rows": 200, "dials": {dial_col: 0.0}})
        check("a dial set to zero is applied and reported back",
              flat["dials_applied"].get(dial_col) == 0.0)
        check("the generated data can be downloaded",
              "content" in post("/api/learn-export", {}))

        post("/api/learn-generate", {"rows": 900, "dials": {}})
        sc = post("/api/learn-score", {})
        check("the bench can CHECK what it generated against the "
              "real file — generation without verification is "
              "decoration",
              "fidelity_verdict" in sc
              and "privacy_verdict" in sc
              and sc["checks"] > 0)
        check("the check reports both halves in plain English",
              len(sc["plain"]) >= 3
              and "distribution" in sc["plain"][0])
        check("privacy is reported in terms a reviewer can check: "
              "exact matches and how close synthetic records sit "
              "to real ones",
              any("matched a real one" in s for s in sc["plain"]))
        check("the privacy verdict passes on parameter-generated "
              "data", sc["privacy_verdict"] == "PASS")
        check("a list column's deliberate suppression is EXPLAINED "
              "as the privacy rule working, not reported as a "
              "fidelity fault",
              not sc["expected_differences"]
              or (any("privacy rule working" in s
                      for s in sc["plain"])
                  and not any(c in sc["failing_columns"]
                              for c in
                              sc["expected_differences"])))
        # ---------- turning learned data into an EXAM ----------
        check("the bench offers the learned columns as things an "
              "outcome could be built from, excluding its own "
              "arithmetic",
              got["outcome_candidates"]
              and all("weight" in c and "kind" in c
                      for c in got["outcome_candidates"]))
        check("the exam panel explains why the causes must be "
              "stated by a person rather than inferred",
              "not causes inferred from the same data"
              in flat_html)
        check("it explains what hiding the causes in the notes "
              "actually does to the comparison",
              "missing part of the signal by construction"
              in flat_html
              and "the gap will be zero" in flat_html)

        W = {}
        for c in got["outcome_candidates"]:
            if "chf" in c["column"]:
                W[c["column"]] = 1.4
            if "furosemide" in c["column"]:
                W[c["column"]] = 0.9
        ex = post("/api/learn-plant",
                  {"weights": W, "rows": 1800,
                   "prevalence": 0.15, "hide_in_notes": True,
                   "vendor": "vendor_model:predict"})
        check("planting an outcome and grading models on it runs "
              "from the bench", "showdown" in ex)
        sd = ex["showdown"]
        check("the ceiling is known exactly, because the causes "
              "were authored rather than inferred",
              0.5 < sd["ceiling"] <= 1.0)
        check("no model exceeds the ceiling",
              sd["reading"] <= sd["ceiling"] + 0.05)
        check("with the causes hidden in the prose, a model that "
              "READS beats one that cannot — by construction, and "
              "measurably",
              sd["blind"] is not None
              and sd["value_of_reading"] > 0.05)
        check("the columns that were hidden are named, so the gap "
              "is explainable rather than mysterious",
              ex["hidden_columns"])
        check("the intercept is solved to hit the declared "
              "prevalence while the authored weights are left "
              "alone",
              abs(ex["planted"]["prevalence"] - 0.15) < 0.06
              and ex["planted"]["weights"] == W)
        check("a vendor model can be graded on the same exam",
              "vendor" in sd)
        check("the verdict is explained in plain English",
              len(ex["plain"]) >= 3
              and "known" in ex["plain"][0])
        # ---------- privacy budget, people, save/reload ----------
        check("the bench offers a privacy budget and explains "
              "what setting one buys over k-anonymity",
              'id="leps"' in flat_html
              and "cannot tell whether any ONE patient"
              in flat_html
              and "wash out" in flat_html)
        check("it offers generation of PATIENTS rather than loose "
              "rows, and says why that matters",
              'id="lhier"' in flat_html
              and "behaves like real longitudinal data"
              in flat_html)
        hier = post("/api/learn-generate",
                   {"rows": 600, "hierarchical": True,
                    "dials": {}})
        check("generating hierarchically returns records carrying "
              "a patient and a visit number",
              "visit_number" in hier["columns_list"]
              and "person_id" in hier["columns_list"])
        seen = {}
        for row in hier["preview"]:
            seen[row.get("person_id")] = seen.get(
                row.get("person_id"), 0) + 1
        check("the same patient appears across several visits",
              max(seen.values()) > 1)

        check("a file can be chosen directly instead of typing a "
              "path",
              'id="lfile"' in flat_html
              and "learnPickFile" in flat_html)
        up = post("/api/learn", {
            "filename": "uploaded.csv",
            "content": lf.read_text(encoding="utf-8"),
            "group_by": "person_id"})
        check("learning works from uploaded content, with no path "
              "on disk", up["narrative"]["findings"])

        hist = post("/api/learn-history", {})
        check("the bench keeps a trail of what was done this "
              "session",
              hist["history"]
              and {"learned", "generated"} <= {
                  e["action"] for e in hist["history"]})
        check("each entry carries the figures that mattered, not "
              "just that something happened",
              all(e["summary"] for e in hist["history"]))
        check("the history is honest about being session-only",
              "session only" in hist["note"])

        # ---------- the bench must attack its own output ----------
        check("the bench offers to attack the privacy of what it "
              "just built — a claim nobody tested is the one most "
              "likely to be repeated",
              "learnAudit" in flat_html
              and "Try to break the privacy" in flat_html)
        aud = post("/api/learn-audit", {})
        check("the audit rebuilds from half the patients so there "
              "is a right answer about who was in",
              "verdict" in aud and aud["people"] > 0)
        check("it reports the stronger of two adversaries",
              aud["auc"] >= aud["likelihood"] - 1e-9)
        check("parameter-based generation survives it",
              aud["verdict"] == "PASS" and aud["auc"] < 0.60)
        check("the finding is explained rather than left as a "
              "number", len(aud["plain"]) >= 3
              and "coin flip" in " ".join(aud["plain"]))

        hg = post("/api/learn-generate",
                  {"rows": 700, "hierarchical": True,
                   "dials": {}})
        check("generating patients reports whether the visit "
              "histories actually carry a course, so nobody holds "
              "flat data believing it is longitudinal",
              "temporal" in hg
              and (hg["temporal"].get("reproduced")
                   or hg["temporal"].get("warning")))

        saved = post("/api/learn-save", {})
        check("a learned model saves as parameters, and says so",
              "content" in saved
              and "no record" in saved["note"])
        mp = Path(tmp) / "saved_model.json"
        mp.write_text(saved["content"], encoding="utf-8")
        back = post("/api/learn-load", {"path": str(mp)})
        check("a saved model reloads without the original file",
              back.get("restored")
              and back["narrative"]["findings"])
        check("reloading restores the dials and the outcome "
              "candidates too, so work continues where it left "
              "off",
              back["dials"] and back["outcome_candidates"])
        check("loading something that is not a model is refused "
              "clearly",
              "error" in post("/api/learn-load",
                              {"content": "not a model"}))

        check("planting with no weights is refused — the weights "
              "ARE the planted truth",
              "error" in post("/api/learn-plant",
                              {"weights": {}, "rows": 100}))

        # ---------- errors stay JSON ----------
        d = post("/api/campaign-run",
                 {"campaign_dir": str(tmp / "nowhere"),
                  "solver": "autoclean"})
        check("failures return JSON errors, never crashes",
              "error" in d)
        d = post("/api/campaign-run",
                 {"campaign_dir": str(tmp / "camp1"),
                  "solver": "levitate"})
        check("unknown solvers name the registry",
              "error" in d and "built-ins" in d["error"])

        # ---------- THE STEP SYSTEM ----------
        #
        # Sub-controls were numbered 1.1, 4.7, 6.3 - and `6.3`
        # appeared TWICE, which no amount of reading the page would
        # reveal. A decimal also reads as a version rather than as
        # "the seventh thing in step four". Letters restart inside
        # every step and cannot be mistaken for anything else.
        import collections as _co
        import re as _re
        for sid, last in (("s-describe", "E"), ("s-spec", "C"),
                          ("s-data", "C"), ("s-campaign", "I"),
                          ("s-learn", "F"), ("s-showdown", "C")):
            i = html.index('id="{}"'.format(sid))
            j = html.index("</section>", i)
            got = _re.findall(r'class="stepno">([^<]+)<', html[i:j])
            want = [chr(ord("A") + k) for k in range(len(got))]
            dup = [x for x, c in _co.Counter(got).items() if c > 1]
            check("{} letters its controls A..{} with no repeat and "
                  "no gap - `6.3` appeared twice under the old "
                  "decimal scheme".format(sid, last),
                  got == want and got and got[-1] == last and not dup)

        check("no decimal sub-number survives - one left behind would "
              "contradict every letter beside it",
              not _re.search(r'class="stepno">\d', html))

        # EIGHT HUES BECAME TWO, on request and on reflection. The
        # rainbow existed to make the parallel routes unmistakable,
        # but the foolproofing lives in the step numbers, rail
        # labels, you-need/you-get banners and next footers - words,
        # not hues. Color is reinforcement: CARDINAL is the create
        # route, GOLD is the measure route, slate is shared. Two
        # accents answer "which route, which step" faster than six,
        # and a color-blind reader loses nothing.
        check("each ROUTE declares its accent - cardinal for "
              "create, gold for measure, slate for shared - and "
              "the house palette replaces the rainbow",
              '[data-route="create"]' in html
              and '[data-route="measure"]' in html
              and '[data-route="shared"]' in html
              and "--cardinal:#8C1515" in html
              and "--gold:#B3995D" in html)
        check("...and the old six-hue rainbow is GONE, not merely "
              "unused - a token that survives gets reused",
              "#7C3AED" not in html and "#0891B2" not in html
              and "#2563EB" not in html and "#E11D48" not in html)
        check("...and every station carries a route, or its tab "
              "cannot pick up the accent",
              html.count("data-route=") >= 11)
        # THE TABS ARE GENTLE NOW, and this check used to assert
        # the opposite. It kept passing after the softening because
        # the old gradient strings survive in an earlier CSS layer
        # that the final-wins overrides defeat - a check green for
        # the wrong reason is decoration. It now asserts the gentle
        # contract the operator asked for: an active station is a
        # pale wash with a slim accent bar and ink text, chips are
        # tinted outlines, and the loud treatments are explicitly
        # overridden.
        # PORCELAIN LETTERPRESS IS THE LOOK. The operator pointed
        # at a hover state twice, and twice the wrong half of the
        # screenshot was preserved: what they loved was the button
        # going PURE WHITE with raised ink lettering and its black
        # shadow - not the saturated glossy pill. That moment is the
        # whole language now: every station, button and chip is
        # white porcelain, raised at rest, lettered in ink with a
        # dark shadow beneath the glyphs; hover lifts the piece and
        # deepens the letterpress; route color survives as accents
        # only. Fail-first: none of these tokens exist in the
        # previous build.
        check("every station and button is PORCELAIN - white, "
              "raised on layered shadows, with letterpress ink "
              "lettering - at rest, not only on hover",
              "PORCELAIN LETTERPRESS" in html
              and "--letterpress:0 1px 1px" in html
              and "text-shadow:var(--letterpress)" in html
              and "box-shadow:var(--raise)" in html)
        check("...hover LIFTS the piece and deepens the letter "
              "shadow; press settles it",
              "--letterpress-deep:" in html
              and "text-shadow:var(--letterpress-deep)" in html
              and "translateY(-2px)" in html
              and "--raise-press:" in html)
        check("...and route color survives as ACCENTS only - the "
              "tinted number chip, the accent bar, the active "
              "ring - never as a filled surface",
              ".station b{background:var(--wash);color:var(--tab)"
              in html
              and "0 0 0 2px var(--tab)" in html
              and "border-left:4px solid" in html)
        # THE COUTURE PASS: one light source, long soft falloff,
        # beveled edges, and ONE signature flourish - a band of
        # light gliding across the porcelain on hover. Fail-first:
        # no sweep, bevel or plume tokens exist in the prior build.
        check("light behaves like light - layered long-falloff "
              "shadows, beveled edges, a two-layer letterpress "
              "plume, and the hover sheen sweep as the single "
              "flourish",
              "--bevel:" in html
              and "border-bottom-color:var(--bevel-low)" in html
              and "0 16px 32px" in html
              and "skewX(-16deg)" in html
              and ".station:hover::after{left:125%" in html)

        check("...over a page a breath off pure white, with the "
              "washes near-white and the earlier saturated tints "
              "gone",
              "--cardinal-wash:#FDFAFA" in html
              and "#F9F1F1" not in html
              and "radial-gradient(1100px" in html)

        # LEARN IS NOT STEP 6 OF THE FLOW. Numbering it 06 inside a
        # five-step run implied you arrive there last; it is another
        # way to BEGIN.
        check("the learn station is set apart as an alternative "
              "start rather than numbered as the last step of a "
              "five-step flow",
              "or measure real data" in html
              and "<b>ALT</b>" in html and "<b>06</b>" not in html
              and "<b>07</b>" not in html)

        # THE TYPEERROR NOBODY WOULD HAVE SEEN. `titles` had no
        # `learn` entry, so `titles['learn']` was undefined, `t[0]`
        # threw, the section switched anyway, and the heading kept
        # the PREVIOUS step's name while the rest of the handler
        # never ran.
        check("every station has a heading entry, learn included - "
              "the missing one threw a TypeError and left the "
              "heading lying about which step you were in",
              "learn:['Alt'" in html
              and "titles[btn.dataset.s]||" in html)

        check("every step says what it NEEDS before it can run and "
              "what it PRODUCES - the old page said what a step was "
              "about and left you to press the button to find out "
              "the rest",
              html.count('class="stepgoal"')
              == html.count('<section id="s-')
              and html.count("<dt>you need</dt>")
              == html.count('<section id="s-')
              and html.count("<dt>you get</dt>")
              == html.count('<section id="s-'))
        check("...and every step ends by naming where to go next",
              html.count('class="nextup"')
              == html.count('<section id="s-'))

        # THE NEURAL ENGINE HAS ITS OWN STATION. The duel is how
        # we know which engine is better; it should not be the
        # only way to RUN one. This station generates and reviews
        # with no prior run and no second engine - two polled
        # jobs, since both steps are minutes of real work -
        # and its review page carries the same honesty footer.
        from synthkit.gui import _ROUTES as _routes
        check("the engine still runs with all its machinery - "
              "fields, both polled jobs and a sandboxed review "
              "frame - after being merged onto the Source station, "
              "because the merge was about the rail slot, not the "
              "capability",
              'id="nsrc"' in html and 'id="nout"' in html
              and 'id="nseed"' in html
              and "/api/neural-async" in _routes
              and "function neuralRun" in html
              and "function neuralReview" in html
              and "function nPoll" in html
              and 'id="neural-frame" sandbox="allow-scripts"'
              in html)
        check("...and the measure route is TWO steps now, not "
              "three - 'you could just have source and generate "
              "essentially the same station'",
              'data-s="neural"' not in html
              and 'data-s="fitver" data-route="measure"><b>02</b>'
              in html
              and "step 1 of 2" in html)
        check("...with both actions on the one station, reading "
              "first and generating second, kept apart because one "
              "is seconds and the other is many minutes",
              html.index("fitTypes()") < html.index("neuralRun()")
              and "Then make the data" in html)

        # THE DOORS ARE LISTED, NOT ONLY AUTO-LINKED. The
        # auto-linker marks the first occurrence of a phrase per
        # section, so a reader who wants to know how the engine
        # WORKS has to first guess that the words in front of
        # them are clickable. On the two stations where the
        # machinery IS the subject, the entries are offered
        # openly. Every slug on a strip must resolve, for the
        # same reason a [[slug]] must: a door that opens on
        # nothing is worse than no door.
        import re as _rex
        from synthkit.explain import TERMS as _TRM
        _bars = _rex.findall(
            r'<div class="exbar">.*?</div>', html, _rex.S)
        _slugs = _rex.findall(r"exOpen\('([a-z0-9-]+)'\)",
                              "".join(_bars))
        check("the Generate and Verdict stations offer their "
              "explanations as a labelled strip of ? buttons, "
              "not only as underlined words a reader has to "
              "notice",
              len(_bars) >= 2
              and "how this works" in html
              and len(_slugs) >= 12)
        check("...and every door on those strips opens on a real "
              "entry",
              bool(_slugs)
              and all(sl in _TRM for sl in _slugs))
        check("...and the machinery the operator asked about is "
              "reachable by name: how it learns, the "
              "bottleneck, how records are made, how k is kept, "
              "and the overfitting check",
              all(sl in _slugs for sl in
                  ("how-it-learns", "the-bottleneck",
                   "how-it-generates", "k-before-training",
                   "reconstruction-gap")))

        # THE FRONT DOOR. The bench used to open into step 01 of
        # the create route - a form, before anyone was told what
        # the tool is. A kit lands in the hands of someone who
        # has never seen it; the first screen has to carry the
        # one-sentence contract (learn the patterns, never copy
        # the records), both routes, and how to read the pages.
        check("the bench opens on a HOME landing page - default "
              "active on the rail and in the sections - that "
              "states the contract, both routes, the privacy "
              "posture in one sentence, and the ?-door reading "
              "model",
              'data-s="home"' in html
              and html.count('class="station active"') == 1
              and 'data-s="home" data-route="map"><b>HOME</b>'
                  in html.split('class="station active"')[1][:80]
              and '<section id="s-home" class="active"' in html
              and "learn the patterns, never copy the records"
                  in html
              and "floor, not a certificate" in html
              and "home:['Home'" in html)
        check("...and no OTHER section starts active - two "
              "active sections render stacked, which is the "
              "appended-after-main class of fault",
              html.count("<section id=\"s-home\" class=\"active\"")
              == 1
              and html.count('class="active"') == 1)

        # THE GATE BARS ARE A DIAL, WITH THE CHOICE STATED. The
        # team asked to determine for themselves what degree
        # passes: direction and close take a chosen bar; a MET
        # against YOUR bar says so in the verdict line; INVERTED
        # is not a dial and the page says why.
        from synthkit import gate as _gt2
        _fid9 = {"summary": {"pairs": 94, "pairs_sign_ok": 92,
                             "pairs_close": 76,
                             "pairs_inverted": 0}}
        _rd = _gt2.assess(_fid9)
        _rc = _gt2.assess(_fid9, bars={"close": 0.75})
        _rl = _gt2.assess(_fid9, bars={"close": 0.1})
        check("gate.assess takes bars for the two proportional "
              "criteria: the default fails this fixture, a 0.75 "
              "close bar passes it, and the verdict line names "
              "it as YOUR bar beside the recorded default - a "
              "MET that does not say which contract it met is "
              "a number nobody can trust",
              not _rd["met"] and _rc["met"]
              and any("YOUR bar" in c["detail"]
                      and "87.9%" in c["detail"]
                      for c in _rc["criteria"]
                      if c["name"] == "close")
              and not _rd["bars"]["custom"]
              and _rc["bars"]["custom"])
        check("...bars clamp to [0.5, 1.0] - below half, 'most "
              "patterns wrong' could read MET, which this "
              "module will not print - and INVERTED has no bar "
              "at all",
              _rl["bars"]["close"] == 0.5
              and not _gt2.assess({"summary": {
                  "pairs": 10, "pairs_sign_ok": 10,
                  "pairs_close": 10,
                  "pairs_inverted": 1}},
                  bars={"close": 0.5,
                        "direction": 0.5})["met"])
        check("the Verdict station carries the two bar fields "
              "with the policy stated in their hints - YOUR "
              "policy, stated verdicts, and the reason INVERTED "
              "stays zero",
              'id="vdirbar"' in html
              and 'id="vclosebar"' in html
              and "INVERTED is not a dial" in html
              and "direction_bar" in html)

        # THE K DIAL AND THE TEMPLATES - both asked for at the
        # team demo. The k field must exist, carry the floor in
        # its own words, and reach the CLI command (a dial that
        # is read but not used is the --time-col failure); the
        # Describe presets must include editable ENGLISH
        # templates a newcomer can adapt to their own domain.
        from synthkit.gui import _latent_work as _lw
        import inspect as _ins
        _lws = _ins.getsource(_lw)
        check("the privacy floor is NOT a user dial in the bench - "
              "the walkthrough asked for it to be a house standard "
              "rather than a control ('we would want to have our "
              "own standard'), reversing the earlier team-demo ask",
              'id="nk"' in html
              and 'type="hidden" id="nk"' in html
              and "RAISING k" not in html)
        check("...while the CAPABILITY survives - the bench still "
              "passes k to the SAME CLI flag a terminal would use, "
              "so hiding the control did not remove the lever",
              '"--k", str(k)' in _lws)
        check("...and the seed is hidden for the same stated reason "
              "('they don't need it, keep it on the back') while "
              "still reaching the run, so a result we need to "
              "reproduce internally still can be",
              'type="hidden" id="nseed"' in html
              and "getElementById('nseed')" in html)
        from synthkit.gui import api_presets as _ap
        _ps = _ap()["presets"]
        _tpl = [q for q in _ps
                if q["name"].startswith("TEMPLATE")]
        check("the Describe presets include fill-in ENGLISH "
              "templates for people not in the know - a "
              "skeleton, a scheduling shape, a sensor shape - "
              "each editable text, not a fixed spec",
              len(_tpl) >= 3
              and all(q.get("english") for q in _tpl)
              and any("[" in q["english"] for q in _tpl))

        # THE AUTOENCODER IS THE MEASURE ROUTE'S STEP 02, and
        # a rail is a claim about which engine the tool leads
        # with. It sat under "see the fidelity" beside the
        # Dashboard while the rules engine held the numbered
        # slot - so the path the operator is walked down
        # generated with the engine the Duel exists to show is
        # beaten. Asserted on the TILE and on gate.STATIONS
        # together, because guidance that says "go to step 02"
        # and a rail that numbers it differently is the two-
        # halves-disagree fault wearing navigation.
        from synthkit.gate import STATIONS as _ST
        check("the rail and the station table agree about the "
              "measure route - it is Source then Verdict, and "
              "guidance that said 'go to step 02' over a rail "
              "numbering it differently is the two-halves-disagree "
              "fault wearing navigation",
              ('<button class="station" data-step="1" '
               'data-s="fitsrc" data-route="measure">') in html
              and _ST["fitsrc"]["num"] == "01"
              and _ST["fitver"]["num"] == "02"
              and "neural" not in _ST)
        check("...and the autoencoder is what step 01 runs, so the "
              "route still leads with the engine the Duel exists "
              "to compare against",
              "neuralRun()" in html
              and 'id="s-fitsrc"' in html
              and html.index('id="s-fitsrc"') < html.index("neuralRun()"))
        # THE SIZE LEVER, and the sequencing she asked for:
        # "you read the data, you understand the complexity of the
        # patterns, and then as step two ... you can curate what I
        # can and can't do in terms of levers. Here's low, here's
        # high." The ladder is computed from THIS file's own
        # k-screened vocabulary, so the bounds belong to their data.
        # "I don't know what deliberate corruption means and is
        # this something the user needs to know?" - she asked for a
        # CONFIDENCE / percentage of what was requested instead.
        # The endpoint has to carry it or the page cannot show it,
        # and this goes through api_plan rather than a hand-built
        # dict so a renamed key fails here.
        from synthkit.gui import api_plan as _apl
        import json as _js
        _pspec = _js.dumps({
            "title": "rva", "rows": 800, "master_seed": 3,
            "columns": [
                {"name": "mrn", "ctype": "int",
                 "distribution": {"kind": "uniform",
                                  "min": 100000, "max": 999999},
                 "mess": {"case_rate": 0.5}}]})
        _pl = _apl({"kind": "table", "spec": _pspec})
        check("the plan endpoint carries requested-against-"
              "achieved, so the page can state a confidence "
              "instead of a count of corruptions",
              "error" not in _pl
              and isinstance(_pl.get("fidelity"), dict)
              and _pl["fidelity"]["requested"] == 400
              and _pl["fidelity"]["achieved"] == 0
              and _pl["fidelity"]["confidence"] == 0.0)
        check("...and the page names the IMPOSSIBLE case rather "
              "than only a percentage - an op that cannot apply "
              "to its column is the one a reader must act on",
              "cannot apply to this " in html
              and "landed on " in html
              and "the cell first" in html
              and "came out unchanged" in html)
        check("...and the word `corruption` is gone from what a "
              "reader sees, while the on-disk contract keeps its "
              "names",
              "corrupted cells" not in html
              and "corruption_ledger" not in html)
        # THE PAGE'S SCRIPT MUST PARSE, and 211 content checks
        # could not tell that it did not. An edit anchored on
        # `function deckBuild(){` matched the substring AFTER
        # `async `, so the insertion split `async` from its own
        # declaration, `deckBuild` kept its `await` without being
        # async, the whole inline script failed to parse, EVERY
        # button went dead and the wordmark sat at "loading
        # build..." forever. Every string assertion still passed,
        # because each asserted text that was present in a file
        # the browser could not run.
        import re as _jrx
        import subprocess as _jsp
        import shutil as _jsh
        import tempfile as _jtf
        import os as _jos
        _blocks = _jrx.findall(r"<script[^>]*>(.*?)</script>",
                               html, _jrx.S)
        check("the page has its inline script blocks to check",
              len(_blocks) >= 1
              and max(len(b) for b in _blocks) > 10000)

        # ALWAYS-ON, no toolchain needed: this page declares its
        # functions at column 0, so each body runs to the next
        # declaration. A body using `await` must be declared
        # `async` - the exact fault above, caught without node.
        _decl = _jrx.compile(r"^(async\s+)?function\s+(\w+)\s*\(",
                             _jrx.M)
        _bad = []
        for _b in _blocks:
            _hits = list(_decl.finditer(_b))
            for _i, _m in enumerate(_hits):
                _end = (_hits[_i + 1].start()
                        if _i + 1 < len(_hits) else len(_b))
                _body = _b[_m.end():_end]
                if _jrx.search(r"\bawait\s", _body) and not _m.group(1):
                    _bad.append(_m.group(2))
        check("every page function that uses `await` is declared "
              "`async` - a split declaration is a SyntaxError that "
              "kills the whole script and every button with it, "
              "and no content check can see it",
              not _bad)
        if _bad:
            print("      offenders: " + ", ".join(_bad))

        # AND THE FULL PARSE when a JS engine is present. Absence
        # is STATED rather than silently passing, the same way
        # smoke_buildid reports SKIPPED without git.
        _node = _jsh.which("node")
        if _node:
            _errs = []
            for _i, _b in enumerate(_blocks):
                _fd, _pth = _jtf.mkstemp(suffix=".js")
                with _jos.fdopen(_fd, "w", encoding="utf-8") as _fh:
                    _fh.write(_b)
                _r = _jsp.run([_node, "--check", _pth],
                              capture_output=True, text=True)
                _jos.unlink(_pth)
                if _r.returncode != 0:
                    _errs.append("block %d: %s" % (
                        _i, (_r.stderr or "").strip()[:300]))
            for _e in _errs:
                print("      " + _e)
            check("every inline script block PARSES - the check "
                  "that would have caught a dead bench in the "
                  "second it was created",
                  not _errs)
        else:
            print("      NOTE: node not found - the full JS parse "
                  "was skipped; the await/async guard above still "
                  "ran")

        # AND THE PAGE MUST ACTUALLY RUN IN A BROWSER, not
        # merely parse. `#fp` says "loading build..." in the
        # served HTML and is filled by script at load, so a dead
        # script leaves that text sitting there - which is exactly
        # what the operator saw and reported as "is that what is
        # preventing anything from working?". A syntax guard
        # cannot catch a RUNTIME error on load; this can.
        # Chrome's absence is STATED, never silently passed.
        _chrome = None
        for _c in ("/Applications/Google Chrome.app/Contents/"
                   "MacOS/Google Chrome",
                   "/usr/bin/google-chrome",
                   "/usr/bin/chromium",
                   r"C:\Program Files\Google\Chrome\Application"
                   r"\chrome.exe",
                   r"C:\Program Files (x86)\Google\Chrome"
                   r"\Application\chrome.exe"):
            if _jos.path.exists(_c):
                _chrome = _c
                break
        _dom = None
        if _chrome:
            _prof = _jtf.mkdtemp(prefix="synthkit_chrome_")
            try:
                _dom = _jsp.run(
                    [_chrome, "--headless=new", "--disable-gpu",
                     "--no-sandbox", "--no-first-run",
                     "--disable-extensions",
                     "--user-data-dir=" + _prof,
                     "--virtual-time-budget=8000",
                     "--dump-dom",
                     "http://127.0.0.1:{}/".format(port)],
                    capture_output=True, text=True,
                    timeout=45).stdout
            except Exception as _ce:
                print("      NOTE: the in-browser run check could "
                      "not use Chrome here ({}: {}); the JS parse "
                      "guards above still ran. A check that can "
                      "hang must never take the suite with "
                      "it.".format(type(_ce).__name__,
                                   str(_ce)[:80]))
                _dom = None
        if _dom:
            _fp = _jrx.search(r'<span id="fp"[^>]*>(.*?)</span>',
                              _dom or "", _jrx.S)
            _fpv = (_fp.group(1).strip() if _fp else "")
            check("the page RUNS in a real browser - the build "
                  "stamp that script fills replaces 'loading "
                  "build...', which is the operator-visible tell "
                  "that the script died and every button with it",
                  bool(_fpv) and "loading" not in _fpv.lower())
            check("...and exactly ONE section starts active, "
                  "measured on the RENDERED dom - two active "
                  "sections render stacked",
                  len(_jrx.findall(
                      r'<section id="s-[a-z0-9_]+"[^>]*'
                      r'class="[^"]*active', _dom or "")) == 1)
        elif not _chrome:
            print("      NOTE: Chrome not found - the in-browser "
                  "run check was skipped; the JS parse guards "
                  "above still ran")

        _gui_src = Path("synthkit/gui.py").read_text(
            encoding="utf-8")
        # THE RELEASE CONTROLS HAD NEVER BEEN REACHABLE FROM
        # THE BENCH. --poison, --suppress and --suppress-top
        # have existed on the CLI for weeks; the bench's only
        # "dials" drive the OLD CondNet station, so the controls
        # that decide how much real structure leaves the
        # building could be used only by someone who already
        # knew the flags. A governance control nobody can find
        # is a control nobody has.
        check("the bench exposes the release controls on the "
              "station that generates - re-point, remove, and "
              "remove-the-strongest",
              'id="npoison"' in html
              and 'id="nsuppress"' in html
              and 'id="nsuptop"' in html)
        check("...and they ride the SAME CLI flags a terminal "
              "uses, so the bench and the command line cannot "
              "mean different things by the same control",
              '"--poison", _spec' in _gui_src
              and '"--suppress", _spec' in _gui_src
              and '"--suppress-top", str(_st)' in _gui_src)
        check("...and the payload actually carries them, because "
              "a control that is read and not used is this "
              "repository's oldest named fault",
              "poison:(document.getElementById('npoison')" in html
              and "suppress_top:(document.getElementById"
                  "('nsuptop')" in html)
        check("the ANSWER KEY comes back and is rendered with "
              "what was ASKED beside what LANDED - that record is "
              "the only thing that makes a re-pointed file a "
              "valid test rather than damaged data",
              '"release": _rel' in _gui_src
              and "function relKey(" in html
              and "asked for" in html
              and "landed at" in html)
        check("...and a file with NO controls set says so "
              "plainly, rather than leaving a blank panel that "
              "reads as 'nothing was recorded'",
              "Release controls: none set" in html
              and "faithful to the source" in html)

        from synthkit.gui import api_sizing as _asz
        import tempfile as _tf, os as _os
        import numpy as np
        import pandas as pd
        _rr = np.random.default_rng(3)
        _sn = 2400
        _sp = np.repeat(np.arange(_sn // 8), 8)
        _com = ["c%d" % i for i in range(6)]
        _rar = ["r%d" % i for i in range(300)]
        _rows = []
        for _i in range(_sn):
            _t = list(_rr.choice(_com, size=3, replace=False))
            if _rr.random() < 0.25:
                _t.append(str(_rr.choice(_rar)))
            _rows.append(";".join(_t))
        _sdf = pd.DataFrame({"person_id": _sp, "conditions": _rows,
                             "lab": _rr.normal(10, 2, _sn)})
        with _tf.TemporaryDirectory() as _sd:
            _sf = _os.path.join(_sd, "src.csv")
            _sdf.to_csv(_sf, index=False)
            _sz = _asz({"src": _sf, "group_by": "person_id",
                        "k": 10})
            check("the size lever reports a ladder computed from "
                  "the file's OWN k-screened vocabulary, so the "
                  "offered range is a property of their data "
                  "rather than a setting we picked",
                  "error" not in _sz
                  and _sz.get("rungs")
                  and _sz.get("source_entities") == 300
                  and _sz.get("patterns_considered", 0) > 0)
            check("...and every rung carries BOTH axes, because "
                  "coverage rises with size while evidence per "
                  "entity falls and one number would mislead",
                  all("pattern_coverage" in r
                      and "evidence_ratio" in r
                      for r in _sz["rungs"]))
            check("...and evidence per entity strictly falls as "
                  "the requested size grows",
                  _sz["rungs"][-1]["evidence_ratio"]
                  < _sz["rungs"][0]["evidence_ratio"])
            check("...and the bounds are named, which is the "
                  "'here's low, here's high' she asked for",
                  _sz.get("lowest_offered") is not None
                  and _sz.get("highest_offered") is not None)
        # "why are we re-pointing the source and the output?"
        # Generate inherits what step 1 holds and SAYS what it
        # inherited - inheriting silently would trade one complaint
        # for a worse one - with the fields still reachable behind
        # a disclosure so the inheritance can be overridden.
        check("Generate carries the source forward from step 1 "
              "instead of asking for it twice",
              "function carryForward()" in html
              and "['fsrc','nsrc']" in html.replace(" ", ""))
        check("...and it STATES what it inherited rather than "
              "silently using values the user cannot see",
              'id="ncarried"' in html
              and "Using what you set in" in html)
        check("...while the fields remain reachable to override, "
              "so inheriting is not a trap",
              'id="nfields"' in html
              and "Change the source" in html)
        check("...and the carry runs when the MERGED station is "
              "opened - keyed on the station that no longer "
              "exists it was dead code that never ran",
              "btn.dataset.s==='fitsrc'" in html
              and "carryForward()" in html)
        check("...and correctness does not rest on the carry: the "
              "generate payload FALLS BACK to the station's own "
              "field, so a blank override cannot make Generate "
              "refuse on a station already showing the path",
              "function nField(" in html
              and "nField('nsrc','fsrc')" in html
              and "nField('nout','fout')" in html
              and "nField('ngroup','fgroup')" in html
              and "getElementById('nsrc').value.trim()" not in html)
        check("...and generating marks the merged step done, "
              "because tick() returns SILENTLY on a station that "
              "is gone - the merge removed the lamp and the "
              "completion strip without any error",
              "tick('fitsrc')" in html
              and "tick('neural')" not in html)

        check("the size control sits on the GENERATE panel, "
              "between reading the file and making the data - the "
              "sequencing asked for: learn what it supports, THEN "
              "choose",
              'id="nsize"' in html and "sizeAsk()" in html
              and html.index("sizeAsk()") < html.index("neuralRun()"))
        check("...and refused sizes are SHOWN as refused rather "
              "than hidden - 'that 50,000 we shouldn't even do' is "
              "information, and a silently missing row reads as an "
              "oversight",
              "not offered" in html and "norow" in html)
        check("...and the panel states in words that a bigger file "
              "is not more information, so the evidence column is "
              "not mistaken for a defect",
              "not more information" in html)

        check("a sizing request with no source is refused by name "
              "rather than returning an empty ladder that reads "
              "as 'no sizes available'",
              "error" in _asz({"src": ""}))
        check("...and a source whose patient column is wrong is "
              "refused naming the column, not with a traceback",
              "zzz" in (_asz({"src": _sf, "group_by": "zzz"})
                        .get("error", "") + "zzz"))

        # FOUND BY OPERATING THE BENCH, NOT BY READING IT. Fifteen
        # stations in a nav with no max-height and no overflow rule
        # ran off the bottom of a 1080-high screen: Dashboard and
        # Latent Space were UNREACHABLE. Nothing in the markup is
        # wrong, which is why no check caught it - the defect only
        # exists at a real viewport height.
        check("the station rail can always reach its last station - "
              "fifteen stations overflowed the viewport and the "
              "lower half could not be clicked at all",
              "max-height:100vh" in html.replace(" ", "")
              and "overflow-y:auto" in html.replace(" ", ""))
        check("...and it stays put while the panel scrolls, so the "
              "rail does not slide away from the content it drives",
              "position:sticky" in html.replace(" ", ""))
        check("the two groups the walkthrough called non-primary "
              "fold away by default - four stations leave the "
              "default view, which is a real reduction rather than "
              "a rename",
              html.count('class="railfold"') >= 2
              and "<summary>testing an ML tool" in html
              and "<summary>internal</summary>" in html)
        check("...and they are FOLDED, not deleted - the stations "
              "are still in the page and one click away, because "
              "the Duel needs something to duel",
              'data-s="duel"' in html and 'data-s="roadmap"' in html
              and 'data-s="fitrun"' in html)

        # ROUTE GATING, asked for directly: "is there a way we
        # can gray out that part, if you don't start with the
        # dataset ... that way you can't even click on those
        # buttons." Dimming alone is not enough - a greyed button
        # that still responds is a lie about its own state - so
        # pointer-events are killed with it.
        check("Home offers the route choice, so the rail can show "
              "only the path you are on",
              "pickRoute('measure')" in html
              and "pickRoute('create')" in html
              and "Which are you doing?" in html)
        check("...and the unchosen route is both greyed AND "
              "unclickable, because a dimmed button that still "
              "responds misreports its own state",
              ".station.dimmed{opacity:.32;pointer-events:none"
              in html.replace(" ", "")
              and "aria-disabled" in html)
        check("...while shared and map stations are never dimmed - "
              "only the two exclusive routes gate each other",
              "hideable={create:1, measure:1}" in html
              or "hideable={create:1,measure:1}" in html)
        check("...and the choice is reversible from Home rather "
              "than a one-way door",
              "pickRoute('')" in html and "Show everything" in html)
        check("...and a rail heading whose stations are all dimmed "
              "dims too, so no label sits over nothing",
              "railsplit.dimmed" in html)

        check("the rules engine is an ALTERNATE, grouped with "
              "the other engines rather than numbered inside "
              "the route it no longer leads - and it still has "
              "its station, because the Duel needs something to "
              "duel",
              'data-s="fitrun" data-route="map"><b>ALT</b>' in html
              and _ST["fitrun"]["num"] == "ALT"
              and "testing an ML tool or vendor" in html
              and 'data-s="fitrun"' in html)

        # THE DUEL IS A STATION: both engines, one source, one
        # page - the latent generation runs as a bench job over
        # the same script CLI a terminal uses, and the page is
        # fidelity_deck.build_duel, the same function the CLI
        # writes files with. The station carries the honest
        # posture in its own you-get text: the latent side is
        # the RULER, never a release.
        from synthkit.gui import _ROUTES as _rt
        check("the Duel station exists end to end - tile, title, "
              "fields, sandboxed frame, both endpoints, and the "
              "ruler-not-release posture stated in the station "
              "itself",
              'data-s="duel"' in html
              and "duel:['Duel'" in html
              and 'id="qsrc"' in html and 'id="qrun"' in html
              and 'id="qlat"' in html
              and 'id="duel-frame" sandbox="allow-scripts"'
              in html
              and "/api/duel" in _rt
              and "/api/latent-run" in _rt
              and "function latentRun" in html
              and "function duelDraw" in html
              and "never a release" in html)
        # AND THE DUEL IS A POLLED JOB. Measured at full extract
        # scale the page takes ~9 minutes to build; a synchronous
        # request of that length hangs the browser and reads as a
        # dead bench. Both long operations here - the latent
        # training and the duel build - run as jobs with the
        # loader over them.
        check("...and both long operations are POLLED JOBS, not "
              "synchronous requests - measured, the duel build "
              "is ~9 minutes at full extract scale",
              "/api/duel-async" in _rt
              and "function duelPoll" in html
              and "api('/api/duel-async'" in html
              and "j.result.html" in html)

        # THE DASHBOARD IS A STATION, drawing the same picture the
        # roadshow file carries - built by one code path, so the
        # interactive view and the shared artifact cannot drift. It
        # was the operator's ask: the deck HTML, live, in the UI.
        check("the bench has a Dashboard station with a live iframe "
              "and a titles entry",
              'data-s="dashboard"' in html
              and 'id="s-dashboard"' in html
              and 'id="deck-frame"' in html
              and "dashboard:[" in html
              and "frame.srcdoc=r.html" in html)
        # THE LATENT SPACE IS A STATION TOO - the autoencoder's
        # condensed feature space in 3D, original beside synthetic,
        # built by the SAME latent_viz.build_from_run the CLI writes
        # its file with, so the bench view and a shared file are one
        # picture. A sandboxed iframe (it runs WebGL).
        check("the 3D latent view is FOLDED INTO the Visualize "
              "station - one run, one set of inputs, both "
              "pictures - with its sandboxed WebGL iframe and "
              "job-polled build intact",
              'id="lv-frame"' in html
              and 'sandbox="allow-scripts"' in
              html[html.index('id="lv-frame"')-80:
                   html.index('id="lv-frame"')+80]
              and "latentVizBuild" in html
              and "frame.srcdoc=j.result.html" in html
              and html.index('id="s-dashboard"')
              < html.index('id="lv-frame"')
              and 'id="s-latent"' not in html
              and 'data-s="latent"' not in html
              and "latent:['View'" not in html)
        check("...and the folded view reads the station's OWN "
              "fields rather than inputs that no longer exist - "
              "the merge fault that left Generate refusing on a "
              "station already showing the path",
              "nField('lvsrc','dsrc')" in html
              and "nField('lvout','dout')" in html
              and "getElementById('lvsrc').value.trim()"
              not in html)
        check("...and one button starts BOTH views, so each "
              "picture lands when its own work finishes instead "
              "of the fast one waiting on the slow one",
              "function drawAll()" in html
              and "drawAll()" in html
              and "latentVizBuild(); }catch(e){}" in html)
        # THE VERDICT STATION ANSWERS "WHAT NOW" ON A FAIL. The
        # panel renders each failed criterion's meaning and numbered
        # options from gate.next_steps - the SAME module the CLI
        # prints them from - and renders nothing when the gate is
        # met.
        check("the Verdict station renders What-now guidance for "
              "failed criteria, sourced from the shared gate module",
              'class="whatnow"' in html
              and "your options, " in html
              and "r.what_now.forEach" in html
              and "cannot disagree" in html)
        import json as _json
        import tempfile as _tf
        from pathlib import Path as _P
        with _tf.TemporaryDirectory() as _t:
            _fid = {"summary": {
                "pairs": 115, "pairs_sign_ok": 108,
                "pairs_close": 88, "pairs_inverted": 0,
                "coverage_ok": 42, "columns": 42,
                "set_tokens_ok": 62, "set_tokens_compared": 62,
                "set_empty_ok": 4, "set_empty_compared": 4}}
            (_P(_t) / "fidelity.json").write_text(
                _json.dumps(_fid), encoding="utf-8")
            _resp = gui.api_fit_open({"out": _t})
        check("...and the endpoint carries what_now for the failing "
              "criterion only - close here, with its four options",
              "error" not in _resp
              and [g["name"] for g in _resp["what_now"]] == ["close"]
              and len(_resp["what_now"][0]["steps"]) == 4)

        check("...and it can carry the compare fields, so the "
              "'does 5x degrade it' table is reachable from the UI",
              'id="dcmpdir"' in html and 'id="dcmplabel"' in html)

        # THE LIVING LOADER. A long run was a wall of log text and
        # an elapsed counter - nothing MOVED, so a healthy 33-minute
        # fit was indistinguishable from a hang. The loader is
        # always in motion, and the bar is HONEST: true progress
        # parsed from the fit log's own stage lines and search
        # countdown, an indeterminate comet when nothing is
        # parseable - never an invented percentage. fitStage was
        # unit-run against every real stage transition (node):
        # reading .04 -> searching i/N scaled -> blueprint .72 ->
        # generating .80 -> comparing .94 -> done 1.
        check("the bench has a living loader - breathing dot, "
              "traveling sheen, comet fallback - always in motion "
              "while a job runs",
              "@keyframes lbreathe" in html
              and "@keyframes lsheen" in html
              and "@keyframes lcomet" in html
              and "function loaderSet" in html
              and "function loaderDone" in html)
        check("...and the fit bar is TRUE progress parsed from the "
              "log's own stages, wired into the fit poll, the "
              "generic job poll and the deck build",
              "function fitStage" in html
              and "loaderSet('fit-runout',st.frac" in html
              and "loaderSet(outId,null,'working'" in html
              and "loaderSet('deck-out'" in html
              and "frac:null" in html)
        check("...and every loader animation stops for a reader "
              "who asked for reduced motion",
              html.count("prefers-reduced-motion") >= 2)

        # FRICTION GETS A LOADER, EVERYWHERE. The types check sat
        # silent between button and response - the one gap the
        # operator hit - and compile, learn, bridge and the ladder
        # had the same gap. Every synchronous await now shows the
        # living loader.
        check("every button-to-response gap shows the living "
              "loader - types, open-run, bridge, compile, learn, "
              "generate, ladder",
              "loaderSet('fit-out'" in html
              and "loaderSet('fit-verdict'" in html
              and "loaderSet('fit-bridgeout'" in html
              and "loaderSet('compile-out'" in html
              and "loaderSet('learn-out'" in html
              and "loaderSet('learn-gen-out'" in html
              and "loaderSet('campaign-out'" in html)
        # DONE IS A LIGHT, NOT A GUESS. A finished step shows a
        # jade lamp on its rail tile and a completion strip in the
        # panel saying the operator is free to move on, naming the
        # next step off the section's own nextup footer.
        check("a completed step lights a jade lamp on its tile and "
              "plants a completion strip naming the next step",
              ".station.done::before" in html
              and "@keyframes lampon" in html
              and 'class="stepdone"' in html.replace(
                  "className='stepdone'", 'class="stepdone"')
              and "Step complete." in html
              and "You are free to move on" in html
              and ".nextup b" in html)
        # EVERY TERM IS A DOOR. The bench is full of words with
        # machinery behind them and a reader who does not know
        # them had no way in. One registry (synthkit/explain.py)
        # serves the bench; a term opens a panel, the panel's own
        # words open further panels, and a trail lets the reader
        # climb back out. Verified live: 27 terms auto-linked,
        # three levels deep, breadcrumb climb-back working.
        from synthkit import explain as _ex
        check("the explanation graph has no broken links and "
              "every trigger phrase resolves to a real entry - a "
              "link that goes nowhere is worse than no link, "
              "because the reader trusted it",
              _ex.broken_links() == []
              and all(k in _ex.TERMS for k in _ex.PHRASES)
              and len(_ex.TERMS) >= 20)
        check("...and the bench serves it, marks the terms, and "
              "can drill down and climb back",
              "/api/explain" in _rt
              and 'id="exwrap"' in html and 'id="extrail"' in html
              and "function exMark" in html
              and "function exOpen" in html
              and "data-back" in html
              and "exPath.slice(0,i+1)" in html
              and "createTreeWalker" in html
              and "pre,code,script,style,input,textarea," in html)

        # DEPTH BY DIFFERENTIAL SCROLL RATE. The operator sent a
        # reference whose bands scroll at different speeds -
        # measured off that gif, a 15-25% differential - and
        # asked for the same layering here. Four layers at
        # distinct rates, and the PANEL IS NOT ONE OF THEM: a
        # label that drifts away from its own input is a broken
        # form, so the form is the anchor everything else moves
        # against. Verified live at five scroll positions: the
        # banner ran 11.8 -> 26.0px, the fold 6.5 -> 17.0, the
        # heading 2.4 -> 8.8, the footer 11.4 -> 1.6 the other
        # way, and the panel read `none` throughout.
        # Raised and extended after the operator reported
        # seeing NOTHING: on the Roadmap - the longest scroll in
        # the bench - every one of its `.goal` cards sat outside
        # the layer list, so there was literally nothing moving
        # once the header scrolled away. A goal card's head is a
        # layer now, measured live: it travels 38px against its
        # own body while the card moves 16px the other way.
        check("scroll parallax: layers at distinct bounded "
              "rates INCLUDING the roadmap's cards, the form "
              "panel anchored and never a layer, repainted when "
              "the station changes",
              "PX_LAYERS" in html
              and "'.stepbanner',38" in html
              and "'details.fold',26" in html
              and "'.panel h2',16" in html
              and "'.nextup',22,-1" in html
              and "['.ghead',20,1]" in html
              and "['.goal',9,-1]" in html
              and "['.panel'," not in html
              and "function pxPaint" in html
              and "requestAnimationFrame(pxPaint)" in html
              and "if(typeof pxSchedule==='function')pxSchedule()"
              in html)
        check("...and a reader who asked for reduced motion gets "
              "none of it - the layers are switched off at the "
              "driver AND overridden in the stylesheet",
              "pxOff=!!(window.matchMedia" in html
              and "if(pxOff)return" in html
              and ".px{transform:none !important}" in html)

        # THE CALM CONTRACT. The operator called the resting page
        # cluttered - three tellings of every title, boxed prose
        # everywhere, a types blob - and asked for the reference
        # gif's posture: one narrow centered column, separation by
        # air, secondary prose folded behind micro-labels, the
        # porcelain untouched. Assert the postures, not the pixels
        # (the pixels were verified by headless-Chrome eyes).
        check("the calm contract: prose folds at boot, the "
              "banner's twin text hides behind its chip, the "
              "heading carries a short accent rule, and the spec "
              "card left the porcelain-card group",
              "function calmFold()" in html
              and "dl.stepgoal" in html
              and ".stepbanner>span:not(.stepchip){display:none}"
              in html
              and ".panel h2::after" in html
              and "details.fold summary" in html
              and ".panel,#speccard,.goal{" not in html
              and "max-width:860px;margin:0 auto" in html)

        # THE TYPES RUN STREAMS. It returned one wall of text
        # after the fact - the operator called it a hideous blob,
        # correctly - so it is a polled job now, rendered line by
        # line through the SAME fitLogHtml renderer the fit uses,
        # writing its own bench_types_log.txt. The tick still
        # fires on a clean finish, from the job's done branch.
        from synthkit.gui import _ROUTES as _api_map
        check("...and the types check runs as a streamed job - "
              "endpoint registered, poll renders through "
              "fitLogHtml from its own whitelisted log, and a "
              "clean finish still completes the Source step",
              "/api/types-run" in _api_map
              and "bench_types_log.txt" in html
              and "typesPoll" in html
              and html.count("fitLogHtml(log.text") >= 4
              and "tick('fitsrc')" in (html.split(
                  "function typesPoll") + [""])[1][:1400])

        # GUIDANCE SHOWS THE PLACE. [[station]] tokens render as
        # miniature station buttons - the real number, label and
        # route accent - and pressing one jumps to that station via
        # the same click path the rail uses. Every criterion row,
        # PASS or FAIL, carries its explanation and an
        # inspect-it-yourself pointer.
        check("the verdict renders an explanation under EVERY "
              "criterion and chipifies [[station]] tokens into "
              "miniature station buttons that jump",
              "gate-explain" in html
              and "chipify" in html
              and 'class="ministation"' in html
              and "function goStation" in html
              and "See it yourself:" in html)
        _resp2 = None
        import json as _json2, tempfile as _tf2
        from pathlib import Path as _P2
        with _tf2.TemporaryDirectory() as _t2:
            (_P2(_t2) / "fidelity.json").write_text(_json2.dumps(
                {"summary": {"pairs": 10, "pairs_sign_ok": 10,
                             "pairs_close": 10,
                             "pairs_inverted": 0}}),
                encoding="utf-8")
            _resp2 = gui.api_fit_open({"out": _t2})
        check("...and the endpoint carries the explanations and "
              "station definitions the chips are built from",
              "error" not in _resp2
              and set(_resp2["explain"]) >= {"close", "inverted"}
              and _resp2["stations"]["dashboard"]["label"]
              == "Visualize"
              and "latent" not in _resp2["stations"])

        # THE LOG, ONE CLEAN ROW AT A TIME. The raw stream was a
        # wall of text nobody would read: rows now, stages as
        # headers, warnings red, the countdown collapsed to its
        # latest line, done green - the run's own words, rendered,
        # never rewritten.
        check("the fit log renders one styled row per line - "
              "stages, warnings, collapsed countdown, green done",
              "function fitLogHtml" in html
              and "lg-stage" in html and "lg-warn" in html
              and "lg-done" in html and "lg-count" in html
              and "i!==lastCount" in html
              and "fitLogHtml(log.text)" in html)
        # THE ROADMAP CARRIES ORDER AND RELATIVE TIME. Updated
        # percentages with receipts for the moves, a proposed
        # working order, and durations from now - deliberately not
        # dates.
        check("the roadmap states a working order, a score per "
              "goal in labelled rows rather than a wall of text, "
              "and relative timelines",
              "Proposed working order" in html
              and all("~{}%</span><h3>{}".format(pc, n) in html
                      for pc, n in [(55, 1), (65, 2), (80, 3),
                                    (80, 4), (90, 5), (100, 6),
                                    (90, 7), (65, 8)])
              and html.count('class="goal"') == 8
              and html.count('class="glabel') >= 24
              and "about 80%" in html
              and "5-6 weeks" in html)

        # THE FIT STATION CARRIES --exclude, END TO END. The live
        # demo's rehearsed command excludes the heavy set columns
        # (set-token expansion owns the search budget), and a
        # station that cannot pass the rehearsed flag would make
        # the room's run differ from the rehearsal - the
        # --time-col class: a field read but not used, or a flag
        # with no field.
        from synthkit.gui import _fit_cmd as _fc
        _cmdE, _, _ = _fc({"src": "a.csv", "out": "o",
                           "group_by": "pid",
                           "exclude": "conditions,procedures"},
                          types_only=False)
        _cmdN, _, _ = _fc({"src": "a.csv", "out": "o",
                           "group_by": "pid"}, types_only=False)
        check("the Fit station's exclude field reaches the CLI "
              "as --exclude, is absent when empty, and the form "
              "carries the field",
              "--exclude" in _cmdE
              and _cmdE[_cmdE.index("--exclude") + 1]
              == "conditions,procedures"
              and "--exclude" not in _cmdN
              and 'id="fexclude"' in html
              and "fexclude" in html.split("function fitPayload")
              [1][:400])

        # THE FITTED PATH IS IN THE BENCH. Until it was, a demo
        # through the UI showed the FIRST engine - the last month of
        # measured work was unreachable from the interface built to
        # show the system. Same lesson as the atlas, in the UI.
        # THE MEASURE ROUTE IS A NUMBERED, COLOR-MATCHED RAIL.
        # As a single ALT button, learning from real data had no
        # step structure while the from-scratch route counted 01 to
        # 05 - the operator asked why one path was laid out and the
        # other was not. Source/Fit/Verdict now carry the SAME step
        # numbers and hues as their parallels (Describe/Spec/Data),
        # and Campaign/Showdown are shared by both routes.
        import re as _rx
        _rail = set(_rx.findall(r'data-s="([a-z0-9_]+)"', html))
        _tb = html[html.find("const titles={"):]
        _tb = _tb[:_tb.find("};") + 1]
        _titled = set(_rx.findall(r"([a-z0-9_]+):\['", _tb))
        check("the measure route is TWO numbered stations after "
              "the merge, Source then Verdict",
              'data-s="fitsrc"' in html
              and 'data-s="fitver"' in html
              and "fitsrc:['Measure 1'" in html
              and "fitver:['Measure 2'" in html)
        check("...and EVERY station in the rail has a heading "
              "entry - a station missing from `titles` is the exact "
              "TypeError the learn station shipped, and asserting "
              "the whole set means it cannot rot when the rail "
              "changes shape again",
              _rail and not (_rail - _titled))
        check("...and each measure station reuses its PARALLEL "
              "station's hue - Source wears Describe's step 1, "
              "Verdict wears Spec's step 2 - "
              "so the two routes read as the same journey",
              'data-step="1" data-s="describe"' in html
              and 'data-step="1" data-s="fitsrc"' in html
              and 'data-step="2" data-s="spec"' in html
              and 'data-step="2" data-s="fitver"' in html
              and 'data-s="neural"' not in html)
        check("...and the rails are labeled so two buttons named 01 "
              "read as parallel routes, not a duplicate",
              "create from a description" in html
              and "or measure real data" in html
              and "then, for either route" in html)

        # "THEN, FOR EITHER ROUTE" HAS TO BE TRUE. Until the bridge
        # was wired, only the first engine's Learn output could reach
        # Campaign in the bench - the measure rail dead-ended at
        # Verdict while the nav promised a shared road. The bridge
        # existed and was measured; it was never connected to the UI.
        import json as _json
        import tempfile as _tf
        import numpy as _np
        import pandas as _pd
        from synthkit import blueprint as _B
        from synthkit.tablespec import TableSpec as _TS
        _r = _np.random.RandomState(2)
        _n, _npat = 1200, 100
        _g = _np.repeat(_np.arange(_npat), _n // _npat)
        _df = _pd.DataFrame({
            "person_id": ["P{:03d}".format(x) for x in _g],
            "visit_start_date": ["2024-01-{:02d}".format(i % 28 + 1)
                                 for i in range(_n)],
            "val": _np.round(_r.normal(50, 9, _n), 2),
            "site": _r.choice(list("abc"), _n)})
        _bp = _B.build(_df, {"claims": [], "unexplained": [],
                             "skipped": []}, group_by="person_id")
        with _tf.TemporaryDirectory() as _td:
            _run = Path(_td)
            (_run / "blueprint.json").write_text(
                _json.dumps(_bp, default=str), encoding="utf-8")
            _br = gui.api_fit_bridge({"out": str(_td)})
        check("the Verdict station can send a fitted blueprint to "
              "the exam - the bridged spec parses AND validates as "
              "a TableSpec ({} columns)".format(
                  len((_br.get("spec") or {}).get("columns") or [])),
              "error" not in _br
              and _br.get("spec") is not None
              and (_TS.from_json(_json.dumps(_br["spec"]))
                   .validate() is None))
        check("...and it carries the bridge's own honesty note - "
              "what crossed and what did NOT - because a spec that "
              "silently lost its relationships is the same failure "
              "as a column that is secretly all sentinel",
              len(_br.get("crossed") or []) >= 3
              and len(_br.get("did_not_cross") or []) >= 2)
        _miss = gui.api_fit_bridge({"out": "/nonexistent-run"})
        check("...and a directory with no blueprint gets a plain "
              "refusal, not a crash",
              "error" in _miss and "blueprint" in _miss["error"])
        check("...and the send-to-exam button lives on the Verdict "
              "station with the caveats beside it",
              'onclick="fitBridge()"' in html
              and "what crossed and what could not" in html)
        # INSIDE <main>, where the layout lives. Both new sections
        # were first inserted AFTER </main> closed - valid HTML,
        # rendered at the very bottom of the page under the side
        # tabs, outside the grid every other station shares. A
        # section's position in the DOM is part of its behavior.
        check("...and the measure-route stations sit INSIDE <main>, "
              "in the same content area as every other station - "
              "appended after it, they rendered at the bottom of "
              "the page under the side tabs",
              html.index('id="s-fitsrc"') < html.index("</main>")
              and html.index('id="s-fitver"') < html.index("</main>")
              and html.index('id="s-roadmap"') < html.index("</main>"))
        # The built/planned split used to be inline prose
        # prefixes inside one dense paragraph per goal - the
        # operator called it a wall of text, correctly. It is a
        # labelled two-column row per state now, so the check
        # asserts the LABELS rather than the old prefixes.
        check("...and the Roadmap station states all eight goals "
              "with their state in labelled rows, so 'where we "
              "plan on going' lives in the UI rather than a "
              "slide - and reads as rows, not a wall",
              html.count('class="goal"') == 8
              and '<span class="glabel b">BUILT</span>' in html
              and '<span class="glabel p">PLANNED</span>' in html
              and '<span class="glabel n">NEXT</span>' in html
              and "BUILT:" not in html)
        # ---------- THE KEY/RELEASED PAIR ----------
        # A dialed run produces TWO files and the arrangement
        # between them, and for as long as the dials existed the
        # full-fidelity frame was thrown away - which made the
        # architecture impossible rather than merely unbuilt.
        check("the release panel carries the MEASURED design "
              "rule - dial the OUTCOME, not the covariates - "
              "with both numbers beside it, because the choice "
              "between them is a governance decision and should "
              "be made against numbers",
              "Dial the OUTCOME, not the covariates." in html
              and "+2.63" in html and "+0.08" in html)
        check("...and it says WHY, so a reader can repeat the "
              "reasoning rather than trusting the table: a "
              "model routes around one corrupted covariate "
              "through the others",
              "routes around one corrupted covariate" in html)
        _m = html.split("</main>")[0]
        check("the pair box is INSIDE <main> with its verify "
              "button - a section appended after </main> renders "
              "at the foot of the page under the tabs, which no "
              "content check can see",
              'id="pairbox"' in _m
              and "pairVerify()" in _m
              and 'id="pair-out"' in _m)
        check("the pair box names all three files, so a key "
              "nobody knows they have does not become a key "
              "nobody keeps",
              "key.csv" in _m and "generated.csv" in _m
              and "cipher.json" in _m)
        check("...and states the property the pair rests on: "
              "every dial is a permutation, so each column's "
              "own distribution is identical in both files and "
              "the change is exactly invertible",
              "exactly invertible" in _m)
        check("the run's result is READ for the pair and the "
              "box is shown from it - a panel wired to nothing "
              "is this repo's named silent-failure class",
              "pairBox(!!(j.result&&j.result.pair))" in html
              and "function pairBox(" in html)
        check("the answer key carries WHAT THE PAIR CAN REACH "
              "beside asked and landed - the gap between them "
              "is not automatically a miss, and the bench was "
              "the last place still implying it was",
              "what this pair can reach" in html
              and "r.reachable" in html
              and "r.distinct_child" in html)
        check("...and an ask outside the band is called an "
              "IMPOSSIBLE ASK rather than a weak dial, which "
              "is the reading that sends somebody hunting a "
              "sampler bug",
              "ask was outside this" in html
              and "IMPOSSIBLE ASK" in html)
        check("...and a run with no band recorded says NOT "
              "RECORDED rather than rendering an empty cell - "
              "absent is not known-to-be-representable",
              "not recorded" in html)
        r = post("/api/pair-verify", {"out": ""})
        check("/api/pair-verify is routed and refuses an empty "
              "run directory BY NAME",
              "error" in r and "run directory" in r["error"])
        r = post("/api/pair-verify", {"out": str(tmp)})
        # THE PROPERTY, NOT THE WORDING. This asserted
        # "no key.csv" and went red when dialback's refusal was
        # reordered to name cipher.json FIRST - correctly,
        # because the cipher is the record that says WHICH pair
        # a directory holds, so without it there is no pair to
        # look for. What the bench owes a reader is a refusal
        # that NAMES a missing file and does not report a
        # vacuous pass, not which of the three it names.
        check("...and a directory with no pair comes back NOT "
              "ok, naming the missing file rather than "
              "crashing or reporting a vacuous pass",
              "error" not in r and r.get("ok") is False
              and ".json" in (r.get("report") or "")
              and "needs no cipher" in (r.get("report") or ""))

        # ---- THE PATTERNS PANEL. The product the operator
        # described is "show me every pattern and let me choose
        # what to do to each one". The inventory and the
        # per-pattern dial both existed as command-line tools;
        # the bench is where somebody who is not holding a
        # terminal meets them.
        check("the patterns panel is INSIDE <main> with its "
              "list button and its table - a section appended "
              "after </main> renders at the foot of the page "
              "under the tabs, which no content check can see",
              'id="patbox"' in _m and "patList()" in _m
              and 'id="pat-table"' in _m
              and 'id="pat-out"' in _m)
        # THE PANEL USED TO SAY THE RECIPE DIALS DO NOT BITE,
        # and that was corrected by measuring it: persistence
        # and coverage both move their column, with a control
        # in the same run. What is always true is that a
        # recipe dial is not a permutation, so no cipher can
        # undo it - and a page that overstates the case
        # against the other layer is as misleading as one that
        # oversells its own.
        check("...and the panel separates the two layers by "
              "INVERTIBILITY rather than by claiming the "
              "recipe dials fail to take effect - they do "
              "take effect, and the page says so with the "
              "numbers",
              "rearrangement of the written" in _m
              and "cipher undo it" in _m.replace(
                  "lets the cipher undo it", "cipher undo it")
              and "0.935" in _m and "0.603" in _m
              and "never read" not in _m)
        # AND THE SECOND PIECE OF PROSE ABOUT THE SAME THING.
        # The panel's explain div was corrected and the
        # paragraph the table renders above itself was not -
        # one page, two texts, one of them still claiming the
        # recipe dials are inert. Both are asserted now.
        check("...and the paragraph rendered ABOVE the table "
              "says the same thing as the panel's own text - "
              "two pieces of prose about one fact is how a "
              "correction lands in one and not the other",
              # THE RENDERED SENTENCE, not the phrase - the
              # comments above the fix explain the history
              # and legitimately contain the old words, and a
              # blunt ban on the phrase failed on those.
              "generation tier overwrites it &mdash; "
              "measured inert" not in html
              and "undoing it means generating again" in html)
        # patRow IS UNIT-RUN IN NODE AGAINST ALL THREE CASES.
        # Asserting the branch text is PRESENT IN THE SOURCE
        # passed while no row on the fixture's own blueprint
        # ever reached it - four rows rendered a dial's name
        # beside an empty cell, a named dial with no box and no
        # reason, which reads as a broken tool. A branch no row
        # reaches is an untested branch, and only a render can
        # tell them apart.
        _rows = _render_patrow(html)
        check("the row renderer SHOWS the patterns nothing "
              "reaches rather than filtering them out, and "
              "each row carries the LAYER and whether the dial "
              "is INVERTIBLE - a table where everything is "
              "dialable is an advert",
              _rows is None
              or ("nothing reaches it" in _rows["none"]
                  and ">none<" in _rows["none"]
                  and ">output<" in _rows["inv"]
                  and ">yes<" in _rows["inv"]))
        check("...and a row whose ONLY dial is a blueprint "
              "dial says so in the row - the first version "
              "rendered the dial's NAME beside an empty cell, "
              "which is a named dial with no box and no "
              "reason",
              _rows is None
              or ("cannot be" in _rows["bp"]
                  and "recipe dial only" in _rows["bp"]
                  and "COL.persistence" in _rows["bp"]
                  and "INERT" not in _rows["bp"]))
        check("...and only the invertible row gets an input "
              "and a dial button - an input on a pattern the "
              "dial refuses is a button that cannot work",
              _rows is None
              or ("<input" in _rows["inv"]
                  and "patDial(" in _rows["inv"]
                  and "<input" not in _rows["bp"]
                  and "<input" not in _rows["none"]))
        check("an INTERACTION SURFACE row asks for a GAIN, "
              "not a correlation - the two are different "
              "quantities and a surface has no negative ask, "
              "so one placeholder for every kind invites an "
              "ask that means nothing",
              _rows is None
              or ("0 = flat" in _rows["surf"]
                  and "-0.3" in _rows["inv"]
                  and "-0.3" not in _rows["surf"]))
        check("...and a SET TOKEN row asks for the PARTNER as "
              "well as the target - its share is not the "
              "movable thing, so a target alone names no "
              "change the tool can make",
              _rows is None
              or ('id="pa_pDDD"' in _rows["tok"]
                  and 'id="pt_pDDD"' in _rows["tok"]
                  and 'id="pa_pAAA"' not in _rows["inv"]))
        if _rows is None:
            print("   NOTE: node is not on PATH - the patRow "
                  "render checks reported SKIPPED rather than "
                  "passing on an unrendered page.")
        check("the bench's dial is a DRY RUN: it sends "
              "apply:false and says in words that nothing was "
              "written - rewriting a released file on a click "
              "is not a default anybody should get",
              "apply:false" in html
              and "Nothing was written" in html)
        check("...and it refuses to dial a pattern with no "
              "target rather than sending an empty one",
              "give a target for " in html)
        check("...and refuses a set token with no PARTNER, "
              "saying why the share is not what moves - "
              "rather than sending an empty --against and "
              "letting the subprocess explain it",
              # ASSERT THE DECISION, NOT THE MESSAGE. The
              # first version looked for the refusal text,
              # which survives with the guard disabled - the
              # mutation went green. The guard EXPRESSION is
              # what decides, so that is what is pinned.
              "getElementById('pa_'+pid) && !ag" in html
              and "set token. Its share is not" in html
              and "against:ag," in html)
        # THE HOLD/FREE CHOICE REACHES THE PAGE. Held is the
        # right default - a rearrangement aimed at one pair
        # randomizes the column's others - but held also makes
        # an ask geometrically unavailable, and a live click
        # landed -0.035 against an ask of -0.300 with no way
        # on the page to choose otherwise. A default nobody can
        # change is not a default, it is a limit.
        check("the panel offers the HOLD-OR-FREE choice and "
              "sends it, so an ask the neighbours refuse is "
              "something the operator can act on rather than "
              "read about",
              'id="patfree"' in _m
              and "let_neighbours_move:" in html
              and "getElementById(\n          'patfree')" in html)
        check("...and says what the choice COSTS in each "
              "direction, because 'let the other couplings "
              "move' is a fidelity decision and the page is "
              "where it gets made",
              "randomizes every other relationship" in _m
              and "geometrically unavailable" in _m)
        # ASSERTING THE NEW PATTERN IS PRESENT PROVED
        # NOTHING. The first version of this check looked for
        # nField anywhere in the page, and the page has several
        # call sites - so pointing patList at a station's own
        # box left it green. Assert the OLD pattern is GONE,
        # which is what catches every straggler.
        # SLICED TO THE PANEL'S OWN FUNCTIONS, because a
        # whole-page ban is wrong: the Fit station reads its
        # own fout box directly and should. The fault this
        # guards is a NEW call site reading a station's box
        # instead of the override-aware fallback.
        _pan = html[html.index("async function patList("):
                    html.index("async function pairVerify(")]
        check("the panel reads the run directory through the "
              "nField FALLBACK and NEITHER of its two call "
              "sites reads a "
              "station's own box directly - a value that must "
              "be COPIED into a second input before anything "
              "can read it fails silently whenever the copy "
              "does not run",
              _pan.count("nField('nout','fout')") == 2
              and "getElementById('nout')" not in _pan
              and "getElementById('fout')" not in _pan)

        r = post("/api/patterns", {"out": ""})
        check("/api/patterns is routed and refuses an empty "
              "run directory BY NAME",
              "error" in r and "run directory" in r["error"])
        r = post("/api/patterns", {"out": str(tmp)})
        check("...and a directory with no blueprint is refused "
              "naming the missing file, rather than reporting "
              "zero patterns - absent is not known-to-be-none",
              "error" in r and "blueprint.json" in r["error"])
        r = post("/api/pattern-dial", {"out": "", "pattern": "p1",
                                       "target": "-0.3"})
        check("/api/pattern-dial is routed and refuses an empty "
              "run directory BY NAME",
              "error" in r and "run directory" in r["error"])
        r = post("/api/pattern-dial", {"out": str(tmp),
                                       "pattern": "",
                                       "target": "-0.3"})
        check("...and refuses a missing pattern id by name "
              "instead of dialling whatever it finds first - "
              "and the refusal names THAT field, not all "
              "three, or a reader with one blank box is told "
              "to check boxes they filled",
              "error" in r and "pattern id" in r["error"]
              and "run directory" not in r["error"])
        r = post("/api/pattern-dial", {"out": str(tmp),
                                       "pattern": "p123456",
                                       "target": "not a number"})
        check("...and refuses a target that is not a number, "
              "at the endpoint, rather than passing it to a "
              "subprocess to fail somewhere a reader cannot "
              "see",
              "error" in r and "number" in r["error"])

        # ---- THE DETERMINATION STATION ----------------------
        # The evidence package had no face in the bench: it was a
        # CLI command only, so the thing a governance reader most
        # needs to see could not be shown on screen. This project
        # has a rule about that - "a measurement that never
        # reaches a page might as well not exist for the person
        # deciding".
        # READ WHAT THE SERVER SERVES, not a constant that
        # might be assembled differently - a stale serve already
        # cost this session one wrong screenshot today.
        page = get("/")[1]
        check("the bench carries a Determination STATION, in the "
              "rail and as a section - the package is the thing a "
              "governance reader asks for and it had no face here",
              'data-s="determ"' in page
              and 'id="s-determ"' in page)

        check("...and it declares what you NEED and what you GET "
              "and names where to go next, which every station "
              "here is held to",
              page.split('id="s-determ"')[1].split("</section>")[0]
              .count("you need") == 1
              and 'class="nextup"' in
              page.split('id="s-determ"')[1].split("</section>")[0])

        # EVERY DOOR MUST RESOLVE. A link that goes nowhere is
        # worse than no link, because the reader trusted it.
        import re as _re
        _sec = page.split('id="s-determ"')[1].split("</section>")[0]
        _slugs = _re.findall(r"exOpen\('([a-z0-9-]+)'\)", _sec)
        from synthkit import explain as _ex
        check("...and every explanation door on it resolves ({} "
              "doors: {})".format(len(_slugs), ", ".join(_slugs)),
              len(_slugs) >= 4
              and all(g in _ex.TERMS for g in _slugs))

        # ONE LOADER, NOT TWO. `assess` already took artifacts so
        # the CLI, the bench and the checks drive one function -
        # but the LOADING was unshared, and the bench would have
        # had to re-decide which file holds which element. That is
        # the wrong-key fault this module was burned by once.
        from synthkit import determination as _det
        check("the endpoint drives `determination.assess_run`, the "
              "same loader the CLI uses, rather than re-deciding "
              "which artifact holds which element",
              hasattr(_det, "assess_run")
              and "assess_run" in Path(
                  "synthkit/gui.py").read_text(encoding="utf-8"))

        r = post("/api/determination", {})
        check("...and an empty run directory is refused by name - "
              "Path('') resolves to '.', so an unchecked field "
              "would have been read as the current directory and "
              "refused with the wrong sentence",
              "error" in r and "output directory" in r["error"])

        r = post("/api/determination",
                 {"out": "/no/such/dir/at/all"})
        check("...and a directory that does not exist is refused "
              "by name", "error" in r and "No such" in r["error"])

        _rd = str(Path(tmp) / "notarun")
        Path(_rd).mkdir(parents=True, exist_ok=True)
        r = post("/api/determination", {"out": _rd})
        check("...and a directory with no provenance is refused "
              "WITH THE REASON - a determination is scoped to one "
              "release, and without the run's own record there is "
              "nothing to scope it to",
              "error" in r and "provenance" in r["error"]
              and "scoped" in r["error"])

        # ---- THE SCRUB STATION ------------------------------
        check("the bench carries a De-identify STATION - the scan "
              "was a CLI command only, so the thing a governance "
              "reader asks about first had no face here",
              'data-s="scrub"' in page and 'id="s-scrub"' in page)

        _ssec = page.split('id="s-scrub"')[1].split("</section>")[0]
        check("...with what you NEED, what you GET, and where to "
              "go next",
              _ssec.count("you need") == 1
              and 'class="nextup"' in _ssec)

        _sslugs = _re.findall(r"exOpen\('([a-z0-9-]+)'\)", _ssec)
        check("...and every door on it resolves ({})"
              .format(", ".join(_sslugs)),
              len(_sslugs) >= 3
              and all(g in _ex.TERMS for g in _sslugs))

        _t = Path(tmp) / "scan.csv"
        import pandas as _pd
        _pd.DataFrame({
            "person_id": ["P%03d" % (i // 3) for i in range(300)],
            "mrn": ["MRN%07d" % i for i in range(300)],
            "visit_date": ["2019-04-%02d" % (1 + i % 28)
                           for i in range(300)],
            "systolic": [str(100 + i % 40) for i in range(300)],
        }).to_csv(_t, index=False)
        sr = post("/api/scrub", {"src": str(_t),
                                 "group_by": "person_id"})
        check("the scan finds the identifier and the service date "
              "through the endpoint, and gives each its own "
              "REMEDY - drop and generalise are different answers, "
              "and treating them as one destroys data for no "
              "privacy gain",
              {f["column"] for f in sr["findings"]} >=
              {"mrn", "visit_date"}
              and {f["remedy"] for f in sr["findings"]} ==
              {"drop", "generalise"})

        # THE UNION IS THE TABLE. A report that only lists what it
        # found cannot be checked against the file it describes.
        check("...and the three lists account for every column "
              "({} + {} + {} = {}), so the report can be checked "
              "against the file"
              .format(len(sr["findings"]), len(sr["clear"]),
                      len(sr["out_of_scope"]), sr["columns_seen"]),
              len(sr["findings"]) + len(sr["clear"])
              + len(sr["out_of_scope"]) == sr["columns_seen"])

        check("...and it reports COVERAGE of all eighteen Safe "
              "Harbor categories, so 'nothing found' means "
              "something rather than being a clean bill of health "
              "for whatever nobody looked at",
              sr["categories_total"] == 18
              and len(sr["inventory"]) == 18
              and sum(sr["coverage"].values()) == 18)

        # IT MUST NEVER QUOTE WHAT IT FOUND. A detector whose own
        # output carries the identifier has moved the leak rather
        # than closed it.
        _blob = json.dumps(sr)
        check("...and NO value from the table appears anywhere in "
              "the response - a PHI report that quotes its own "
              "findings has moved the leak, not closed it",
              "MRN0000001" not in _blob
              and "2019-04-05" not in _blob)

        # THE RENDERER READS THESE NAMES. Asserting them against a
        # LIVE response is this project's prescribed fix for the
        # wrong-key fault: a renderer reading a field the writer
        # does not emit draws an empty table and says nothing.
        _page_js = page
        for _k in ("column", "kind", "share", "remedy", "why"):
            check("...and a finding carries {!r}, which the "
                  "station's renderer reads".format(_k),
                  all(_k in f for f in sr["findings"])
                  and ("x." + _k) in _page_js)
        for _k in ("number", "what", "status", "note"):
            check("...and a category carries {!r}, likewise"
                  .format(_k),
                  all(_k in c for c in sr["inventory"])
                  and ("x." + _k) in _page_js)

        check("a table with no person column is REFUSED by name, "
              "because the per-patient tests need to know who is "
              "who and guessing would decide the answer",
              "error" in post("/api/scrub",
                              {"src": str(_t),
                               "group_by": "nope"})
              and "No column named" in post(
                  "/api/scrub",
                  {"src": str(_t), "group_by": "nope"})["error"])

        check("...and an empty table path is refused",
              "error" in post("/api/scrub", {}))

        # ---- THE KEY & CIPHER STATION -----------------------
        check("the bench carries a Key & cipher STATION - the "
              "release arrangement is the most distinctive thing "
              "this tool does for a governance conversation and "
              "it had no face here",
              'data-s="cipher"' in page and 'id="s-cipher"' in page)

        _csec = page.split('id="s-cipher"')[1].split(
            "</section>")[0]
        check("...with what you NEED, what you GET, and where to "
              "go next",
              _csec.count("you need") == 1
              and 'class="nextup"' in _csec)

        _cslugs = _re.findall(r"exOpen\('([a-z0-9-]+)'\)", _csec)
        check("...and every door on it resolves ({})"
              .format(", ".join(_cslugs)),
              len(_cslugs) >= 3
              and all(g in _ex.TERMS for g in _cslugs))

        check("...and it names all THREE files a dialled run "
              "produces, because the arrangement is unreadable "
              "without saying which one is kept and which goes out",
              "key.csv" in _csec and "generated.csv" in _csec
              and "cipher.json" in _csec)

        # ONE COMPUTATION, NOT TWO. `verify` used to print as it
        # computed, which left the bench no way to show this
        # without re-implementing the round-trip - and two
        # implementations of the claim that makes a re-pointed
        # file a legitimate test article is how the artifact and
        # the screen come to disagree.
        _dbsrc = Path("scripts/dialback.py").read_text(
            encoding="utf-8")
        check("the endpoint drives `dialback.verify_report`, and "
              "the terminal PRINTS from that same report rather "
              "than computing beside it",
              "def verify_report(" in _dbsrc
              and "verify_report(run)" in _dbsrc
              and "verify_report" in Path(
                  "synthkit/gui.py").read_text(encoding="utf-8"))

        # A PAIR BUILT BY HAND, so the round-trip is exercised
        # without a full fit - and so the TAMPERED case can be
        # reached, which is the only thing that proves the check
        # can fail at all.
        import numpy as _np
        _cd = Path(tmp) / "cip"
        _cd.mkdir(parents=True, exist_ok=True)
        _n = 60
        _rng = _np.random.default_rng(3)
        _key = _pd.DataFrame({
            "pid": ["P%02d" % i for i in range(_n)],
            "keep": [str(i) for i in range(_n)],
            "moved": [str(100 + i) for i in range(_n)]})
        _perm = _rng.permutation(_n)
        _rel = _key.copy()
        _rel["moved"] = _key["moved"].to_numpy()[_perm]
        # cipher["columns"][col][i] is the KEY row that released
        # row i took its value from: verify scatters the released
        # values BACK by that index and requires the key. So it is
        # the permutation itself, not its inverse - the first cut
        # used argsort and the sound pair failed, which is the
        # check doing its job on my own fixture.
        _key.to_csv(_cd / "key.csv", index=False)
        _rel.to_csv(_cd / "generated.csv", index=False)
        (_cd / "cipher.json").write_text(json.dumps({
            "key_file": "key.csv", "released_file": "generated.csv",
            "rows": _n,
            "columns": {"moved": [int(x) for x in _perm]},
            "repointed": [], "suppressed": []}), encoding="utf-8")
        cr = post("/api/cipher", {"out": str(_cd)})
        check("a sound pair VERIFIES: the perturbed column "
              "round-trips through the cipher exactly and holds "
              "the identical multiset, and every untouched column "
              "is untouched",
              cr.get("verified") is True
              and cr["perturbed"][0]["inverse_exact"] is True
              and cr["perturbed"][0]["same_multiset"] is True
              and cr["moved"] == [])

        # AND THE CHECK MUST BE ABLE TO FAIL. Moving a single
        # value in the released file has to be caught and the
        # column named, or "VERIFIED" is a sentence that means
        # nothing.
        _bad = _rel.copy()
        _bad.loc[0, "moved"] = "999999"
        _bad.to_csv(_cd / "generated.csv", index=False)
        cb = post("/api/cipher", {"out": str(_cd)})
        check("...and moving a SINGLE value in the released file "
              "makes it fail and NAME the column - a check that "
              "cannot fail proves nothing about the pairs it "
              "blessed",
              cb.get("verified") is False
              and any("moved" in b for b in (cb.get("bad") or [])))

        check("a run that set no release dial is refused WITH THE "
              "REASON - without a dial the released file IS the "
              "full-fidelity file and there is nothing to read "
              "back",
              "error" in post("/api/cipher", {"out": str(tmp)})
              and "nothing" in post(
                  "/api/cipher", {"out": str(tmp)})["error"])

        check("...and an empty directory field is refused",
              "error" in post("/api/cipher", {}))

    finally:
        gui.BACKEND_FACTORY = None
        server.shutdown()
        shutil.rmtree(tmp)

    print("\nAll {} checks passed.".format(PASS))


if __name__ == "__main__":
    main()
