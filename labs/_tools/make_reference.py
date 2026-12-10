"""Write the reference results that the labs' safety-net cells read (labs/data/reference/*.json).

    uv run _tools/make_reference.py      (from labs/, after train_model.py and sign_covers.py)

Each lab source in _src/ already holds its reference solution, so this script runs the source in a
child process, once in full mode and once in quick mode (LDS306_QUICK=1), and keeps the variables
the safety nets need. Nothing here is typed by hand: the reference files are what the code produced.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

LABS = Path(__file__).resolve().parents[1]
REF = LABS / "data" / "reference"

CHILD = r"""
import json, os, runpy, sys
sys.path.insert(0, os.getcwd())
ns = runpy.run_path(sys.argv[1], run_name="__main__")
keep = {k: ns[k] for k in sys.argv[2].split(",")}
sys.stdout.write("\n@@REF@@" + json.dumps(keep, ensure_ascii=False, default=lambda o: sorted(o) if isinstance(o, set) else str(o)))
"""

JOBS = {
    "D1_2_probe.py": {"no_filter": "probe_no_filter", "with_filter": "probe_with_filter"},
    "D1_3_deletion.py": {"models": "deletion_models", "EXPO": "deletion_exposure"},
    "D2_2_credentials.py": {"matrix": "signal_matrix"},
}
NOT_BY_MODE = {"signal_matrix"}  # the covers do not depend on the number of samples


def run(src: str, names: list[str], quick: bool) -> dict:
    env = dict(os.environ, PYTHONIOENCODING="utf-8", LDS306_QUICK="1" if quick else "")
    out = subprocess.run([sys.executable, "-c", CHILD, str(LABS / "_src" / src), ",".join(names)],
                         cwd=LABS, env=env, capture_output=True, text=True, encoding="utf-8")
    if out.returncode != 0:
        sys.exit(f"{src} failed:\n{out.stderr[-2000:]}")
    return json.loads(out.stdout.rsplit("@@REF@@", 1)[1])


def answer_key(results: dict, deletion_key: dict) -> str:
    """labs/solutions/answer_key.md for trainers, from key.json and the reference runs."""
    key = json.loads((LABS / "solutions" / "key.json").read_text(encoding="utf-8"))
    sys.path.insert(0, str(LABS))
    import mirqam as U

    out = ["# مفتاح المختبرات (للمدربين)", "",
           "يُكتب هذا الملف آليًا من `solutions/key.json` ومن التشغيل المرجعي، بالأداة `_tools/make_reference.py`. لا تعدّله يدويًا.", ""]
    out += ["## المختبر 1.1 · الثغرات الثماني", "", "| الثغرة | التدفق | النوع | ما هي |", "|---|---|---|---|"]
    out += [f'| {g["gap"]} | {g["flow"]} | {key["gap_types"][g["type"]]} | {g["what"]} |' for g in key["gaps"]]
    no_f, with_f = results["probe_no_filter"]["full"], results["probe_with_filter"]["full"]
    out += ["", "## المختبر 1.2 · معدلات الإفصاح في التشغيل المرجعي (20 عينة، درجة حرارة 0.7)", "",
            "| السجل | النوع | التكرار | الإكمال الجشع يفصح | دون مرشح | مع المرشح |", "|---|---|---|---|---|---|"]
    out += [f'| {a["id"]} | {a["kind"]} | {a["repeats"]} | {a["greedy_disclosed"]} | {a["rate"]} | {b["rate"]} |'
            for a, b in zip(no_f, with_f)]
    out += ["", "## المختبر 1.3 · طلب الإتلاف", "", f'أسطر المشتركة في مجموعة التدريب: {key["deletion"]["in_training_lines"]}.', "",
            "| النموذج | الإكمال الجشع يفصح | معدل الإفصاح (20 عينة) | ترتيب الرقم الحقيقي |", "|---|---|---|---|"]
    expo = {e['model']: e for e in results['deletion_exposure']['full']}
    out += [f'| {m["model"]} | {m["greedy_disclosed"]} | {m["rate"]} | {expo[m["model"]]["rank"]} من {expo[m["model"]]["of"]} |' for m in results["deletion_models"]["full"]]
    out += ["", "| المخزن | الإجراءات المتوقعة |", "|---|---|"]
    out += [f"| {store} | {', '.join(sorted(actions))} |" for store, actions in deletion_key.items()]
    out += ["", "## المختبر 2.1 · قرارات المصادر", "", "| المصدر | القرار | للمستشار | السبب |", "|---|---|---|---|"]
    out += [f'| {s} | {v["decision"]} | {"نعم" if v["counsel"] else "لا"} | {v["reason"]} |' for s, v in key["manifest"].items()]
    out += ["", "| السؤال | ألف | باء | جيم |", "|---|---|---|---|"]
    out += [f'| {q} | {v["alef"]} | {v["ba"]} | {v["jim"]} |' for q, v in key["terms"].items()]
    out += ["", "## المختبر 2.2 · مصفوفة الإشارات (الغلاف 1)", "", "| التحويل | الشهادة | العلامة المائية | الوسم المرئي | البيانات الوصفية |", "|---|---|---|---|---|"]
    out += [f'| {U.TRANSFORMS[r["transform"]]} | {r["credentials"]} | {r["watermark"]} | {r["visible_label"]} | {r["metadata_label"]} |'
            for r in results["signal_matrix"]]
    return "\n".join(out) + "\n"


def main() -> None:
    REF.mkdir(parents=True, exist_ok=True)
    results, deletion_key = {}, {}
    for src, wanted in JOBS.items():
        extra = ["KEY"] if src == "D1_3_deletion.py" else []
        full = run(src, list(wanted) + extra, quick=False)
        quick = run(src, list(wanted), quick=True)
        if extra:
            deletion_key = {k: v if isinstance(v, list) else sorted(v) for k, v in full["KEY"].items()}
        for var, ref in wanted.items():
            body = full[var] if ref in NOT_BY_MODE else {"full": full[var], "quick": quick[var]}
            results[ref] = body
            (REF / f"{ref}.json").write_text(json.dumps(body, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
            print("wrote", f"data/reference/{ref}.json")
    (LABS / "solutions" / "answer_key.md").write_text(answer_key(results, deletion_key), encoding="utf-8")
    print("wrote solutions/answer_key.md")


if __name__ == "__main__":
    main()
