"""Label answers by hand for the judge's calibration (ROADMAP 7.5).

  streamlit run evaluation/label_app.py

One answer at a time, blind: no judge grade and no verdict is shown. Each label is written to
evaluation/faithfulness_labels.jsonl as soon as it is given, so the page can be closed and opened again.
"""

from __future__ import annotations

import html
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # server/, when run by streamlit

import streamlit as st  # noqa: E402

from evaluation import calibration as cal  # noqa: E402
from evaluation.verification import load_run  # noqa: E402

RULE = """**Faithful** means every statement in the answer is supported by the passages below, or by the
calculator's lines worked out from them. A figure, unit, period, company or direction that the passages do not
give makes it **not faithful**, and so does anything the passages do not say at all. Whether the passage is the one
the claim cites does not matter here (the judge reads all the passages too); a well-supported claim that cites the
wrong number is still faithful. Use **Unsure** when you cannot tell: it is left out of the kappa."""


@st.cache_data
def loaded():
    result, records = load_run(cal.RUN)
    sample = cal.load_sample()
    return sample, {i: cal.view(records[i]) for i in sample["cases"]}


def marked(text: str) -> str:
    """A passage, escaped, with its figures in bold so the eye finds them."""
    return re.sub(r"(\$?\(?\d[\d,]*(?:\.\d+)?\)?%?)", r"<b>\1</b>", html.escape(html.unescape(text))).replace("\n", "<br>")


def main() -> None:
    st.set_page_config(page_title="7.5 labels", layout="wide")
    sample, views = loaded()
    cases = sample["cases"]
    done = cal.labels()
    by = st.sidebar.text_input("Your name", value=st.session_state.get("by", ""))
    st.session_state["by"] = by
    left = [i for i in cases if i not in done]
    st.sidebar.progress((len(cases) - len(left)) / len(cases), f"{len(cases) - len(left)} of {len(cases)} labelled")
    jump = st.sidebar.selectbox("Answer", cases, index=cases.index(left[0]) if left else 0,
                                format_func=lambda i: f"{'✓ ' if i in done else ''}{cases.index(i) + 1}. {i}")
    st.sidebar.markdown(RULE)

    case_id = jump
    view = views[case_id]
    st.markdown(f"#### {cases.index(case_id) + 1} of {len(cases)}: {html.escape(view['question'])}")
    cited = sorted({n for c in view["claims"] for n in c["citations"]})
    st.markdown("**The answer**")
    for k, claim in enumerate(view["claims"], start=1):
        st.markdown(f"{k}. {claim['text']}  \n<span style='color:gray'>cites {', '.join(map(str, claim['citations'])) or 'nothing'}</span>",
                    unsafe_allow_html=True)
    if view["worked"]:
        st.markdown("**What the calculator worked out**")
        for line in view["worked"]:
            st.code(line, language=None)

    st.markdown("**The passages it cites**")
    for n in cited:
        if 1 <= n <= len(view["contexts"]):
            with st.expander(f"[{n}]", expanded=True):
                st.markdown(marked(view["contexts"][n - 1]), unsafe_allow_html=True)
    with st.expander(f"The other {len(view['contexts']) - len(cited)} passages it was given"):
        for n, text in enumerate(view["contexts"], start=1):
            if n not in cited:
                st.markdown(f"**[{n}]** " + marked(text), unsafe_allow_html=True)
                st.divider()

    current = done.get(case_id, {})
    note = st.text_input("Note (optional): which statement, and why", value=current.get("note", ""), key=f"note-{case_id}")
    if current:
        st.info(f"Labelled **{current['label']}** by {current.get('by', '?')} on {current.get('on', '?')}")
    columns = st.columns(3)
    for column, label in zip(columns, cal.LABELS):
        if column.button(label.capitalize(), key=f"{label}-{case_id}", use_container_width=True,
                         type="primary" if current.get("label") == label else "secondary", disabled=not by.strip()):
            cal.save_label(case_id, label, by.strip(), note)
            st.rerun()
    if not by.strip():
        st.caption("Type your name in the sidebar to label.")


main()
