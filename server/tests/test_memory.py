"""Conversation memory: the answer model sees the conversation, kept apart from the evidence it may cite.
"""


from backend import rag
from tests.fakes import FakeProvider, answer_reply
from utils import config, prompts

HISTORY = [
    {"question": "How many days of annual leave do employees get?",
     "answer": "Full-time employees accrue 25 days a year [1]."},
    {"question": "And how many can be carried over?",
     "answer": "Up to five days [1]."},
]


def recorder():
    return FakeProvider(answer_reply("answer"))


def test_the_retrieval_path_receives_the_conversation():
    provider = recorder()
    rag.answer("Where does that figure come from?", [], provider=provider, history=HISTORY)
    assert "25 days a year" in provider.prompts[0][1], "the answer had no idea what was asked"


def test_the_conversation_is_kept_out_of_the_excerpts():
    """Run together, a model cites the transcript as though it were a source."""
    built = rag.build_prompt("Where does that come from?", [], HISTORY)
    conversation = built.index("Conversation so far")
    excerpts = built.index("Here are the source excerpts")
    assert conversation < excerpts
    assert "---" in built[conversation:excerpts], "the two blocks are not separated"


def test_the_prompt_forbids_citing_the_conversation():
    system = prompts.rag_system()
    assert "not evidence" in system.lower()
    assert "never cite it" in system.lower()


def test_the_prompt_gives_the_closest_cited_information_and_never_extrapolates():
    """Owner's choice (2026-12-01): rather than decline, give the nearest period
    or item the excerpts hold, labelled as such, with the gap in decline_reason;
    never a figure made up for the period asked about."""
    system = " ".join(prompts.rag_system().lower().split())
    assert "closest relevant information" in system
    assert "names its own period" in system
    assert "never estimate, project or extrapolate" in system


def test_no_conversation_means_no_empty_heading():
    """An empty 'Conversation so far:' invites the model to invent one."""
    built = rag.build_prompt("What is the leave allowance?", [])
    assert "Conversation so far" not in built


def test_only_the_recent_turns_are_carried():
    """Memory is a window; an unbounded transcript crowds out the excerpts."""
    long_history = [
        {"question": f"question {n}", "answer": f"answer {n}"} for n in range(20)
    ]
    built = rag.build_prompt("and now?", [], long_history)
    assert "question 19" in built
    assert "question 0" not in built, "the whole transcript was pasted in"
    assert built.count("User:") == config.HISTORY_TURNS


def test_a_long_answer_is_trimmed_in_the_recap():
    """The gist resolves a pronoun; the full text would crowd out the sources."""
    verbose = [{"question": "explain", "answer": "word " * 500}]
    built = rag.build_prompt("and why?", [], verbose)
    assert len(built) < 3000, "an old answer was pasted in whole"


def test_the_direct_path_still_gets_history_too():
    provider = recorder()
    rag.direct_answer("and why is that?", HISTORY, provider=provider)
    assert "25 days a year" in provider.prompts[0][1]


def test_history_does_not_leak_into_the_system_prompt():
    """The contract is fixed text; the conversation belongs in the user turn."""
    provider = recorder()
    rag.answer("q", [], provider=provider, history=HISTORY)
    assert "25 days a year" not in provider.prompts[0][0]
