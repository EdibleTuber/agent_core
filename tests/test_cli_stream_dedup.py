"""The REPL must not render a streamed turn's text twice.

On a reasoning=off text-only turn the agent streams StreamChunkMessage tokens
(printed live) and then emits a final ResponseMessage carrying the SAME joined
text. The old loop printed both -> the whole answer appeared twice. _TurnPrinter
suppresses the final ResponseMessage's text when it merely repeats what was
already streamed, printing only the newline that closes the streamed line.
Non-streamed turns (reasoning=on -> a lone ResponseMessage) are unaffected.
"""
from agent_core.adapters.cli import _TurnPrinter, _default_format
from agent_core.protocol import (
    ErrorMessage,
    ResponseMessage,
    StreamChunkMessage,
    ThinkingChunkMessage,
    ToolProgressMessage,
)


class _NullRenderer:
    """format_message returns None for everything -> default formatting (PARE)."""
    def splash(self) -> str:
        return ""

    def format_message(self, msg) -> str | None:
        return None


def _tp():
    return _TurnPrinter(_NullRenderer())


def test_streamed_then_duplicate_response_prints_text_once():
    tp = _tp()
    a = tp.emit(StreamChunkMessage(token="hello "))
    b = tp.emit(StreamChunkMessage(token="world"))
    r = tp.emit(ResponseMessage(text="hello world"))
    assert a == ("hello ", "")          # streamed live, no newline
    assert b == ("world", "")
    assert r == ("", "\n")              # duplicate suppressed: newline only


def test_response_without_streaming_prints_full_text():
    tp = _tp()
    r = tp.emit(ResponseMessage(text="the answer"))
    assert r == ("the answer", "\n")   # reasoning=on path: single print


def test_streamed_then_divergent_response_is_not_suppressed():
    """If the final ResponseMessage differs from the stream, print it (no data loss)."""
    tp = _tp()
    tp.emit(StreamChunkMessage(token="partial"))
    r = tp.emit(ResponseMessage(text="completely different final"))
    assert r == ("\ncompletely different final", "\n")   # on its own line


def test_error_after_streaming_is_printed():
    tp = _tp()
    tp.emit(StreamChunkMessage(token="working..."))
    r = tp.emit(ErrorMessage(error="boom"))
    assert r[0] == "\n" + _default_format(ErrorMessage(error="boom"))
    assert r[1] == "\n"


def test_new_turn_resets_stream_state():
    """A fresh _TurnPrinter per turn: a lone ResponseMessage prints in full."""
    tp1 = _tp()
    tp1.emit(StreamChunkMessage(token="turn one"))
    tp1.emit(ResponseMessage(text="turn one"))     # suppressed
    tp2 = _tp()                                     # next turn, fresh state
    r = tp2.emit(ResponseMessage(text="turn one"))  # same text, but not streamed now
    assert r == ("turn one", "\n")                 # printed, not suppressed


# -- thinking ---------------------------------------------------------------

_TOOL = ToolProgressMessage(tool="grep", arguments={})


def _emit(msgs, **kw):
    tp = _TurnPrinter(_NullRenderer(), **kw)
    return [tp.emit(m) for m in msgs]


def test_thinking_is_labelled_once_and_the_answer_starts_a_new_line():
    assert _emit([ThinkingChunkMessage("a"), ThinkingChunkMessage("b"),
                  StreamChunkMessage("x")]) == [
        ("[thinking] a", ""), ("b", ""), ("\nx", "")]


def test_hidden_thinking_prints_only_the_label():
    assert _emit([ThinkingChunkMessage(), StreamChunkMessage("x")]) == [
        ("[thinking] ", ""), ("\nx", "")]


def test_a_tool_line_does_not_join_the_text_before_it():
    text, end = _emit([StreamChunkMessage("hi"), _TOOL])[-1]
    assert text.startswith("\n  [grep")
    assert end == "\n"


def test_thinking_is_labelled_again_after_a_tool():
    out = _emit([ThinkingChunkMessage("a"), _TOOL, ThinkingChunkMessage("c")])
    assert out[1][0].startswith("\n  [grep")
    assert out[2] == ("[thinking] c", "")


def test_thinking_after_text_starts_a_new_line():
    assert _emit([StreamChunkMessage("hi"), ThinkingChunkMessage("a")])[-1] == (
        "\n[thinking] a", "")


def test_thinking_is_not_part_of_the_duplicate_check():
    assert _emit([ThinkingChunkMessage("a"), StreamChunkMessage("hi"),
                  ResponseMessage(text="hi")])[-1] == ("", "\n")


def test_each_dim_chunk_resets_the_terminal():
    assert _emit([ThinkingChunkMessage("a"), ThinkingChunkMessage("b"),
                  StreamChunkMessage("x")], dim=True) == [
        ("\x1b[2m[thinking] a\x1b[0m", ""), ("\x1b[2mb\x1b[0m", ""), ("\nx", "")]
