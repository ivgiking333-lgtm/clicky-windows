import asyncio
import json
from types import SimpleNamespace

import pytest

from drawing import validate_scene, example_scene, expression, wireframe
from response_blocks import ResponseBlocks
from audio.narration import SentenceBuffer


@pytest.mark.parametrize("source", ["__import__('os').system('x')", "x.__class__", "[x for x in range(100)]", "2**1000", "open('secret')"])
def test_graph_does_not_execute_model_code(source):
    with pytest.raises((ValueError, SyntaxError)):
        expression(source, 1)


def test_math_and_mesh():
    assert expression("sin(pi/2) + x**2", 2) == pytest.approx(5)
    points, edges = wireframe("cube", .5, .3)
    assert len(points) == 8 and len(edges) == 12
    assert all(0 <= a < 8 and 0 <= b < 8 for a, b in edges)
    assert validate_scene(example_scene())["version"] == 1


def test_split_structured_response_never_speaks_json():
    source = 'Here is a cube.\n```clicky-scene\n' + json.dumps(example_scene()) + '\n```\nTry dragging it.'
    parser, visible, blocks = ResponseBlocks(), [], []
    for character in source:
        text, found = parser.feed(character)
        visible.append(text)
        blocks.extend(found)
    visible.append(parser.finish())
    assert "".join(visible) == "Here is a cube.\n\nTry dragging it."
    assert len(blocks) == 1 and blocks[0][0] == "scene"


def test_incomplete_scene_is_refused():
    parser = ResponseBlocks()
    parser.feed('```clicky-scene\n{"version":1')
    with pytest.raises(ValueError):
        parser.finish()


def test_sentence_buffer_preserves_tags():
    buffer = SentenceBuffer()
    assert buffer.feed("Look here. [CIRCLE:20,30,40] ") == []
    assert buffer.feed("Next explanation.") == ["Look here. [CIRCLE:20,30,40]"]
    assert buffer.finish() == ["Next explanation."]


def test_native_canvas_renders_and_rotates(qt_app, tmp_path):
    from ui.drawing_board import DrawingBoard
    board = DrawingBoard(example_scene())
    board.show()
    qt_app.processEvents()
    image = board.canvas.grab()
    assert image.width() >= 480 and not image.isNull()
    assert image.save(str(tmp_path / "sketch.png"))
    before = board.canvas.yaw
    board._rotate()
    assert board.canvas.yaw > before
    board.close()


