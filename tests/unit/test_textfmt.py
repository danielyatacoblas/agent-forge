from __future__ import annotations

import pytest

from agent_forge.textfmt import plain_text, print_answer


@pytest.mark.parametrize(
    ("markdown", "plain"),
    [
        ("El producto **MART-16** cuesta S/ 32.90", "El producto MART-16 cuesta S/ 32.90"),
        ("__bold__ and *italic* and `code`", "bold and italic and code"),
        ("## Horario\nSábado: 9:00", "Horario\nSábado: 9:00"),
        ("[docs](https://example.com)", "docs (https://example.com)"),
        ("- item one\n- item two", "- item one\n- item two"),
        ("2 * 3 * 4", "2 * 3 * 4"),
    ],
)
def test_plain_text(markdown: str, plain: str) -> None:
    assert plain_text(markdown) == plain


def test_print_answer_plain_when_not_a_tty(capsys: pytest.CaptureFixture[str]) -> None:
    print_answer("hay **14** unidades")
    assert capsys.readouterr().out == "hay 14 unidades\n"
    print_answer("hay **14** unidades", raw=True)
    assert capsys.readouterr().out == "hay **14** unidades\n"
