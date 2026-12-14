"""Text fidelity through the CLI and the single and batched OCR routes, without model weights."""

import json
from pathlib import Path

from PIL import Image
import pytest

from fast_ocr import FastOCR, cli
from fast_ocr.markdown_struct import validate_markdown
from fast_ocr.table_qa import render_plain_tables
from fast_ocr.types import OCRResult


LEDGER = (
    "Lamp supply ledger\n"
    "<table><thead><tr><th>Description</th><th>Code</th><th>Quantity</th></tr></thead><tbody>"
    "<tr><td>Glass lens</td><td>0007</td><td>12</td></tr>"
    "<tr><td>Wick</td><td>0012</td><td>6</td></tr>"
    "<tr><td>Brass cap</td><td>0100</td><td>3</td></tr></tbody></table>"
)
PLAIN = "Lamp supply ledger\nDescription\tCode\tQuantity\nGlass lens\t0007\t12\nWick\t0012\t6\nBrass cap\t0100\t3"
MERGED = '<table><tr><td colspan="2">Private cell</td></tr></table>'


def _page(text: str, page_index: int = 0, **kwargs) -> OCRResult:
    return OCRResult(text=text, raw_text=text, page_index=page_index, output_format="text",
                     backend_used="ovis:fixture", **kwargs)


def test_plain_tables_preserve_literals_empty_fields_and_order() -> None:
    prose = "Keep <field>, <table-name>, <td-id>, x<th and y>2, 3 < 9 and 9 > 3.\n"
    html = "<table><tr><td>café</td><td></td><td>&lt;123&gt;</td></tr></table>"
    gfm = "| Alias | Value |\n| --- | --- |\n| A\\|B | -001.50 |\n| C:\\data | +02 |\n"
    source = prose + html + "\n" + gfm + "End."
    result = render_plain_tables(_page(source))
    assert result.text == prose + "café\t\t<123>\nAlias\tValue\nA|B\t-001.50\nC:\\data\t+02\nEnd."
    assert result.initial_raw_text == result.raw_text == source and result.complete
    assert result.metadata["plain_text"]["tables"] == 2
    assert render_plain_tables(_page(prose)).text == prose
    assert render_plain_tables(result) is result
    for fmt in ("markdown", "raw"):
        original = OCRResult(text=source, raw_text=source, output_format=fmt, backend_used="ovis:fixture")
        assert render_plain_tables(original) is original


@pytest.mark.parametrize(("source", "rows"), [
    ("| Qty |\n| --- |\n| 0007 |", "Qty\n0007"),
    ("|A|B|\n|-|-|\n|1|2|", "A\tB\n1\t2"),
    ("|A|B|\n|:-|-:|\n|1|2|", "A\tB\n1\t2"),
    ("Name | Symbol\n--- | ---\nX | " + r"\|", "Name\tSymbol\nX\t|"),
    ("Name | Symbol\n--- | ---\nX | " + r"\||", "Name\tSymbol\nX\t|"),
    ("Name | Symbol\n--- | ---\nX | " + r"\\|", "Name\tSymbol\nX\t" + r"\\"),
    ("Name | Symbol\n--- | ---\nX | " + r"\\\\|", "Name\tSymbol\nX\t" + r"\\\\"),
])
def test_short_markdown_separators_and_single_columns_render_as_text(source, rows) -> None:
    result = render_plain_tables(_page(source))
    assert result.complete and result.text == rows and result.raw_text == source
    assert result.metadata["plain_text"]["tables"] == 1


@pytest.mark.parametrize("source", [
    MERGED,
    "<table><tr><td rowspan='2'>A</td></tr></table>",
    "<table><tr><td>1</td></tr><tr><td>2</td><td>3</td></tr></table>",
    "<table><tr><td>X<br>Y</td></tr></table>",
    "<table><tr><td>1</tr></table>",
    "Before <td rowspan=2>unfinished",
    "Before <table",
    "a | b | c\n--- | ---\n1 | 2",
    "a | b\n--- | ---\n1 | 2 | 3",
])
def test_unrepresentable_grid_is_disclosed_without_losing_raw_text(source) -> None:
    result = render_plain_tables(_page(source))
    assert result.text == "" and result.raw_text == source
    assert result.finish_reason == "unsupported_format" and not result.complete
    assert result.metadata["plain_text"]["status"] == "unsupported"
    assert result.metadata["plain_text"]["reason"]


def test_selected_retry_preserves_its_pre_continuation_read() -> None:
    result = _page("truncated", finish_reason="length").replaced_by(
        _page("re-read\ncontinued", initial_raw_text="re-read"), "retry_uncropped",
    )
    assert result.initial_raw_text == "truncated"
    assert result.metadata["selected_initial_raw_text"] == "re-read"
    assert result.raw_text == "re-read\ncontinued" and result.complete


class _LedgerReads:
    def ocr_image(self, src, *, page_index, output_format):
        if output_format == "markdown":
            raw = LEDGER[:-8] if Path(src).stem == "cut" else LEDGER
            return OCRResult(
                text=raw, raw_text=raw, backend_used="ovis:fixture", page_index=page_index,
                markdown_validation=validate_markdown(raw),
            )
        assert output_format == "text"
        if Path(src).stem == "merged":
            return _page(MERGED, page_index)
        if Path(src).stem == "cut":
            return _page(LEDGER[:-8], page_index, finish_reason="length")
        first = _page("partial read", page_index, finish_reason="length", cropped_box_px=(1, 2, 10, 11))
        return first.replaced_by(_page(LEDGER, page_index), "retry_uncropped")

    def ocr_images(self, sources, *, page_indices, output_format):
        return [self.ocr_image(src, page_index=i, output_format=output_format)
                for src, i in zip(sources, page_indices, strict=True)]


def test_ledger_cli_single_batch_and_truncated_json(tmp_path, monkeypatch, capsys) -> None:
    paths = [tmp_path / f"{name}.png" for name in ("ledger", "merged", "cut")]
    for path in paths:
        Image.new("RGB", (16, 16), "white").save(path)
    monkeypatch.setattr(cli, "FastOCR", lambda **kwargs: FastOCR(ovis_engine=_LedgerReads(), **kwargs))
    with FastOCR(backend="ovis", output_format="text", ovis_engine=_LedgerReads()) as pipe:
        assert pipe.ocr_image(paths[0], page_index=4).text == PLAIN

    options = ["--backend", "ovis", "--scenario", "verbatim-transcription", "--json"]
    assert cli.main(["run", str(paths[0]), *options]) == 0
    single, = json.loads(capsys.readouterr().out)["results"]
    assert single["text"] == PLAIN and single["raw_text"] == LEDGER
    assert single["complete"] and single["initial_raw_text"] == "partial read"
    attempt, = single["attempts"]
    assert attempt["cropped_box_px"] == [1, 2, 10, 11] and not attempt["selected"]
    assert attempt["finish_reason"] == "length" and not attempt["complete"]

    output = tmp_path / "pages.json"
    assert cli.main(["run", *map(str, paths), *options, "--out", str(output)]) == 2
    captured = capsys.readouterr()
    assert "merged table cells" in captured.err and "Private cell" not in captured.err
    records = json.loads(captured.out)["results"]
    assert records == json.loads(output.read_text())["results"]
    assert [page["input"] for page in records] == list(map(str, paths))
    assert [page["page_index"] for page in records] == [0, 1, 2]
    good, merged, cut = records
    assert good == single
    assert merged["raw_text"] == MERGED and merged["finish_reason"] == "unsupported_format"
    assert cut["raw_text"] == LEDGER[:-8] and cut["finish_reason"] == "length"
    assert all(not page["complete"] and not page["text"] for page in (merged, cut))

    transcript = tmp_path / "transcript.txt"
    transcript.write_text("prior result")
    assert cli.main(["run", str(paths[2]), *options[:-1], "--out", str(transcript)]) == 2
    assert transcript.read_text() == "prior result"
    assert capsys.readouterr().out == ""

    directory = tmp_path / "transcripts"
    assert cli.main(["run", *map(str, paths), *options[:-1], "--out", f"{directory}/"]) == 2
    errors = capsys.readouterr().err
    assert "merged.png" in errors and "cut.png" in errors and "ledger.png" not in errors
    assert list(directory.iterdir()) == [directory / "ledger.txt"]
    assert (directory / "ledger.txt").read_text() == PLAIN


def test_incomplete_markdown_keeps_status_evidence_and_skips_transcript(tmp_path, monkeypatch, capsys) -> None:
    path = tmp_path / "cut.png"
    Image.new("RGB", (16, 16), "white").save(path)
    monkeypatch.setattr(cli, "FastOCR", lambda **kwargs: FastOCR(ovis_engine=_LedgerReads(), **kwargs))
    output = tmp_path / "markdown"
    output.mkdir()
    assert cli.main(["run", str(path), "--backend", "ovis", "--json", "--out", str(output)]) == 2
    captured = capsys.readouterr()
    assert "cut.png" in captured.err and "invalid_markdown" in captured.err
    assert "Glass lens" not in captured.err and not (output / "cut.md").exists()
    record, = json.loads((output / "results.json").read_text())["results"]
    assert record == json.loads(captured.out)["results"][0]
    assert record["finish_reason"] == "stop" and not record["complete"]
    assert record["incomplete_reason"] == "invalid_markdown"
    assert record["raw_text"] == LEDGER[:-8]
    assert not record["markdown_validation"]["html_tables_balanced"]
    assert record["markdown_validation"]["errors"]

    advisory = validate_markdown(LEDGER, allow_html_tables=False)
    assert advisory.errors == ("unexpected_raw_html_table",)
    assert OCRResult(text=LEDGER, raw_text=LEDGER, backend_used="ovis:fixture", markdown_validation=advisory).complete


def test_parquet_retains_evidence_and_rejects_parseable_truncation(tmp_path, monkeypatch) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    source = tmp_path / "records.parquet"
    output = tmp_path / "recognized.parquet"
    pq.write_table(pa.table({"image_path": ["record.png", None], "pdf_path": [None, "invoice.pdf"]}), source)
    partial = _page('{"amount": 50}', finish_reason="length")
    retry = partial.replaced_by(_page('{"amount": 150}'), "retry_uncropped")
    with FastOCR(backend="ovis", ovis_engine=_LedgerReads()) as pipe:
        monkeypatch.setattr(pipe, "ocr_images", lambda *_a, **_kw: [partial])
        monkeypatch.setattr(pipe, "ocr_pdf", lambda *_a, **_kw: [retry, _page("{}", page_index=1)])
        summary = pipe.ocr_parquet(source, output)
    assert summary["valid_rows"] == 1
    data = pq.read_table(output).to_pydict()
    assert data["ocr_valid"] == [False, True]
    first, second = [json.loads(record)["page_evidence"] for record in data["metadata_json"]]
    assert not first[0]["complete"] and first[0]["finish_reason"] == "length"
    assert [entry["page_index"] for entry in second] == [0, 1]
    assert second[0]["initial_raw_text"] == second[0]["attempts"][0]["raw_text"] == partial.raw_text
