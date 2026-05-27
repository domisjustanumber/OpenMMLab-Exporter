"""Per-model reports: JSON data + HTML for browser viewing."""

from __future__ import annotations

import glob
import html
import os
import re


REPORT_STYLES = '''
body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
       max-width: 1200px; margin: 0 auto; padding: 20px; line-height: 1.45; color: #222; }
a { color: #1565c0; }
.report-nav { margin-bottom: 1.2em; font-size: 14px; }
table { border-collapse: collapse; width: 100%; margin: 12px 0; }
th, td { border: 1px solid #ddd; padding: 8px 10px; text-align: left; }
th { background: #f5f5f5; }
td.num, th.num { text-align: right; }
h1 { border-bottom: 2px solid #333; padding-bottom: 6px; }
h2 { border-bottom: 1px solid #ccc; padding-bottom: 4px; margin-top: 1.4em; }
h3 { margin-top: 1.1em; }
p { margin: 0.5em 0; }
ul { margin: 0.4em 0 0.8em 1.2em; }
code { background: #f4f4f4; padding: 1px 5px; border-radius: 3px; font-size: 0.92em; }
em { color: #555; }
.verdict-pass { color: #2e7d32; font-weight: bold; }
.verdict-fail { color: #c62828; font-weight: bold; }
th.sortable-h { cursor: pointer; user-select: none; }
th.sortable-h:hover { background: #eee; }
th.sortable-h[data-sort-dir] { background: #e3e3e3; }
'''


def report_base_path(path: str) -> str:
    """Strip .json / .html / .md to get the report stem (e.g. .../report_quick)."""
    base, ext = os.path.splitext(path)
    if ext.lower() in ('.json', '.html', '.md'):
        return base
    return path


def json_path_for(report_path: str) -> str:
    return report_base_path(report_path) + '.json'


def html_path_for(report_path: str) -> str:
    return report_base_path(report_path) + '.html'


def _inline(text: str) -> str:
    s = html.escape(text)
    s = re.sub(r'\*\*(.+?)\*\*', lambda m: _wrap_verdict(m.group(1)), s)
    # Only treat _emphasis_ as italic when underscores are not part of identifiers (e.g. model names).
    s = re.sub(r'(?<![a-zA-Z0-9])_(.+?)_(?![a-zA-Z0-9])', r'<em>\1</em>', s)
    s = re.sub(r'`([^`]+)`', r'<code>\1</code>', s)
    return s


def _wrap_verdict(inner: str) -> str:
    esc = html.escape(inner)
    if inner == 'PASS':
        return f'<span class="verdict-pass">{esc}</span>'
    if inner == 'FAIL':
        return f'<span class="verdict-fail">{esc}</span>'
    return f'<strong>{esc}</strong>'


def _is_table_sep(line: str) -> bool:
    return bool(re.match(r'^\|[\s\-:|]+\|$', line.strip()))


def _parse_table_row(line: str) -> list[str]:
    parts = [p.strip() for p in line.strip().strip('|').split('|')]
    return parts


def _render_table(table_lines: list[str], sortable: bool = False) -> str:
    rows = []
    for line in table_lines:
        if _is_table_sep(line):
            continue
        rows.append(_parse_table_row(line))
    if not rows:
        return ''
    out = ['<table class="sortable">'] if sortable else ['<table>']
    for i, cells in enumerate(rows):
        tag = 'th' if i == 0 else 'td'
        out.append('<tr>')
        for cell in cells:
            num = tag == 'td' and (
                bool(re.match(r'^[\d.+\-—]+', cell))
                or cell.endswith('s')
                or 'MB' in cell
            )
            attr = ' class="num"' if num else ''
            out.append(f'<{tag}{attr}>{_inline(cell)}</{tag}>')
        out.append('</tr>')
    out.append('</table>')
    return '\n'.join(out)


def markdown_to_html_body(md: str) -> str:
    lines = md.splitlines()
    blocks: list[str] = []
    i = 0
    last_h2 = ''
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if stripped.startswith('## '):
            last_h2 = stripped[3:].strip()

        if stripped.startswith('|'):
            tbl = []
            while i < len(lines) and lines[i].strip().startswith('|'):
                tbl.append(lines[i])
                i += 1
            blocks.append(_render_table(tbl, sortable=(last_h2 == 'Results')))
            continue

        if stripped.startswith('### '):
            blocks.append(f'<h3>{_inline(stripped[4:])}</h3>')
            i += 1
            continue
        if stripped.startswith('## '):
            blocks.append(f'<h2>{_inline(stripped[3:])}</h2>')
            i += 1
            continue
        if stripped.startswith('# '):
            blocks.append(f'<h1>{_inline(stripped[2:])}</h1>')
            i += 1
            continue

        if stripped.startswith('- '):
            items = []
            while i < len(lines) and lines[i].strip().startswith('- '):
                items.append(f'<li>{_inline(lines[i].strip()[2:])}</li>')
                i += 1
            blocks.append('<ul>' + ''.join(items) + '</ul>')
            continue

        if not stripped:
            i += 1
            continue

        blocks.append(f'<p>{_inline(line)}</p>')
        i += 1

    return '\n'.join(blocks)


def _extract_title(md: str) -> str:
    for line in md.splitlines():
        s = line.strip()
        if s.startswith('# '):
            return s[2:].strip()
    return 'Model report'


def wrap_report_page(body_html: str, title: str, back_href: str | None = None) -> str:
    nav = ''
    if back_href:
        nav = f'<p class="report-nav"><a href="{html.escape(back_href)}">&larr; Back to summary</a></p>'
    safe_title = html.escape(title)
    return (
        '<!DOCTYPE html>\n<html><head><meta charset="utf-8">\n'
        f'<title>{safe_title}</title>\n<style>{REPORT_STYLES}</style>\n'
        '</head><body>\n'
        f'{nav}{body_html}\n</body></html>\n'
    )


def write_html_for_markdown(md_path: str, back_href: str | None = None) -> str:
    """Render companion .html from an existing .md report. Returns html path."""
    with open(md_path, encoding='utf-8') as f:
        md = f.read()
    html_path = html_path_for(md_path)
    page = wrap_report_page(
        markdown_to_html_body(md),
        _extract_title(md),
        back_href=back_href,
    )
    with open(html_path, 'w', encoding='utf-8') as f:
        f.write(page)
    _write_html_with_sort(page, html_path)
    return html_path


def _write_html_with_sort(page: str, html_path: str) -> None:
    if 'class="sortable"' in page and '</body>' in page:
        page = page.replace('</body>', append_sort_script_html() + '\n</body>', 1)
    with open(html_path, 'w', encoding='utf-8') as f:
        f.write(page)


def append_sort_script_html() -> str:
    """Client-side click-to-sort (same behavior as summary page)."""
    return '''<script>
(function () {
  function cellSortKey(cell) {
    if (!cell) return "";
    var raw = cell.getAttribute("data-sort-value");
    if (raw !== null && raw !== "") {
      var n = parseFloat(raw);
      if (!isNaN(n)) return n;
      return String(raw).toLowerCase();
    }
    return (cell.textContent || "").trim().toLowerCase();
  }
  function setHeaderLabel(th, dir) {
    var label = th.getAttribute("data-sort-label") || th.textContent.replace(/ [\\u25b2\\u25bc]$/, "").trim();
    if (!th.getAttribute("data-sort-label")) th.setAttribute("data-sort-label", label);
    var arrow = dir === "asc" ? "\\u25b2" : dir === "desc" ? "\\u25bc" : "";
    th.textContent = label + (arrow ? " " + arrow : "");
  }
  document.querySelectorAll("table.sortable").forEach(function (table) {
    var headerRow = table.rows[0];
    if (!headerRow) return;
    Array.from(headerRow.cells).forEach(function (th, colIndex) {
      th.classList.add("sortable-h");
      th.setAttribute("title", "Click to sort");
      th.addEventListener("click", function () {
        var prevDir = th.getAttribute("data-sort-dir");
        var dir = prevDir === "asc" ? "desc" : "asc";
        Array.from(headerRow.cells).forEach(function (h) {
          h.removeAttribute("data-sort-dir");
          setHeaderLabel(h, null);
        });
        th.setAttribute("data-sort-dir", dir);
        setHeaderLabel(th, dir);
        var rows = Array.from(table.rows).slice(1);
        rows.sort(function (a, b) {
          var av = cellSortKey(a.cells[colIndex]);
          var bv = cellSortKey(b.cells[colIndex]);
          var cmp = 0;
          if (typeof av === "number" && typeof bv === "number") cmp = av - bv;
          else cmp = String(av).localeCompare(String(bv));
          if (av === "" && bv !== "") return 1;
          if (av !== "" && bv === "") return -1;
          return dir === "asc" ? cmp : -cmp;
        });
        rows.forEach(function (row) { table.appendChild(row); });
      });
    });
  });
})();
</script>'''


def _columns_from_document(doc: dict) -> list[tuple]:
    return [(c['key'], c['header'], c.get('decimals')) for c in doc.get('columns', [])]


def render_report_html_body(doc: dict) -> str:
    """HTML body for a report JSON document."""
    from report_table import format_results_html_table

    title = doc.get('title', 'Model report')
    ts = doc.get('run_timestamp', '')
    ts_html = f'<p><em>Run: {html.escape(ts)}</em></p>\n' if ts else ''
    columns = _columns_from_document(doc)
    rows = doc.get('rows', [])
    body = [
        f'<h1>{html.escape(title)}</h1>',
        ts_html,
        '<h2>Results</h2>',
        format_results_html_table(rows, columns),
    ]
    extra = doc.get('extra_sections_md', '')
    if extra:
        body.append(markdown_to_html_body(extra))
    return '\n'.join(body)


def write_report_html(json_path: str, doc: dict, back_href: str | None = None) -> str:
    """Render companion .html from report JSON. Returns html path."""
    html_path = html_path_for(json_path)
    title = doc.get('title', 'Model report')
    nav = ''
    if back_href:
        nav = f'<p class="report-nav"><a href="{html.escape(back_href)}">&larr; Back to summary</a></p>'
    page = (
        '<!DOCTYPE html>\n<html><head><meta charset="utf-8">\n'
        f'<title>{html.escape(title)}</title>\n<style>{REPORT_STYLES}</style>\n'
        '</head><body>\n'
        f'{nav}{render_report_html_body(doc)}\n</body></html>\n'
    )
    _write_html_with_sort(page, html_path)
    return html_path


def write_model_report(
    report_path: str,
    title: str,
    result_rows: list[dict],
    result_columns: list[tuple],
    extra_sections: list[str] | None = None,
    back_href: str | None = None,
) -> str:
    """Write per-model report as JSON + HTML (no markdown). Returns json path."""
    from report_table import build_report_document, write_report_json

    json_path = json_path_for(report_path)
    doc = build_report_document(title, result_rows, result_columns, extra_sections)
    write_report_json(json_path, doc)
    write_report_html(json_path, doc, back_href=back_href)
    return json_path


def write_markdown_report(md_path: str, markdown: str, back_href: str | None = None) -> str:
    """Write .md report and companion .html. Returns md path."""
    os.makedirs(os.path.dirname(md_path) or '.', exist_ok=True)
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write(markdown)
    html_path = html_path_for(md_path)
    page = wrap_report_page(
        markdown_to_html_body(markdown),
        _extract_title(markdown),
        back_href=back_href,
    )
    _write_html_with_sort(page, html_path)
    return md_path


def sync_all_report_html(output_dir: str, summary_path: str) -> None:
    """Ensure every report JSON under output_dir has an up-to-date .html with back link."""
    from report_table import load_report_json

    patterns = [
        '**/report_quick.json',
        '**/report_full.json',
        'reference_onnx/**/report_onnx.json',
    ]
    summary_abs = os.path.abspath(summary_path)
    for pattern in patterns:
        for json_path in glob.glob(os.path.join(output_dir, pattern)):
            back = os.path.relpath(summary_abs, os.path.dirname(json_path)).replace('\\', '/')
            doc = load_report_json(json_path)
            write_report_html(json_path, doc, back_href=back)
