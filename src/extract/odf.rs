use crate::extract::chart_splice::{splice_charts_at_anchors, ChartAnchor};
use crate::extract::office_chunk::chunk_ir_with_spans;
use crate::extract::office_table::expand_merged_tables;
use crate::extract::Extractor;
use crate::model::Chunk;
use anyhow::{anyhow, Context};
use office_oxide::ir::{
    DocumentIR, Element, Heading, InlineContent, Paragraph, Section, Table, TableCell, TableRow,
    TextSpan,
};
use quick_xml::events::Event;
use quick_xml::Reader;
use std::collections::HashMap;
use std::io::{Cursor, Read};
use std::path::Path;

pub struct OdfExtractor;

/// Cap on `number-columns-repeated` / `number-rows-repeated` / `number-columns-spanned`
/// expansion. Real LibreOffice output tops out around ~1024; this is well above that
/// but still bounds the allocation a malformed/adversarial file can trigger (glossa
/// indexes arbitrary user files).
const MAX_REPEAT: usize = 4096;

/// Cap on the total number of cells a single table may materialize (summed
/// across all rows, after row/column repeat expansion). `MAX_REPEAT` bounds a
/// single dimension (one row's column-repeat, or one row's repeat count); this
/// bounds the PRODUCT across many rows, so an adversarial/malformed file can't
/// combine many largish-but-under-cap repeats into an unbounded allocation.
const MAX_TABLE_CELLS: usize = 1_000_000;

/// The whole budget for interleaving charts: how many `<draw:object>` positions one file's
/// `content.xml` may contribute.
///
/// This is the only count a file controls on the placement path, and bounding it bounds the lot —
/// the map, the keys held pending inside a block, and the per-chart span lookup
/// `chart_splice::splice_charts_at_anchors` performs. Real documents embed a handful; a file past
/// this cap gets its remaining charts appended at the end, as every chart was before placement
/// existed, with one warning. The container map next to it is deliberately left alone: capping it
/// would drop a chart's parent and so change its `Location`.
const MAX_ANCHORED_OBJECTS: usize = 4096;

/// Where an ODF embedded object's position comes from. The formats differ in kind, not just in
/// degree, so the two cases are named.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AnchorSource {
    /// The SHEET is the position (ods). Our reader emits one `Section` per `<table:table>` holding
    /// that table as its only element, so an object inside a table anchors at that section's
    /// element 0 — settled the moment the scan knows which table it is in, with no attribute to
    /// read and nothing to wait for.
    ///
    /// Cell-exact placement is deliberately out of scope: it would mean splitting a sheet's table
    /// into chunks, a different and larger change with its own address-space cost.
    Sheet,
    /// The containing BLOCK is the position (odt, odp), knowable only once that block closes.
    Block,
}

/// Which kind of position this `<draw:object>` has, or `None` when it has none — then its chart
/// appends at the end, which is where every chart went before placement existed.
///
/// The handled odt values are named rather than defaulted. ODF's flow anchors are `as-char` (the
/// frame sits in the text like a character), `char` (bound to a character in a block) and
/// `paragraph` (bound to the block itself) — the design's "as-char and as-paragraph" naming this
/// vocabulary. `page` and `frame` bind to a coordinate instead, so there is no containing block to
/// speak of, and an unrecognised value is a producer we have not read: both append at the end, as
/// today. Guessing a position would yield a citation that reads as precise and is false.
///
/// A presentation frame carries no text anchor at all — it is placed on a slide, not in a text
/// flow — and the slide's own element order is the position, so `odp` needs no attribute.
///
/// `in_table` means opposite things to the two sources, which is why it is read here rather than
/// at the call site. For a spreadsheet the table IS the sheet's whole content, so being inside one
/// is what gives the object a position, and an object outside every table belongs to no sheet and
/// gets none. For a text document it takes the position away: the table enters `elements` only at
/// `</table:table>` and `<text:p>` opens no block while inside one, so the only index resolvable
/// at the object is the element PRECEDING the table — which `chunk_ir` can put in an earlier chunk
/// than the table itself (a table arriving on a buffer already past the character threshold, whose
/// previous element is also a table, starts a new chunk: `office_chunk.rs`'s soft split). The
/// chart would then be cited before the table it lives in, which is worse than the honest
/// end-of-document append it gets instead. Placing a chart WITHIN a table is a separate question,
/// and not this one.
fn anchor_source(ext: &str, in_table: bool, anchor_type: Option<&str>) -> Option<AnchorSource> {
    match ext {
        "ods" => in_table.then_some(AnchorSource::Sheet),
        _ if in_table => None,
        "odp" => Some(AnchorSource::Block),
        "odt" => matches!(anchor_type, Some("as-char" | "char" | "paragraph"))
            .then_some(AnchorSource::Block),
        _ => None,
    }
}

/// Parse a `number-*` repeat/span attribute, defaulting to 1 and clamping to
/// `MAX_REPEAT`. Clamping is logged (never silent) so a truncated expansion is
/// discoverable rather than looking like a parser bug.
fn bounded_repeat(raw: Option<String>, attr_name: &str, ext: &str) -> usize {
    let n = raw
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(1)
        .max(1);
    if n > MAX_REPEAT {
        tracing::warn!("odf {attr_name}={n} exceeds cap {MAX_REPEAT} in .{ext} file; clamping");
        MAX_REPEAT
    } else {
        n
    }
}

fn read_content_xml(bytes: &[u8], path: &Path) -> anyhow::Result<String> {
    let mut zip = zip::ZipArchive::new(Cursor::new(bytes))
        .with_context(|| format!("odf not a zip: {}", path.display()))?;
    let mut f = zip
        .by_name("content.xml")
        .with_context(|| format!("odf missing content.xml: {}", path.display()))?;
    let mut s = String::new();
    f.read_to_string(&mut s)?;
    Ok(s)
}

fn local(name: &[u8]) -> &[u8] {
    match name.iter().position(|&b| b == b':') {
        Some(i) => &name[i + 1..],
        None => name,
    }
}

fn attr(e: &quick_xml::events::BytesStart, want: &[u8]) -> Option<String> {
    e.attributes().flatten().find_map(|a| {
        if local(a.key.as_ref()) == want {
            std::str::from_utf8(&a.value).ok().map(str::to_string)
        } else {
            None
        }
    })
}

/// Map an ODF paragraph style name to a heading level, if it is a heading style.
/// LibreOffice/converted docs use `Heading_20_N` (encoded space); some use
/// `Heading N`; some (no separator at all) use `Heading1`..`Heading6`.
fn heading_level_from_style(style: &str) -> Option<u8> {
    let norm = style.replace("_20_", " ");
    let rest = norm
        .strip_prefix("Heading ")
        .or_else(|| norm.strip_prefix("Heading"))?;
    rest.trim()
        .parse::<u8>()
        .ok()
        .filter(|n| (1..=6).contains(n))
}

fn para(text: String) -> Element {
    Element::Paragraph(Paragraph {
        content: vec![InlineContent::Text(TextSpan {
            text,
            ..Default::default()
        })],
        ..Default::default()
    })
}

fn heading(level: u8, text: String) -> Element {
    Element::Heading(Heading {
        level,
        content: vec![InlineContent::Text(TextSpan {
            text,
            ..Default::default()
        })],
        ..Default::default()
    })
}

/// Push `repeat` copies of `cell`. Empty single-column cells are deferred into
/// `empty_run` (so trailing empties can be clamped by the caller); a non-empty
/// cell first flushes any pending empties.
fn push_cells(
    out: &mut Vec<TableCell>,
    empty_run: &mut usize,
    cell: TableCell,
    is_empty: bool,
    repeat: usize,
) {
    if is_empty && cell.col_span <= 1 {
        *empty_run += repeat;
        return;
    }
    for _ in 0..*empty_run {
        out.push(TableCell {
            content: vec![para(String::new())],
            ..Default::default()
        });
    }
    *empty_run = 0;
    for _ in 0..repeat {
        out.push(cell.clone());
    }
}

/// A row is "empty" (deferrable/clampable, like `number-rows-repeated` trailing
/// blank rows) when every cell's text content is blank.
fn row_is_empty(cells: &[TableCell]) -> bool {
    cells.iter().all(|c| {
        c.content.iter().all(|el| match el {
            Element::Paragraph(p) => p.content.iter().all(|ic| match ic {
                InlineContent::Text(t) => t.text.trim().is_empty(),
                _ => false,
            }),
            _ => false,
        })
    })
}

/// The ODF kind a ZIP package declares about itself, read from the uncompressed `mimetype` entry
/// every ODF package carries first. `None` when the bytes are not a ZIP, or are a ZIP of some
/// other kind (an OOXML package, a plain archive) — this guesses nothing, exactly like its
/// OOXML sibling in [`crate::extract::office`].
///
/// Returns the extension we would parse it as, because that is what a caller holding only bytes
/// needs: a name is what every other part of the pipeline keys off.
pub(super) fn odf_ext_from_package(bytes: &[u8]) -> Option<&'static str> {
    if !bytes.starts_with(b"PK\x03\x04") {
        return None;
    }
    let mut zip = zip::ZipArchive::new(std::io::Cursor::new(bytes)).ok()?;
    let mut mime = String::new();
    {
        use std::io::Read as _;
        let entry = zip.by_name("mimetype").ok()?;
        entry.take(128).read_to_string(&mut mime).ok()?;
    }
    match mime.trim() {
        "application/vnd.oasis.opendocument.text" => Some("odt"),
        "application/vnd.oasis.opendocument.spreadsheet" => Some("ods"),
        "application/vnd.oasis.opendocument.presentation" => Some("odp"),
        _ => None,
    }
}

/// Test-only convenience wrapper around [`parse_to_ir_with_objects`] for callers that don't
/// care about the embedded-object container map (every existing test).
#[cfg(test)]
fn parse_to_ir(xml: &str, ext: &str) -> anyhow::Result<DocumentIR> {
    let mut object_containers = HashMap::new();
    let mut object_anchors = HashMap::new();
    let mut unplaceable = 0;
    parse_to_ir_with_objects(
        xml,
        ext,
        &mut object_containers,
        &mut object_anchors,
        &mut unplaceable,
    )
}

/// Parse `content.xml` into the shared IR, and fill `object_containers` with
/// `embedded-object-path -> container name` for every `<draw:object>` the scan passes while a
/// sheet (ODS) or slide (ODP) is in force. The key is the object's `xlink:href` with a leading
/// `./` and/or a trailing `/` stripped (different producers spell it differently: Office writes
/// `"Object 1/"`, hand-built/LibreOffice-style files write `"./Object 1"`), matching the key
/// `odf_chart.rs::extract_odf_charts` derives from the zip part name (`"Object 1/content.xml"`).
///
/// `object_anchors` is filled under the same key with each object's `(section, element)` position,
/// for the objects that have one — the sheet's table for ods, the containing block for odt and odp
/// (see [`anchor_source`]). An object absent from it has no recoverable position and its chart
/// appends at the end.
fn parse_to_ir_with_objects(
    xml: &str,
    ext: &str,
    object_containers: &mut HashMap<String, String>,
    object_anchors: &mut HashMap<String, ChartAnchor>,
    objects_before_any_block: &mut usize,
) -> anyhow::Result<DocumentIR> {
    let mut reader = Reader::from_str(xml);
    reader.config_mut().trim_text(false);
    // Deliver every self-closing element (<table:table-cell .../>, <text:tab/>,
    // <text:line-break/>, ...) as a Start immediately followed by an End, instead
    // of a separate Event::Empty. This gives self-closing and "open ... close"
    // elements ONE shared code path: an interior self-closing empty table-cell
    // now flows through the exact same Start/End handling (and push_cells'
    // empty-run deferral) as a real `<table:table-cell></table:table-cell>`,
    // instead of being silently skipped and misaligning every later column.
    reader.config_mut().expand_empty_elements = true;

    let mut sections: Vec<Section> = Vec::new(); // ODS: one per <table:table>; ODT: single, pushed at EOF
    let mut elements: Vec<Element> = Vec::new();
    let mut buf = String::new(); // active paragraph/heading text
    let mut pending_heading: Option<u8> = None; // Some(level) while inside a heading-ish block
    let mut in_table = false; // derived: table_depth > 0
    let mut table_depth: usize = 0; // nesting depth of <table:table>; only 0<->1 starts/emits
    let mut current_sheet: Option<String> = None; // ODS: table:name of the outermost table in progress
    let mut current_slide: Option<String> = None; // ODP: draw:name of the draw:page in progress
    let mut rows: Vec<TableRow> = Vec::new();
    let mut cur_cells: Vec<TableCell> = Vec::new();
    let mut cell_span: usize = 1;
    let mut cell_row_span: usize = 1; // number-rows-spanned, stashed at cell Start
    let mut cell_repeat: usize = 1; // number-columns-repeated, stashed at cell Start
    let mut empty_run: usize = 0; // deferred trailing-empty cells (ODS repeats; harmless for ODT)
    let mut row_repeat: usize = 1; // number-rows-repeated, stashed at row Start
    let mut pending_empty_rows: usize = 0; // deferred trailing-empty rows (ODS only; clamped like empty_run)
    let mut table_cell_count: usize = 0; // running total of cells materialized in the current outer table
    let mut table_cell_budget_warned = false; // emit the MAX_TABLE_CELLS warning at most once per table
                                              // Did this row contain a REAL <table:table-cell>? Deliberately excludes
                                              // <table:covered-table-cell> — a covered-only row (the continuation of a
                                              // vertical merge) must stay a genuine 0-cell TableRow, since expand_table
                                              // (office_table.rs) fills those grid slots purely from the origin cell's
                                              // row_span; padding a phantom blank cell here would widen the whole table.
    let mut row_has_cell = false;
    // Inside a body-level <text:p>/<text:h>, i.e. a block whose element index is not settled yet.
    let mut in_block = false;
    // The innermost <draw:frame>'s text:anchor-type, live only between that frame's tags.
    let mut frame_anchor_type: Option<String> = None;
    // Object keys seen inside the block currently open, resolved when that block closes. A block
    // element enters `elements` at its CLOSING tag and an empty one never enters at all, so the
    // index is only knowable then: `elements.len()` at the moment the object arm fires is the
    // index PRECEDING the containing block, and anchoring there puts the chart before its own
    // text.
    let mut pending_objects: Vec<String> = Vec::new();
    // One warning per file when `MAX_ANCHORED_OBJECTS` is reached.
    let mut anchor_budget_warned = false;
    let mut ev = Vec::new();

    // Bind every object key held for the block that just closed to the index that block ended up
    // occupying — `elements.len() - 1`, which is the previous block when this one rendered empty
    // and so was never pushed.
    //
    // With nothing flushed in this section yet there is no block to sit after, and the keys are
    // dropped so those charts append rather than claim a later block. That is reachable through
    // ordinary files, not only malformed ones: a slide's `<draw:frame>` children are in Z-ORDER,
    // not reading order, so a chart frame authored behind its text frames is walked first, with
    // `elements` still empty. Appending is the right answer there — `elements.len()` read as an
    // index would place the chart after a block that follows it — but it is counted and said out
    // loud once after the walk, since a chart quietly losing its position looks identical to one
    // that never had one.
    macro_rules! resolve_pending_objects {
        () => {
            if let Some(at) = elements.len().checked_sub(1) {
                let section = sections.len();
                for key in pending_objects.drain(..) {
                    object_anchors.insert(key, (section, at));
                }
            } else {
                *objects_before_any_block += pending_objects.len();
                pending_objects.clear();
            }
        };
    }

    loop {
        match reader.read_event_into(&mut ev) {
            Err(e) => {
                tracing::warn!("odf xml error ({ext}): {e}");
                break;
            }
            Ok(Event::Eof) => break,
            Ok(Event::Text(t)) => {
                if let Ok(decoded) = t.decode() {
                    match quick_xml::escape::unescape(&decoded) {
                        Ok(s) => buf.push_str(&s),
                        Err(_) => buf.push_str(&decoded),
                    }
                }
            }
            Ok(Event::Start(e)) => match local(e.name().as_ref()) {
                b"h" => {
                    if in_table {
                        // Same rule as <text:p>: a heading inside a cell just adds
                        // more cell text, it must not wipe out prior cell content.
                        if !buf.is_empty() {
                            buf.push(' ');
                        }
                    } else {
                        buf.clear();
                        in_block = true;
                    }
                    pending_heading = Some(
                        attr(&e, b"outline-level")
                            .and_then(|v| v.parse().ok())
                            .unwrap_or(1),
                    );
                }
                b"frame" => {
                    // <draw:frame text:anchor-type="…"> wraps the embedded object; the anchor type
                    // is the frame's attribute, not the object's.
                    frame_anchor_type = attr(&e, b"anchor-type");
                }
                b"p" => {
                    if in_table {
                        // Table cells may hold multiple <text:p> — accumulate across
                        // all of them (the table-cell Start already reset buf), with
                        // a space separator so words don't run together.
                        if !buf.is_empty() {
                            buf.push(' ');
                        }
                    } else {
                        buf.clear();
                        in_block = true;
                    }
                    pending_heading = attr(&e, b"style-name")
                        .as_deref()
                        .and_then(heading_level_from_style);
                }
                b"page" if ext == "odp" => {
                    // ODP: each <draw:page> is a slide and becomes its own
                    // Section (mirrors ODS's section-per-<table:table>, but
                    // keyed on the whole slide rather than just one table).
                    current_slide = attr(&e, b"name");
                    elements.clear(); // start this slide's element list fresh
                    pending_objects.clear(); // and no anchor survives into it
                }
                b"tab" | b"line-break" => buf.push(' '),
                b"s" => {
                    // <text:s text:c="N"/> is a run of N spaces (default 1 when
                    // the attribute is absent). Cap it small so a malformed/
                    // adversarial count can't push an unbounded String.
                    let count = attr(&e, b"c")
                        .and_then(|v| v.parse::<usize>().ok())
                        .unwrap_or(1)
                        .clamp(1, 1000);
                    for _ in 0..count {
                        buf.push(' ');
                    }
                }
                b"table" => {
                    // Nested <table:table> (a table inside a cell) must NOT reset the
                    // outer table's state — only the outermost table's own open/close
                    // (depth 0<->1) starts/emits. Deeper opens/closes are no-ops here;
                    // their rows/cells fold into the same `rows`/`cur_cells` state as
                    // the outer table (lossy but not corrupting — no wiped outer rows,
                    // no cells leaking to document level, no panic).
                    table_depth += 1;
                    if table_depth == 1 {
                        rows.clear();
                        pending_empty_rows = 0;
                        table_cell_count = 0;
                        table_cell_budget_warned = false;
                        if ext == "ods" {
                            current_sheet = attr(&e, b"name");
                        }
                    }
                    in_table = table_depth > 0;
                }
                b"table-row" => {
                    cur_cells = Vec::new();
                    empty_run = 0;
                    row_has_cell = false;
                    row_repeat = bounded_repeat(
                        attr(&e, b"number-rows-repeated"),
                        "number-rows-repeated",
                        ext,
                    );
                }
                b"object" => {
                    // <draw:object xlink:href="..." .../> — an embedded chart or other OLE
                    // object anchored in the body. Record which container (sheet/slide) it sits
                    // in, if any; odf_chart.rs looks this up by the same normalized key to give
                    // the chart chunk a parent instead of a bare label.
                    //
                    // Different producers spell the same object directory differently: Office
                    // writes "Object 1/" (trailing slash, no leading "./"); hand-built/LibreOffice
                    // style files write "./Object 1" (leading "./", no trailing slash). Strip
                    // both so either form lands on the same key as the zip part name
                    // ("Object 1/content.xml", normalized on the odf_chart.rs side by dropping
                    // "/content.xml") — a mismatch here fails silently (the map never hits and
                    // every chart quietly keeps its label), so both real-world spellings matter.
                    if let Some(href) = attr(&e, b"href") {
                        let key = href
                            .strip_prefix("./")
                            .unwrap_or(&href)
                            .trim_end_matches('/')
                            .to_string();
                        let container = match ext {
                            "ods" => current_sheet.clone(),
                            "odp" => current_slide.clone(),
                            _ => None,
                        };
                        if !key.is_empty() {
                            // One budget covers both sources — the map, the keys held pending
                            // inside a block, and the per-chart lookup the splice performs.
                            match anchor_source(ext, in_table, frame_anchor_type.as_deref()) {
                                Some(_)
                                    if object_anchors.len() + pending_objects.len()
                                        >= MAX_ANCHORED_OBJECTS =>
                                {
                                    if !anchor_budget_warned {
                                        tracing::warn!(
                                            "odf .{ext}: more than {MAX_ANCHORED_OBJECTS} anchored \
                                             embedded objects, appending the rest at the end"
                                        );
                                        anchor_budget_warned = true;
                                    }
                                }
                                Some(AnchorSource::Sheet) => {
                                    // The sheet in progress pushes its `Section` at
                                    // `</table:table>`, so it will occupy `sections.len()`, and
                                    // the table is that section's only element.
                                    object_anchors.insert(key.clone(), (sections.len(), 0));
                                }
                                Some(AnchorSource::Block) => {
                                    pending_objects.push(key.clone());
                                    // A sibling frame (the usual odp shape) is not inside any
                                    // block, so the block it follows is already flushed and the
                                    // index is knowable now.
                                    if !in_block {
                                        resolve_pending_objects!();
                                    }
                                }
                                None => {}
                            }
                            if let Some(container) = container {
                                object_containers.insert(key, container);
                            }
                        }
                    }
                }
                b"table-cell" => {
                    buf.clear();
                    row_has_cell = true;
                    cell_span = bounded_repeat(
                        attr(&e, b"number-columns-spanned"),
                        "number-columns-spanned",
                        ext,
                    );
                    cell_row_span = bounded_repeat(
                        attr(&e, b"number-rows-spanned"),
                        "number-rows-spanned",
                        ext,
                    );
                    cell_repeat = bounded_repeat(
                        attr(&e, b"number-columns-repeated"),
                        "number-columns-repeated",
                        ext,
                    );
                }
                _ => {}
            },
            // No Event::Empty arm: `expand_empty_elements = true` (set above) means
            // every self-closing element (<table:table-cell/>, <text:tab/>, ...)
            // arrives as Start immediately followed by End instead — one shared
            // code path, handled by the Start/End arms above/below.
            Ok(Event::End(e)) => match local(e.name().as_ref()) {
                b"h" | b"p" => {
                    if !in_table {
                        let text = buf.trim().to_string();
                        buf.clear();
                        if !text.is_empty() {
                            match pending_heading.take() {
                                Some(level) => elements.push(heading(level, text)),
                                None => elements.push(para(text)),
                            }
                        } else {
                            pending_heading = None;
                        }
                        in_block = false;
                        resolve_pending_objects!();
                    }
                }
                b"frame" => frame_anchor_type = None,
                b"table-cell" => {
                    let text = buf.trim().to_string();
                    buf.clear();
                    let repeat = cell_repeat;
                    let is_empty = text.is_empty();
                    let cell = TableCell {
                        content: vec![para(text)],
                        col_span: cell_span as u32,
                        row_span: cell_row_span as u32,
                        ..Default::default()
                    };
                    push_cells(&mut cur_cells, &mut empty_run, cell, is_empty, repeat);
                    cell_span = 1;
                    cell_row_span = 1;
                    cell_repeat = 1;
                }
                b"covered-table-cell" => { /* span already consumed the column; skip */ }
                b"table-row" => {
                    empty_run = 0; // drop trailing empty cells within the row (clamp)
                    let mut cells = std::mem::take(&mut cur_cells);
                    if ext == "ods" && row_is_empty(&cells) {
                        // Defer: number-rows-repeated (or a bare empty row) may just be
                        // trailing padding — only materialize it if content follows.
                        // ODS only: number-rows-repeated is a spreadsheet-only attribute,
                        // and ODT tables should never silently drop a real row.
                        pending_empty_rows += row_repeat;
                    } else {
                        if cells.is_empty() && row_has_cell {
                            // The row did contain real <table:table-cell> elements, but
                            // column-level clamping (all-empty single-column cells
                            // deferred into `empty_run`) dropped every one of them —
                            // keep the row as one valid blank GFM cell rather than a
                            // zero-cell row. row_has_cell is NOT set by covered-table-cell,
                            // so a covered-only vertical-merge continuation row stays a
                            // genuine 0-cell TableRow (expand_table in office_table.rs
                            // fills those grid slots purely from the origin's row_span).
                            cells.push(TableCell {
                                content: vec![para(String::new())],
                                ..Default::default()
                            });
                        }
                        // Budget guard: MAX_REPEAT already bounds a single row/column
                        // repeat attribute, but many rows each near that cap — or a
                        // long chain of deferred-empty padding rows flushed here —
                        // can still multiply into an unbounded allocation. Every
                        // materialized row, real OR 0-cell padding, costs at least 1
                        // against the table's cell budget: padding rows can't slip
                        // the cap just because they have 0 cells of their own (each
                        // flush previously got its own uncounted allowance).
                        let row_cost = cells.len().max(1);
                        let mut over_budget = false;
                        for _ in 0..pending_empty_rows {
                            if table_cell_count >= MAX_TABLE_CELLS {
                                over_budget = true;
                                break;
                            }
                            table_cell_count += 1;
                            rows.push(TableRow::default());
                        }
                        pending_empty_rows = 0;
                        if !over_budget {
                            for _ in 0..row_repeat {
                                if table_cell_count.saturating_add(row_cost) > MAX_TABLE_CELLS {
                                    over_budget = true;
                                    break;
                                }
                                table_cell_count += row_cost;
                                rows.push(TableRow {
                                    cells: cells.clone(),
                                    ..Default::default()
                                });
                            }
                        }
                        if over_budget && !table_cell_budget_warned {
                            tracing::warn!(
                                "odf .{ext}: table exceeds {MAX_TABLE_CELLS}-cell budget, dropping further rows"
                            );
                            table_cell_budget_warned = true;
                        }
                    }
                    row_repeat = 1;
                }
                b"table" => {
                    // Only the outermost table's close (depth 1->0) emits an Element.
                    // A nested table's close just steps back up a level; its rows/cells
                    // already folded into `rows` above (see the Start arm's comment).
                    table_depth = table_depth.saturating_sub(1);
                    in_table = table_depth > 0;
                    if table_depth == 0 {
                        pending_empty_rows = 0; // drop trailing empty rows (clamp)
                        let table = Element::Table(Table {
                            rows: std::mem::take(&mut rows),
                            ..Default::default()
                        });
                        if ext == "ods" {
                            sections.push(Section {
                                title: current_sheet.take(),
                                elements: vec![table],
                                ..Default::default()
                            });
                        } else {
                            elements.push(table);
                        }
                    }
                }
                b"page" if ext == "odp" => {
                    // Slide close: emit everything accumulated for this slide
                    // (headings/paragraphs/tables) as one titled Section.
                    // An object still pending here sat in a block that never closed; its index is
                    // unknowable, so drop it and let that chart append.
                    pending_objects.clear();
                    sections.push(Section {
                        title: current_slide.take(),
                        elements: std::mem::take(&mut elements),
                        ..Default::default()
                    });
                }
                _ => {}
            },
            _ => {}
        }
        ev.clear();
    }

    // Flush a pending in-progress table (truncated/malformed XML — EOF or an XML
    // error hit mid-table) instead of silently dropping accumulated rows.
    if in_table && (!rows.is_empty() || !cur_cells.is_empty()) {
        if !cur_cells.is_empty() {
            rows.push(TableRow {
                cells: std::mem::take(&mut cur_cells),
                ..Default::default()
            });
        }
        tracing::warn!(
            "odf .{ext}: unterminated <table:table>, flushing {} pending row(s)",
            rows.len()
        );
        let table = Element::Table(Table {
            rows: std::mem::take(&mut rows),
            ..Default::default()
        });
        if ext == "ods" {
            sections.push(Section {
                title: current_sheet.take(),
                elements: vec![table],
                ..Default::default()
            });
        } else {
            elements.push(table);
        }
    } else if !in_table {
        // Flush a pending trailing paragraph/heading that never saw its closing tag.
        let text = buf.trim().to_string();
        if !text.is_empty() {
            match pending_heading.take() {
                Some(level) => elements.push(heading(level, text)),
                None => elements.push(para(text)),
            }
        }
    }

    if ext == "ods" {
        // Sections were already built per-<table:table> during the loop; nothing
        // left to flush here (any stray non-table content is dropped, as before).
    } else if ext == "odp" {
        if current_slide.is_some() || !elements.is_empty() {
            // Truncated/malformed file: the last <draw:page> never closed (or
            // there's stray content outside any page) — flush what we have as
            // its own final section instead of silently dropping it.
            sections.push(Section {
                title: current_slide.take(),
                elements: std::mem::take(&mut elements),
                ..Default::default()
            });
        }
    } else {
        // ODT (and any other/unknown ext): single section, heading-scoped
        // chunking happens downstream in chunk_ir.
        sections.push(Section {
            elements,
            ..Default::default()
        });
    }
    Ok(DocumentIR {
        sections,
        ..Default::default()
    })
}

impl Extractor for OdfExtractor {
    fn file_types(&self) -> &'static [&'static str] {
        &["odt", "ods", "odp"]
    }

    fn extract(&self, path: &Path, bytes: &[u8]) -> anyhow::Result<Vec<Chunk>> {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_lowercase();
        let xml = read_content_xml(bytes, path)?;
        let mut object_containers = HashMap::new();
        let mut object_anchors = HashMap::new();
        let mut objects_before_any_block = 0usize;
        let mut ir = parse_to_ir_with_objects(
            &xml,
            &ext,
            &mut object_containers,
            &mut object_anchors,
            &mut objects_before_any_block,
        )?;
        // ONE line per FILE, however many sections did it. Warning per occurrence would be a
        // per-section cost and the number of sections is the document's to choose, so a file of
        // many such slides could buy a log-write storm; the total is also the more useful half —
        // how widespread it is, rather than where it first happened. Emitted HERE, at the only
        // per-file caller, which is what makes "per file" structural rather than a convention the
        // parser has to remember.
        if objects_before_any_block > 0 {
            tracing::warn!(
                "odf .{ext}: {objects_before_any_block} embedded object(s) precede every block of \
                 their section (frames are in Z-order, not reading order) — appending those charts \
                 at the end rather than guessing a position"
            );
        }
        // Expansion rewrites tables in place and never adds or drops an element, so the anchors
        // recorded during the walk still address the same elements afterwards.
        expand_merged_tables(&mut ir);
        let (chunks, spans) = chunk_ir_with_spans(path, &ir, &ext);
        // The chart chunks themselves are built exactly as before — same title, same text, same
        // `Location`. Only where they land in the vector is new, and only for an object whose
        // position the body walk could recover.
        let mut anchored: Vec<(ChartAnchor, Chunk)> = Vec::new();
        let mut unanchored: Vec<Chunk> = Vec::new();
        for (key, chart) in
            crate::extract::odf_chart::extract_odf_charts(path, bytes, &ext, &object_containers)
        {
            match object_anchors.get(&key) {
                Some(&anchor) => anchored.push((anchor, chart)),
                None => unanchored.push(chart),
            }
        }
        let mut chunks = splice_charts_at_anchors(chunks, &spans, anchored);
        chunks.extend(unanchored);
        if chunks.is_empty() {
            return Err(anyhow!("odf produced no chunks for {}", path.display()));
        }
        Ok(chunks)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ODT: &[u8] = include_bytes!("../../tests/fixtures/sample.odt");

    fn extract(bytes: &[u8], name: &str) -> Vec<Chunk> {
        OdfExtractor.extract(Path::new(name), bytes).unwrap()
    }

    /// Build a minimal in-memory ODF zip (just `content.xml`) for tests that
    /// need to go through the full `Extractor::extract` path (read_content_xml
    /// -> parse_to_ir -> expand_merged_tables -> chunk_ir), not just parse_to_ir.
    fn make_odf_zip(content_xml: &str) -> Vec<u8> {
        use std::io::Write as _;
        let mut buf = Vec::new();
        {
            let cursor = std::io::Cursor::new(&mut buf);
            let mut zw = zip::ZipWriter::new(cursor);
            let opts = zip::write::SimpleFileOptions::default();
            zw.start_file("content.xml", opts).unwrap();
            zw.write_all(content_xml.as_bytes()).unwrap();
            zw.finish().unwrap();
        }
        buf
    }

    /// Flatten a TableCell's paragraph text runs into one string.
    fn cell_text(cell: &TableCell) -> String {
        cell.content
            .iter()
            .map(|el| match el {
                Element::Paragraph(p) => p
                    .content
                    .iter()
                    .map(|c| match c {
                        InlineContent::Text(t) => t.text.clone(),
                        _ => String::new(),
                    })
                    .collect::<String>(),
                _ => String::new(),
            })
            .collect::<Vec<_>>()
            .join(" ")
    }

    fn find_table(ir: &DocumentIR) -> &Table {
        ir.sections[0]
            .elements
            .iter()
            .find_map(|el| match el {
                Element::Table(t) => Some(t),
                _ => None,
            })
            .expect("expected a table element in the parsed IR")
    }

    #[test]
    fn odt_marker_and_both_heading_conventions() {
        let chunks = extract(ODT, "sample.odt");
        let all_text: String = chunks
            .iter()
            .map(|c| c.text.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            all_text.contains("glossa sample"),
            "marker missing: {all_text}"
        );
        assert!(chunks.iter().all(|c| c.file_type == "odt"));
        // structural <text:h>
        assert!(
            chunks
                .iter()
                .any(|c| c.location.display().contains("Alpha Section")),
            "structural heading not a location: {:?}",
            chunks
                .iter()
                .map(|c| c.location.display())
                .collect::<Vec<_>>()
        );
        // styled paragraph Heading_20_1 — the real-world quirk
        assert!(
            chunks
                .iter()
                .any(|c| c.location.display().contains("Beta Section")),
            "styled-paragraph heading not recognised: {:?}",
            chunks
                .iter()
                .map(|c| c.location.display())
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn odt_table_renders_gfm_with_spanned_cell() {
        let chunks = extract(ODT, "sample.odt");
        let t: String = chunks
            .iter()
            .map(|c| c.text.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            t.contains("| h1 | h2 |") && t.contains("---"),
            "GFM header row missing:\n{t}"
        );
        // number-columns-spanned=2 → expand_merged_tables duplicates the origin value
        // into the covered cell (see office_table.rs densified_cell/expand_table).
        assert!(
            t.contains("| wide | wide |"),
            "spanned cell not expanded to 2 columns:\n{t}"
        );
    }

    #[test]
    fn odt_table_cell_multi_paragraph_keeps_all_text() {
        let xml = r#"<?xml version='1.0' encoding='UTF-8'?>
<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0" xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0">
<office:body><office:text>
<table:table>
<table:table-row>
<table:table-cell><text:p>foo</text:p><text:p>bar</text:p></table:table-cell>
</table:table-row>
</table:table>
</office:text></office:body>
</office:document-content>"#;

        let ir = parse_to_ir(xml, "odt").unwrap();
        let table = ir.sections[0]
            .elements
            .iter()
            .find_map(|el| match el {
                Element::Table(t) => Some(t),
                _ => None,
            })
            .expect("expected a table element in the parsed IR");

        let cell_text: String = table.rows[0].cells[0]
            .content
            .iter()
            .map(|el| match el {
                Element::Paragraph(p) => p
                    .content
                    .iter()
                    .map(|c| match c {
                        InlineContent::Text(t) => t.text.clone(),
                        _ => String::new(),
                    })
                    .collect::<String>(),
                _ => String::new(),
            })
            .collect::<Vec<_>>()
            .join(" ");

        assert!(
            cell_text.contains("foo"),
            "first paragraph lost, cell text: {cell_text:?}"
        );
        assert!(
            cell_text.contains("bar"),
            "second paragraph lost, cell text: {cell_text:?}"
        );
    }

    const ODS: &[u8] = include_bytes!("../../tests/fixtures/sample.ods");

    #[test]
    fn ods_one_chunk_per_sheet_with_names() {
        let chunks = extract(ODS, "sample.ods");
        assert!(chunks.iter().all(|c| c.file_type == "ods"));
        let locs: Vec<String> = chunks.iter().map(|c| c.location.display()).collect();
        assert!(locs.iter().any(|l| l.contains("Sheet1")), "locs: {locs:?}");
        assert!(locs.iter().any(|l| l.contains("Data")), "locs: {locs:?}");
    }

    #[test]
    fn ods_repeats_expand_and_clamp() {
        let chunks = extract(ODS, "sample.ods");
        let data = chunks
            .iter()
            .find(|c| c.location.display().contains("Data"))
            .unwrap();
        // number-columns-repeated=3 on "dup" → three dup columns between x and y
        assert!(
            data.text.contains("| x | dup | dup | dup | y |"),
            "repeated non-empty cell not expanded:\n{}",
            data.text
        );
        let sheet1 = chunks
            .iter()
            .find(|c| c.location.display().contains("Sheet1"))
            .unwrap();
        // trailing repeated empty cells (repeated=6) must be clamped, not 6+ empty columns
        let widest = sheet1
            .text
            .lines()
            .map(|l| l.matches('|').count())
            .max()
            .unwrap_or(0);
        assert!(
            widest <= 4,
            "trailing empties not clamped (cols≈{}):\n{}",
            widest,
            sheet1.text
        );
    }

    #[test]
    fn ods_row_repeated_expands_and_trailing_empty_clamped() {
        let xml = r#"<?xml version='1.0' encoding='UTF-8'?>
<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0" xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0">
<office:body><office:spreadsheet>
<table:table table:name="Sheet1">
<table:table-row table:number-rows-repeated="3">
<table:table-cell><text:p>rowval</text:p></table:table-cell>
</table:table-row>
<table:table-row table:number-rows-repeated="1000">
<table:table-cell/>
</table:table-row>
</table:table>
</office:spreadsheet></office:body>
</office:document-content>"#;

        let ir = parse_to_ir(xml, "ods").unwrap();
        let table = ir.sections[0]
            .elements
            .iter()
            .find_map(|el| match el {
                Element::Table(t) => Some(t),
                _ => None,
            })
            .expect("expected a table element in the parsed IR");

        // number-rows-repeated=3 on a non-empty row → 3 identical rows; the
        // trailing number-rows-repeated=1000 EMPTY row must be clamped away
        // entirely (not materialized as 1000 extra blank rows).
        assert_eq!(
            table.rows.len(),
            3,
            "expected 3 expanded rows (empty trailing row not clamped), got {}",
            table.rows.len()
        );
        for row in &table.rows {
            let text: String = row.cells[0]
                .content
                .iter()
                .map(|el| match el {
                    Element::Paragraph(p) => p
                        .content
                        .iter()
                        .map(|c| match c {
                            InlineContent::Text(t) => t.text.clone(),
                            _ => String::new(),
                        })
                        .collect::<String>(),
                    _ => String::new(),
                })
                .collect::<String>();
            assert_eq!(text, "rowval", "expanded row content mismatch");
        }
    }

    #[test]
    fn odt_unterminated_table_flushed_on_eof() {
        // Truncated file: one full row (own open+close tags) inside an open
        // <table:table> that never gets a closing </table:table>, and the rest
        // of the document (office:text/body/document-content) is also missing.
        let xml = r#"<?xml version='1.0' encoding='UTF-8'?>
<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0" xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0">
<office:body><office:text>
<table:table>
<table:table-row>
<table:table-cell><text:p>truncated</text:p></table:table-cell>
</table:table-row>"#;

        let ir = parse_to_ir(xml, "odt").unwrap();
        let table = ir.sections[0]
            .elements
            .iter()
            .find_map(|el| match el {
                Element::Table(t) => Some(t),
                _ => None,
            })
            .expect("unterminated table should still be flushed into the IR, not dropped");

        let cell_text: String = table.rows[0].cells[0]
            .content
            .iter()
            .map(|el| match el {
                Element::Paragraph(p) => p
                    .content
                    .iter()
                    .map(|c| match c {
                        InlineContent::Text(t) => t.text.clone(),
                        _ => String::new(),
                    })
                    .collect::<String>(),
                _ => String::new(),
            })
            .collect::<String>();

        assert!(
            cell_text.contains("truncated"),
            "unterminated table row lost, cell text: {cell_text:?}"
        );
    }

    #[test]
    fn odt_table_cell_heading_does_not_wipe_prior_text() {
        let xml = r#"<?xml version='1.0' encoding='UTF-8'?>
<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0" xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0">
<office:body><office:text>
<table:table>
<table:table-row>
<table:table-cell><text:p>starttext</text:p><text:h text:outline-level="1">headtext</text:h></table:table-cell>
</table:table-row>
</table:table>
</office:text></office:body>
</office:document-content>"#;

        let ir = parse_to_ir(xml, "odt").unwrap();
        let table = ir.sections[0]
            .elements
            .iter()
            .find_map(|el| match el {
                Element::Table(t) => Some(t),
                _ => None,
            })
            .expect("expected a table element in the parsed IR");

        let cell_text: String = table.rows[0].cells[0]
            .content
            .iter()
            .map(|el| match el {
                Element::Paragraph(p) => p
                    .content
                    .iter()
                    .map(|c| match c {
                        InlineContent::Text(t) => t.text.clone(),
                        _ => String::new(),
                    })
                    .collect::<String>(),
                _ => String::new(),
            })
            .collect::<Vec<_>>()
            .join(" ");

        assert!(
            cell_text.contains("starttext"),
            "text before the in-cell heading was wiped: {cell_text:?}"
        );
        assert!(
            cell_text.contains("headtext"),
            "in-cell heading text lost: {cell_text:?}"
        );
    }

    #[test]
    fn odt_trailing_empty_row_kept_with_one_blank_cell() {
        // FIX 3: ODT rows are never deferred/dropped as "trailing empty" (that
        // clamp is ODS-only, since number-rows-repeated is spreadsheet-only).
        // FIX 4: a row that did have a <table:table-cell> but ended up with zero
        // cells (column-level empty_run clamp) must render as one blank cell,
        // not a zero-cell row.
        let xml = r#"<?xml version='1.0' encoding='UTF-8'?>
<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0" xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0">
<office:body><office:text>
<table:table>
<table:table-row>
<table:table-cell><text:p>real</text:p></table:table-cell>
</table:table-row>
<table:table-row>
<table:table-cell><text:p></text:p></table:table-cell>
</table:table-row>
</table:table>
</office:text></office:body>
</office:document-content>"#;

        let ir = parse_to_ir(xml, "odt").unwrap();
        let table = ir.sections[0]
            .elements
            .iter()
            .find_map(|el| match el {
                Element::Table(t) => Some(t),
                _ => None,
            })
            .expect("expected a table element in the parsed IR");

        assert_eq!(
            table.rows.len(),
            2,
            "ODT trailing empty row must not be dropped/deferred (FIX 3)"
        );
        assert_eq!(
            table.rows[1].cells.len(),
            1,
            "all-empty row collapsed to zero cells instead of one blank cell (FIX 4)"
        );
    }

    #[test]
    fn ods_number_columns_repeated_clamped_to_max_repeat() {
        let xml = r#"<?xml version='1.0' encoding='UTF-8'?>
<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0" xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0">
<office:body><office:spreadsheet>
<table:table table:name="Huge">
<table:table-row>
<table:table-cell office:value-type="string" table:number-columns-repeated="100000"><text:p>dup</text:p></table:table-cell>
</table:table-row>
</table:table>
</office:spreadsheet></office:body>
</office:document-content>"#;

        let ir = parse_to_ir(xml, "ods").unwrap();
        let table = ir.sections[0]
            .elements
            .iter()
            .find_map(|el| match el {
                Element::Table(t) => Some(t),
                _ => None,
            })
            .expect("expected a table element in the parsed IR");

        assert_eq!(
            table.rows[0].cells.len(),
            MAX_REPEAT,
            "number-columns-repeated=100000 should clamp to MAX_REPEAT ({MAX_REPEAT}), got {}",
            table.rows[0].cells.len()
        );
    }

    #[test]
    fn ods_number_rows_spanned_sets_cell_row_span() {
        let xml = r#"<?xml version='1.0' encoding='UTF-8'?>
<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0" xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0">
<office:body><office:spreadsheet>
<table:table table:name="Merged">
<table:table-row>
<table:table-cell table:number-rows-spanned="3"><text:p>tall</text:p></table:table-cell>
</table:table-row>
</table:table>
</office:spreadsheet></office:body>
</office:document-content>"#;

        let ir = parse_to_ir(xml, "ods").unwrap();
        let table = ir.sections[0]
            .elements
            .iter()
            .find_map(|el| match el {
                Element::Table(t) => Some(t),
                _ => None,
            })
            .expect("expected a table element in the parsed IR");

        assert_eq!(
            table.rows[0].cells[0].row_span, 3,
            "number-rows-spanned not carried onto TableCell.row_span"
        );
    }

    #[test]
    fn odt_vertical_merge_covered_row_stays_zero_cells_no_grid_widen() {
        // Regression test (FIX 4 x FIX 6 interaction): row1 has ONE real cell
        // with number-rows-spanned="2"; row2 is a covered-only continuation
        // row (<table:covered-table-cell/>, no real <table:table-cell>). FIX
        // 4's blank-cell padding must NOT fire for row2 — otherwise
        // expand_merged_tables treats the phantom cell as a real placement and
        // widens the WHOLE table to 2 columns instead of the correct 1.
        let xml = r#"<?xml version='1.0' encoding='UTF-8'?>
<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0" xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0">
<office:body><office:text>
<table:table>
<table:table-row>
<table:table-cell table:number-rows-spanned="2"><text:p>tall</text:p></table:table-cell>
</table:table-row>
<table:table-row>
<table:covered-table-cell/>
</table:table-row>
</table:table>
</office:text></office:body>
</office:document-content>"#;

        let mut ir = parse_to_ir(xml, "odt").unwrap();
        let table_before = ir.sections[0]
            .elements
            .iter()
            .find_map(|el| match el {
                Element::Table(t) => Some(t),
                _ => None,
            })
            .expect("expected a table element in the parsed IR");
        // Pre-expand: the covered-only row must stay a genuine 0-cell row —
        // no phantom blank cell padded in for it.
        assert_eq!(
            table_before.rows[1].cells.len(),
            0,
            "covered-only continuation row should stay 0-cell before expand_merged_tables, got {} cells",
            table_before.rows[1].cells.len()
        );

        expand_merged_tables(&mut ir);
        let table_after = ir.sections[0]
            .elements
            .iter()
            .find_map(|el| match el {
                Element::Table(t) => Some(t),
                _ => None,
            })
            .expect("expected a table element after expand_merged_tables");

        assert_eq!(
            table_after.rows.len(),
            2,
            "both rows should survive expand_merged_tables"
        );
        for (i, row) in table_after.rows.iter().enumerate() {
            assert_eq!(
                row.cells.len(),
                1,
                "row {i} should stay 1 column wide after expand_merged_tables, got {} cells (table widened by phantom cell)",
                row.cells.len()
            );
        }
    }

    // FIX A (CRITICAL): a self-closing interior empty <table:table-cell/> used to
    // fall to `_ => {}` in the old Event::Empty arm and vanish entirely (never
    // reaching push_cells), silently misaligning every later column. Fixed via
    // `expand_empty_elements = true` — self-closing cells now flow through the
    // same Start/End path as explicit `<table:table-cell></table:table-cell>`.

    #[test]
    fn odt_interior_self_closing_empty_cell_preserves_column_count() {
        let xml = r#"<?xml version='1.0' encoding='UTF-8'?>
<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0" xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0">
<office:body><office:text>
<table:table>
<table:table-row>
<table:table-cell><text:p>A</text:p></table:table-cell>
<table:table-cell/>
<table:table-cell><text:p>B</text:p></table:table-cell>
</table:table-row>
</table:table>
</office:text></office:body>
</office:document-content>"#;

        let ir = parse_to_ir(xml, "odt").unwrap();
        let table = find_table(&ir);

        assert_eq!(
            table.rows[0].cells.len(),
            3,
            "interior self-closing empty cell dropped a column, got {} cells",
            table.rows[0].cells.len()
        );
        assert_eq!(cell_text(&table.rows[0].cells[0]), "A");
        assert_eq!(
            cell_text(&table.rows[0].cells[1]),
            "",
            "interior empty cell should stay a real (empty) cell"
        );
        assert_eq!(
            cell_text(&table.rows[0].cells[2]),
            "B",
            "B landed under the wrong column after the dropped cell"
        );
    }

    #[test]
    fn ods_interior_self_closing_empty_cell_preserves_column_count() {
        let xml = r#"<?xml version='1.0' encoding='UTF-8'?>
<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0" xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0">
<office:body><office:spreadsheet>
<table:table table:name="Sheet1">
<table:table-row>
<table:table-cell><text:p>A</text:p></table:table-cell>
<table:table-cell/>
<table:table-cell><text:p>B</text:p></table:table-cell>
</table:table-row>
</table:table>
</office:spreadsheet></office:body>
</office:document-content>"#;

        let ir = parse_to_ir(xml, "ods").unwrap();
        let table = find_table(&ir);

        assert_eq!(
            table.rows[0].cells.len(),
            3,
            "interior self-closing empty cell dropped a column, got {} cells",
            table.rows[0].cells.len()
        );
        assert_eq!(cell_text(&table.rows[0].cells[0]), "A");
        assert_eq!(
            cell_text(&table.rows[0].cells[1]),
            "",
            "interior empty cell should stay a real (empty) cell"
        );
        assert_eq!(
            cell_text(&table.rows[0].cells[2]),
            "B",
            "B landed under the wrong column after the dropped cell"
        );
    }

    #[test]
    fn odt_nested_table_no_panic_outer_cell_text_survives() {
        // FIX B (IMPORTANT): a bare `bool in_table` meant an inner <table:table>
        // (nested inside an outer table's cell) ran `rows.clear()` on Start and
        // `in_table = false` on End — wiping the outer table's already-closed
        // rows and leaking the outer table's remaining cells out to document
        // level. Fixed with a `table_depth` counter: only the 0->1 transition
        // resets/starts, only the 1->0 transition emits. Inner rows/cells
        // folding into the outer table's row list is an accepted trade-off; what
        // must not happen is a wiped table, leaked cells, or a panic.
        let xml = r#"<?xml version='1.0' encoding='UTF-8'?>
<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0" xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0">
<office:body><office:text>
<table:table>
<table:table-row>
<table:table-cell>
<table:table>
<table:table-row>
<table:table-cell><text:p>innertext</text:p></table:table-cell>
</table:table-row>
</table:table>
<text:p>outertext</text:p>
</table:table-cell>
</table:table-row>
</table:table>
</office:text></office:body>
</office:document-content>"#;

        let ir = parse_to_ir(xml, "odt").unwrap(); // must not panic

        let table = find_table(&ir);
        let all_text: String = table
            .rows
            .iter()
            .flat_map(|r| r.cells.iter())
            .map(cell_text)
            .collect::<Vec<_>>()
            .join(" ");

        assert!(
            all_text.contains("outertext"),
            "outer cell's own text lost after nested table: {all_text:?}"
        );
        // No document-level leak: everything folded into the single table element.
        assert!(
            ir.sections[0]
                .elements
                .iter()
                .all(|el| matches!(el, Element::Table(_))),
            "outer table cells leaked out to document level: {:?}",
            ir.sections[0].elements
        );
    }

    #[test]
    fn odt_line_break_inserts_space_not_concatenation() {
        // FIX C (MINOR): <text:line-break/> was unhandled, so "a<text:line-break/>b"
        // rendered as the run-together "ab" instead of "a b".
        let xml = r#"<?xml version='1.0' encoding='UTF-8'?>
<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0">
<office:body><office:text>
<text:p>a<text:line-break/>b</text:p>
</office:text></office:body>
</office:document-content>"#;

        let ir = parse_to_ir(xml, "odt").unwrap();
        let text: String = ir.sections[0]
            .elements
            .iter()
            .map(|el| match el {
                Element::Paragraph(p) => p
                    .content
                    .iter()
                    .map(|c| match c {
                        InlineContent::Text(t) => t.text.clone(),
                        _ => String::new(),
                    })
                    .collect::<String>(),
                _ => String::new(),
            })
            .collect::<Vec<_>>()
            .join(" ");

        assert!(
            text.contains("a b"),
            "line-break didn't insert a separating space: {text:?}"
        );
        assert!(
            !text.contains("ab"),
            "line-break text ran together: {text:?}"
        );
    }

    #[test]
    fn heading_style_no_separator_form_recognised() {
        // FIX E (MINOR): some producers write `Heading1`..`Heading6` with no
        // separator at all (vs. `Heading_20_N` or `Heading N`).
        assert_eq!(heading_level_from_style("Heading2"), Some(2));
        assert_eq!(
            heading_level_from_style("Heading 2"),
            Some(2),
            "space-separated form regressed"
        );
        assert_eq!(
            heading_level_from_style("Heading_20_2"),
            Some(2),
            "encoded-space form regressed"
        );
        assert_eq!(
            heading_level_from_style("HeadingSomethingElse"),
            None,
            "non-numeric suffix must not false-positive"
        );
    }

    #[test]
    fn ods_merge_origin_row_span_exceeds_available_rows_no_panic() {
        // FIX P (CRITICAL) regression, odf-level: a merge origin's row_span can
        // end up exceeding the number of rows actually materialized once its
        // covered continuation row is dropped by the ODS-only trailing-empty-
        // row clamp (FIX 3, an earlier wave — deliberately left as-is; a
        // covered-only row is "empty" and, if trailing, gets clamped away).
        // Before FIX P this reached expand_table with row_span=3 on a 1-row
        // table and panicked (grid[r+dr] index out of bounds). Runs through
        // the FULL Extractor::extract path (real zip, expand_merged_tables,
        // chunk_ir) so the whole pipeline is exercised, not just parse_to_ir.
        let content_xml = r#"<?xml version='1.0' encoding='UTF-8'?>
<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0" xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0">
<office:body><office:spreadsheet>
<table:table table:name="Sheet1">
<table:table-row>
<table:table-cell table:number-rows-spanned="3"><text:p>tall</text:p></table:table-cell>
</table:table-row>
<table:table-row>
<table:covered-table-cell/>
</table:table-row>
</table:table>
</office:spreadsheet></office:body>
</office:document-content>"#;

        let bytes = make_odf_zip(content_xml);
        let chunks = OdfExtractor
            .extract(Path::new("merge.ods"), &bytes)
            .unwrap(); // must not panic
        assert!(!chunks.is_empty());
        let all_text: String = chunks
            .iter()
            .map(|c| c.text.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            all_text.contains("tall"),
            "merge origin text lost: {all_text}"
        );
    }

    #[test]
    fn odt_text_s_repeat_count_expands_to_multiple_spaces() {
        // FIX R (MINOR): <text:s text:c="N"/> was treated as a single space,
        // ignoring its repeat count.
        let xml = r#"<?xml version='1.0' encoding='UTF-8'?>
<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0">
<office:body><office:text>
<text:p>a<text:s text:c="3"/>b</text:p>
</office:text></office:body>
</office:document-content>"#;

        let ir = parse_to_ir(xml, "odt").unwrap();
        let text: String = ir.sections[0]
            .elements
            .iter()
            .map(|el| match el {
                Element::Paragraph(p) => p
                    .content
                    .iter()
                    .map(|c| match c {
                        InlineContent::Text(t) => t.text.clone(),
                        _ => String::new(),
                    })
                    .collect::<String>(),
                _ => String::new(),
            })
            .collect::<Vec<_>>()
            .join(" ");

        assert!(
            text.contains("a   b"),
            "text:s repeat count not expanded to 3 spaces: {text:?}"
        );
    }

    /// Different ODF producers spell the same embedded-object href differently: Office writes
    /// a trailing slash (`"Object 1/"`), hand-built/LibreOffice-style files write a leading
    /// `./` instead (`"./Object 2"`). Both must normalize to the bare directory name so either
    /// spelling lands on the same key `odf_chart.rs` derives from the zip part name — a
    /// mismatch here fails silently (the chart just keeps its label), so both forms are pinned
    /// in one test rather than trusting only the fixture (which exercises one spelling). Also
    /// covers the `"odp" => current_slide.clone()` arm, which no real fixture exercises (every
    /// `.odp` chart fixture is an orphan).
    #[test]
    fn draw_object_href_both_producer_spellings_normalize_to_same_key() {
        let xml = r#"<?xml version='1.0' encoding='UTF-8'?>
<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0" xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0" xmlns:draw="urn:oasis:names:tc:opendocument:xmlns:drawing:1.0" xmlns:xlink="http://www.w3.org/1999/xlink">
<office:body><office:spreadsheet>
<table:table table:name="A">
<table:table-row>
<table:table-cell><draw:frame><draw:object xlink:href="Object 1/"/></draw:frame></table:table-cell>
</table:table-row>
</table:table>
<table:table table:name="B">
<table:table-row>
<table:table-cell><draw:frame><draw:object xlink:href="./Object 2"/></draw:frame></table:table-cell>
</table:table-row>
</table:table>
</office:spreadsheet></office:body>
</office:document-content>"#;

        let mut object_containers = HashMap::new();
        parse_to_ir_with_objects(
            xml,
            "ods",
            &mut object_containers,
            &mut HashMap::new(),
            &mut 0,
        )
        .unwrap();

        assert_eq!(
            object_containers.get("Object 1").map(String::as_str),
            Some("A"),
            "Office-style trailing-slash href not normalized: {object_containers:?}"
        );
        assert_eq!(
            object_containers.get("Object 2").map(String::as_str),
            Some("B"),
            "hand-built-style leading-./ href not normalized: {object_containers:?}"
        );

        // The ODP arm ("odp" => current_slide.clone()) is otherwise untested: every real .odp
        // fixture (sample_chart.odp) is an orphan, so nothing pins that a chart anchored inside
        // a <draw:page> actually records the slide name.
        let odp_xml = r#"<?xml version='1.0' encoding='UTF-8'?>
<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" xmlns:draw="urn:oasis:names:tc:opendocument:xmlns:drawing:1.0" xmlns:xlink="http://www.w3.org/1999/xlink">
<office:body><office:presentation>
<draw:page draw:name="S1">
<draw:frame><draw:object xlink:href="Object 1/"/></draw:frame>
</draw:page>
<draw:page draw:name="S2">
<draw:frame><draw:object xlink:href="./Object 2"/></draw:frame>
</draw:page>
</office:presentation></office:body>
</office:document-content>"#;
        let mut odp_object_containers = HashMap::new();
        parse_to_ir_with_objects(
            odp_xml,
            "odp",
            &mut odp_object_containers,
            &mut HashMap::new(),
            &mut 0,
        )
        .unwrap();

        assert_eq!(
            odp_object_containers.get("Object 1").map(String::as_str),
            Some("S1"),
            "odp slide container not recorded for a trailing-slash href: {odp_object_containers:?}"
        );
        assert_eq!(
            odp_object_containers.get("Object 2").map(String::as_str),
            Some("S2"),
            "odp slide container not recorded for a leading-./ href: {odp_object_containers:?}"
        );
    }

    const ODP: &[u8] = include_bytes!("../../tests/fixtures/sample.odp");

    #[test]
    fn odp_section_per_slide_with_names() {
        // The odf.rs-level deliverable: each <draw:page> becomes its own
        // Section, titled from draw:name. `location` is asserted in
        // `odp_extract_yields_odp_chunks_with_both_slides_text`: the slide name is now the first
        // segment of it, ahead of any in-slide heading, rather than being replaced by one.
        let xml = read_content_xml(ODP, Path::new("sample.odp")).unwrap();
        let ir = parse_to_ir(&xml, "odp").unwrap();

        assert_eq!(
            ir.sections.len(),
            2,
            "expected one section per slide, got {}",
            ir.sections.len()
        );
        assert_eq!(ir.sections[0].title.as_deref(), Some("Slide1"));
        assert_eq!(ir.sections[1].title.as_deref(), Some("Slide2"));
    }

    #[test]
    fn odp_extract_yields_odp_chunks_with_both_slides_text() {
        let chunks = extract(ODP, "sample.odp");
        assert!(chunks.iter().all(|c| c.file_type == "odp"));
        let all_text: String = chunks
            .iter()
            .map(|c| c.text.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            all_text.contains("glossa sample slide"),
            "marker missing: {all_text}"
        );
        assert!(
            all_text.contains("Second Heading"),
            "second slide heading missing: {all_text}"
        );
        // The slide name reaches `location` as the first segment, so two slides that open with the
        // same heading stay distinguishable — including in the graph's per-file `seen` map, which
        // is keyed on this string and used to find a chunk's ancestor. Dropping the name whenever a
        // slide had a heading was the bug this pins.
        for c in &chunks {
            let loc = c.location.display();
            assert!(
                loc.starts_with("Slide1") || loc.starts_with("Slide2"),
                "a chunk lost its slide name: {loc:?}"
            );
        }
        // Section-per-slide boundary actually applies at chunk granularity too:
        // each slide's marker text must land in its OWN chunk, not be merged
        // into one big blob.
        let slide1_chunk = chunks
            .iter()
            .find(|c| c.text.contains("glossa sample slide"));
        let slide2_chunk = chunks.iter().find(|c| c.text.contains("Second Heading"));
        assert!(slide1_chunk.is_some() && slide2_chunk.is_some());
        assert_ne!(
            slide1_chunk.unwrap().text,
            slide2_chunk.unwrap().text,
            "slide1/slide2 text ended up in the same chunk — section-per-slide boundary not applied"
        );
    }

    #[test]
    fn odp_unterminated_final_slide_flushed_on_eof() {
        // Truncated file: a <draw:page> with its own text-box content that
        // never sees a closing </draw:page> (or the rest of the document).
        // Must still surface as its own final section, not be silently dropped.
        let xml = r#"<?xml version='1.0' encoding='UTF-8'?>
<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0" xmlns:draw="urn:oasis:names:tc:opendocument:xmlns:drawing:1.0">
<office:body><office:presentation>
<draw:page draw:name="OnlySlide"><draw:frame><draw:text-box><text:p>truncated slide text</text:p></draw:text-box></draw:frame>"#;

        let ir = parse_to_ir(xml, "odp").unwrap();
        assert_eq!(
            ir.sections.len(),
            1,
            "unterminated slide should still be flushed as one section"
        );
        assert_eq!(ir.sections[0].title.as_deref(), Some("OnlySlide"));
        let text: String = ir.sections[0]
            .elements
            .iter()
            .map(|el| match el {
                Element::Paragraph(p) => p
                    .content
                    .iter()
                    .map(|c| match c {
                        InlineContent::Text(t) => t.text.clone(),
                        _ => String::new(),
                    })
                    .collect::<String>(),
                _ => String::new(),
            })
            .collect::<Vec<_>>()
            .join(" ");
        assert!(
            text.contains("truncated slide text"),
            "unterminated slide text lost: {text:?}"
        );
    }

    // -------------------------------------------------------------------------------------
    // Where the chart chunk lands (`chart_splice.rs`)
    // -------------------------------------------------------------------------------------

    /// A minimal chart sub-document, with a title and a value unique enough to find in the output.
    const PLACED_CHART_XML: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<office:document-content
 xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0"
 xmlns:chart="urn:oasis:names:tc:opendocument:xmlns:chart:1.0"
 xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0"
 xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0">
<office:body><office:chart>
<chart:chart chart:class="chart:bar">
<chart:title><text:p>Placed chart</text:p></chart:title>
<table:table table:name="local-table">
<table:table-row>
 <table:table-cell><text:p></text:p></table:table-cell>
 <table:table-cell><text:p>Series 1</text:p></table:table-cell>
</table:table-row>
<table:table-row>
 <table:table-cell><text:p>Q1</text:p></table:table-cell>
 <table:table-cell><text:p>77.7</text:p></table:table-cell>
</table:table-row>
</table:table>
</chart:chart>
</office:chart></office:body></office:document-content>"#;

    /// `make_odf_zip` plus an `Object 1/content.xml` chart part, so the body's
    /// `<draw:object xlink:href="./Object 1"/>` has something to resolve to.
    fn make_odf_zip_with_chart(content_xml: &str) -> Vec<u8> {
        use std::io::Write as _;
        let mut buf = Vec::new();
        {
            let cursor = std::io::Cursor::new(&mut buf);
            let mut zw = zip::ZipWriter::new(cursor);
            let opts = zip::write::SimpleFileOptions::default();
            zw.start_file("content.xml", opts).unwrap();
            zw.write_all(content_xml.as_bytes()).unwrap();
            zw.start_file("Object 1/content.xml", opts).unwrap();
            zw.write_all(PLACED_CHART_XML.as_bytes()).unwrap();
            zw.finish().unwrap();
        }
        buf
    }

    /// The index of the single chunk whose text contains `needle`.
    fn only_chunk_with(chunks: &[Chunk], needle: &str) -> usize {
        let hits: Vec<usize> = chunks
            .iter()
            .enumerate()
            .filter(|(_, c)| c.text.contains(needle))
            .map(|(i, _)| i)
            .collect();
        let joined = chunks
            .iter()
            .map(|c| c.text.as_str())
            .collect::<Vec<_>>()
            .join("\n---\n");
        assert_eq!(
            hits.len(),
            1,
            "{needle:?} must appear in exactly one chunk, found {hits:?} in:\n{joined}"
        );
        hits[0]
    }

    /// An odt body with one chart anchored inside its first paragraph, at `anchor_type`.
    ///
    /// Two headings, because a chart lands after the CHUNK containing its block and chunk
    /// boundaries come only from a heading or an over-threshold blank: a flat short body is one
    /// chunk, where "placed" and "appended" are the same index and nothing can be witnessed.
    fn odt_with_anchored_chart(anchor_type: &str) -> Vec<u8> {
        make_odf_zip_with_chart(&format!(
            r#"<?xml version='1.0' encoding='UTF-8'?>
<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0" xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0" xmlns:draw="urn:oasis:names:tc:opendocument:xmlns:drawing:1.0" xmlns:xlink="http://www.w3.org/1999/xlink">
<office:body><office:text>
<text:h text:outline-level="1">First Section</text:h>
<text:p>The chart belongs after this.<draw:frame text:anchor-type="{anchor_type}"><draw:object xlink:href="./Object 1"/></draw:frame></text:p>
<text:h text:outline-level="1">Second Section</text:h>
<text:p>glossa sample tail text.</text:p>
</office:text></office:body></office:document-content>"#
        ))
    }

    /// An embedded chart takes the ordinal slot right after the chunk holding the paragraph it is
    /// anchored in — not the slot after all the body text, which is where it used to go.
    ///
    /// Both bounds are asserted: the chart follows its own paragraph AND precedes the section
    /// after it. Appending (the pre-change behaviour, and still the fallback) puts the chart past
    /// "Second Section", so this fails if the placement is reverted or never applied.
    #[test]
    fn an_odt_chart_lands_after_the_paragraph_that_contains_it() {
        let chunks = extract(&odt_with_anchored_chart("as-char"), "placed.odt");
        let body = only_chunk_with(&chunks, "The chart belongs after this.");
        let chart = only_chunk_with(&chunks, "Placed chart");
        let tail = only_chunk_with(&chunks, "glossa sample tail text.");
        assert_eq!(chart, body + 1, "chart not right after its own paragraph");
        assert_eq!(tail, chart + 1, "chart appended past the following section");
        assert!(
            chunks[chart].text.contains("77.7"),
            "the chart's data table is not the one that moved: {:?}",
            chunks[chart].text
        );
    }

    /// The anchor-type ruling: `as-char`, `char` and `paragraph` bind the frame into the body
    /// flow and get a position; `page` and `frame` bind it to a coordinate and keep today's
    /// append, as does any value we do not recognise.
    ///
    /// The flow cases are asserted alongside the append cases in one test deliberately — on its
    /// own, "the chart is last" is also what a missing feature produces. The pair is what fails
    /// if the arm defaults instead of naming what it handles: treat `page` as a flow anchor and
    /// the second loop breaks; drop the arm entirely and the first does.
    #[test]
    fn a_page_anchored_odt_chart_is_appended_not_placed() {
        for flow in ["as-char", "char", "paragraph"] {
            let chunks = extract(&odt_with_anchored_chart(flow), "flow.odt");
            let chart = only_chunk_with(&chunks, "Placed chart");
            assert_eq!(
                chart,
                only_chunk_with(&chunks, "The chart belongs after this.") + 1,
                "{flow:?} is a flow anchor and must be placed"
            );
        }
        for off_flow in ["page", "frame", "as-giraffe"] {
            let chunks = extract(&odt_with_anchored_chart(off_flow), "appended.odt");
            let chart = only_chunk_with(&chunks, "Placed chart");
            assert_eq!(
                chart,
                chunks.len() - 1,
                "{off_flow:?} has no flow position and must be appended, not guessed at"
            );
            assert!(
                chart > only_chunk_with(&chunks, "glossa sample tail text."),
                "{off_flow:?} chart must sit after the whole body"
            );
        }
    }

    /// An odt whose chart sits in a TABLE CELL, in a body long enough that the table it lives in
    /// starts its own chunk.
    ///
    /// The filler paragraph pushes the buffer past `CHUNK_CHAR_THRESHOLD`; `Table A` is then glued
    /// on as a caption (its predecessor is a text block), but `Table B`'s predecessor is a table,
    /// so `office_chunk.rs`'s soft split flushes and `Table B` opens a new chunk. That is what
    /// makes the element before the table land in a DIFFERENT chunk from the table — without it,
    /// an anchor resolved to the preceding element would land in the right chunk by accident and
    /// witness nothing.
    fn odt_with_a_chart_in_a_table_cell() -> Vec<u8> {
        let filler = "glossa sample filler words. ".repeat(200);
        make_odf_zip_with_chart(&format!(
            r#"<?xml version='1.0' encoding='UTF-8'?>
<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0" xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0" xmlns:draw="urn:oasis:names:tc:opendocument:xmlns:drawing:1.0" xmlns:xlink="http://www.w3.org/1999/xlink">
<office:body><office:text>
<text:h text:outline-level="1">Section One</text:h>
<text:p>{filler}</text:p>
<table:table table:name="A"><table:table-row><table:table-cell><text:p>Table A marker</text:p></table:table-cell></table:table-row></table:table>
<table:table table:name="B"><table:table-row><table:table-cell><text:p>Table B marker<draw:frame text:anchor-type="as-char"><draw:object xlink:href="./Object 1"/></draw:frame></text:p></table:table-cell></table:table-row></table:table>
<text:p>glossa sample tail text.</text:p>
</office:text></office:body></office:document-content>"#
        ))
    }

    /// A chart anchored inside a table cell gets NO position: it appends at the end, exactly as
    /// it did before this placement existed.
    ///
    /// The table enters `elements` only at its closing tag and `<text:p>` opens no block while
    /// inside one, so the only index resolvable at the object is the element BEFORE the table —
    /// which this fixture deliberately puts in an earlier chunk. Anchoring there cites the chart
    /// before the table it lives in: precise-looking and false, and strictly worse than
    /// appending. Drop the `!in_table` guard and both assertions below break.
    #[test]
    fn an_odt_chart_in_a_table_cell_is_appended_not_placed() {
        let chunks = extract(&odt_with_a_chart_in_a_table_cell(), "in_table.odt");
        let chart = only_chunk_with(&chunks, "Placed chart");
        assert_eq!(
            chart,
            chunks.len() - 1,
            "a chart in a table cell has no flow position and must be appended"
        );
        assert!(
            chart > only_chunk_with(&chunks, "Table B marker"),
            "the chart must never be cited before the table that holds it"
        );
        // And the guard ate no real content on the way.
        for marker in [
            "Section One",
            "Table A marker",
            "Table B marker",
            "glossa sample tail text.",
        ] {
            assert!(
                chunks.iter().any(|c| c.text.contains(marker)),
                "body text {marker:?} lost"
            );
        }
    }

    /// A slide's `<draw:frame>` children are in Z-ORDER, not reading order, so a chart frame
    /// authored behind its text frames is walked BEFORE them, with the slide's element list still
    /// empty. There is no block for it to sit after, so it appends — and the walk says how often
    /// that happened.
    ///
    /// This pins the honest outcome against the plausible wrong one: reading `elements.len()` as
    /// an insert index instead of `len() - 1` would resolve to 0 here and place the chart after
    /// the slide-one text it actually precedes, so the first assertion is what rejects that.
    ///
    /// It also pins the TOTAL, which is the number the one warning line carries. Both slides are
    /// shaped this way, so a per-section count would be 1-and-1 and this is 2 — read from the
    /// walk's own out-parameter, not from a log.
    ///
    /// It used to read the count out of a captured `tracing` subscriber and assert exactly one
    /// matching line, which made it a FLAKE: `set_default` installs the subscriber
    /// THREAD-LOCALLY while the harness runs tests in parallel, so what the capture held depended
    /// on scheduling. That assertion also measured a side effect in global state rather than the
    /// function's own answer, which is why the fix is a returned value and not a looser count —
    /// `>= 1` would have gone green while measuring nothing. "One line per FILE" is now
    /// structural instead of asserted: the only emission site is `OdfExtractor::extract`, which
    /// runs once per file.
    #[test]
    fn an_odp_chart_frame_written_before_its_text_is_appended() {
        const CONTENT: &str = r#"<?xml version='1.0' encoding='UTF-8'?>
<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0" xmlns:draw="urn:oasis:names:tc:opendocument:xmlns:drawing:1.0" xmlns:xlink="http://www.w3.org/1999/xlink">
<office:body><office:presentation>
<draw:page draw:name="Slide1">
<draw:frame><draw:object xlink:href="./Object 1"/></draw:frame>
<draw:frame><draw:text-box><text:h text:outline-level="1">First Slide</text:h><text:p>Text authored in front of the chart.</text:p></draw:text-box></draw:frame>
</draw:page>
<draw:page draw:name="Slide2">
<draw:frame><draw:object xlink:href="./Object 1"/></draw:frame>
<draw:frame><draw:text-box><text:h text:outline-level="1">Second Slide</text:h><text:p>glossa sample tail text.</text:p></draw:text-box></draw:frame>
</draw:page>
</office:presentation></office:body></office:document-content>"#;

        let odp = make_odf_zip_with_chart(CONTENT);
        let chunks = extract(&odp, "zorder.odp");
        let chart = only_chunk_with(&chunks, "Placed chart");
        assert_eq!(
            chart,
            chunks.len() - 1,
            "a chart preceding every block of its slide must append, not claim a later block"
        );
        assert!(
            chart > only_chunk_with(&chunks, "Text authored in front of the chart."),
            "the chart must not be placed after text it is authored in front of"
        );

        let mut objects_before_any_block = 0usize;
        parse_to_ir_with_objects(
            CONTENT,
            "odp",
            &mut HashMap::new(),
            &mut HashMap::new(),
            &mut objects_before_any_block,
        )
        .unwrap();
        assert_eq!(
            objects_before_any_block, 2,
            "the walk must total both slides' displaced objects, so the one warning line per file \
             carries 2 — losing a chart's position must be neither silent nor counted per section"
        );
    }

    /// A presentation frame carries no `text:anchor-type` — it is placed on a slide rather than
    /// in a text flow — so the slide's own element order is the position. The chart is anchored
    /// on the FIRST of two slides and must land between the two slides' chunks.
    ///
    /// Appending puts it after the second slide, so this fails if the placement is reverted.
    #[test]
    fn an_odp_chart_lands_in_its_own_slide_after_the_containing_block() {
        let odp = make_odf_zip_with_chart(
            r#"<?xml version='1.0' encoding='UTF-8'?>
<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0" xmlns:draw="urn:oasis:names:tc:opendocument:xmlns:drawing:1.0" xmlns:xlink="http://www.w3.org/1999/xlink">
<office:body><office:presentation>
<draw:page draw:name="Slide1">
<draw:frame><draw:text-box><text:h text:outline-level="1">First Slide</text:h><text:p>The chart belongs after this.</text:p></draw:text-box></draw:frame>
<draw:frame><draw:object xlink:href="./Object 1"/></draw:frame>
</draw:page>
<draw:page draw:name="Slide2">
<draw:frame><draw:text-box><text:h text:outline-level="1">Second Slide</text:h><text:p>glossa sample tail text.</text:p></draw:text-box></draw:frame>
</draw:page>
</office:presentation></office:body></office:document-content>"#,
        );
        let chunks = extract(&odp, "placed.odp");
        let slide_one = only_chunk_with(&chunks, "The chart belongs after this.");
        let chart = only_chunk_with(&chunks, "Placed chart");
        let slide_two = only_chunk_with(&chunks, "glossa sample tail text.");
        assert_eq!(chart, slide_one + 1, "chart not inside its own slide");
        assert_eq!(slide_two, chart + 1, "chart appended past the next slide");
    }

    const ODS_ANCHORED: &[u8] = include_bytes!("../../tests/fixtures/sample_chart_anchored.ods");
    const ODS_MULTI_SHEET: &[u8] =
        include_bytes!("../../tests/fixtures/sample_chart_multi_sheet.ods");

    /// A spreadsheet chart lands inside the section of the sheet it is anchored in — right after
    /// that sheet's table — rather than after every sheet in the file.
    ///
    /// `sample_chart_anchored.ods` has two sheets (`Sheet1`, then `Data`) and its one
    /// `<draw:object>` sits in `Sheet1`, so placement and appending are genuinely different
    /// sequences here. Both bounds are asserted: appending puts the chart after `Data`, so the
    /// second assertion fails if the splice is removed.
    #[test]
    fn an_ods_chart_lands_after_its_own_sheet() {
        let chunks = extract(ODS_ANCHORED, "sample_chart_anchored.ods");
        let sheet_one = only_chunk_with(&chunks, "glossa sample");
        let chart = only_chunk_with(&chunks, "Chart: Sales by quarter");
        let data = only_chunk_with(&chunks, "dup");
        assert_eq!(chart, sheet_one + 1, "chart not right after its own sheet");
        assert_eq!(data, chart + 1, "chart appended past the following sheet");
    }

    /// The multi-sheet case, and the reason a span carries its section index: every ODS sheet's
    /// table is element 0 of its own section, so element indices repeat across sheets while chunk
    /// indices do not. A lookup that matched on the element index alone would resolve both charts
    /// below to the first sheet's chunk.
    ///
    /// One chart is on the LAST sheet deliberately — that is where "placed after its own sheet"
    /// and "appended at the end" would otherwise coincide and a bug could hide. With two charts
    /// they do not coincide: appending yields `… Middle, Last, First chart, Last chart`, so the
    /// last chart's own assertion fails too.
    #[test]
    fn charts_on_two_different_sheets_each_land_after_their_own() {
        let chunks = extract(ODS_MULTI_SHEET, "sample_chart_multi_sheet.ods");
        let sheet_one = only_chunk_with(&chunks, "glossa sample first sheet");
        let first_chart = only_chunk_with(&chunks, "Chart: First sheet chart");
        let middle = only_chunk_with(&chunks, "middle sheet with no chart");
        let last = only_chunk_with(&chunks, "last sheet row");
        let last_chart = only_chunk_with(&chunks, "Chart: Last sheet chart");

        assert_eq!(
            first_chart,
            sheet_one + 1,
            "the first sheet's chart is not inside its own sheet's slot: {:?}",
            chunks.iter().map(|c| c.text.as_str()).collect::<Vec<_>>()
        );
        assert_eq!(
            middle,
            first_chart + 1,
            "the first sheet's chart was pushed past the sheets that follow it"
        );
        assert_eq!(
            last_chart,
            last + 1,
            "the last sheet's chart is not inside its own sheet's slot"
        );
        // And each chart kept its own data, so a swapped pair of anchors cannot pass.
        assert!(
            chunks[first_chart].text.contains("11.1"),
            "wrong chart placed on the first sheet: {:?}",
            chunks[first_chart].text
        );
        assert!(
            chunks[last_chart].text.contains("33.3"),
            "wrong chart placed on the last sheet: {:?}",
            chunks[last_chart].text
        );
    }

    /// The ods half of the chartless guarantee, recomputed rather than pinned as literals for the
    /// same reason as `chartless_odt_and_odp_chunk_exactly_as_before`: the right-hand side below
    /// IS the pre-change path, since `chunk_ir`'s signature never moved.
    #[test]
    fn a_chartless_ods_chunks_exactly_as_before() {
        let path = Path::new("plain.ods");
        let xml = read_content_xml(ODS, path).unwrap();
        let mut ir = parse_to_ir(&xml, "ods").unwrap();
        expand_merged_tables(&mut ir);
        let before = crate::extract::office_chunk::chunk_ir(path, &ir, "ods");
        assert!(
            before.len() > 1,
            "sample.ods needs more than one chunk to be worth comparing: {before:?}"
        );
        assert_eq!(
            OdfExtractor.extract(path, ODS).unwrap(),
            before,
            "sample.ods chunked differently than the pre-change path"
        );
    }

    /// The guarantee for the overwhelming majority of files: a document with no embedded object
    /// gets the chunk sequence it always got, `Location` and all.
    ///
    /// "As before" is recomputed rather than pinned as literals — the pre-change path was
    /// `parse_to_ir` + `expand_merged_tables` + `chunk_ir`, and `chunk_ir`'s signature never
    /// moved, so the right-hand side below IS the old code path rather than a restatement of the
    /// new one.
    #[test]
    fn chartless_odt_and_odp_chunk_exactly_as_before() {
        for (bytes, name, ext) in [(ODT, "plain.odt", "odt"), (ODP, "plain.odp", "odp")] {
            let path = Path::new(name);
            let xml = read_content_xml(bytes, path).unwrap();
            let mut ir = parse_to_ir(&xml, ext).unwrap();
            expand_merged_tables(&mut ir);
            let before = crate::extract::office_chunk::chunk_ir(path, &ir, ext);
            assert!(
                before.len() > 1,
                "{name} needs more than one chunk to be worth comparing: {before:?}"
            );
            assert_eq!(
                OdfExtractor.extract(path, bytes).unwrap(),
                before,
                "{name} chunked differently than the pre-change path"
            );
        }
    }
}
