//! Valid-time date handling: normalize ISO-8601 (date granularities + strict
//! RFC3339 UTC) to a fixed-width, lexicographically-comparable string, and derive
//! per-node temporal status. Hand-rolled — no date crate. EDTF (`~`/`?`/unspecified)
//! is a Phase-4 concern and is rejected here.

use anyhow::{bail, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    Future,
    Current,
    Expired,
    Superseded,
}

fn is_leap(y: i64) -> bool {
    (y % 4 == 0 && y % 100 != 0) || y % 400 == 0
}

fn days_in_month(y: i64, m: u32) -> u32 {
    match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap(y) {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

/// Parse the leading Y / Y-M / Y-M-D; returns (year, month, day-or-None) or None
/// for a full datetime (handled separately).
fn parse_date(s: &str) -> Option<(i64, u32, Option<u32>)> {
    let parts: Vec<&str> = s.split('-').collect();
    // Reject any input that doesn't have exactly 1, 2, or 3 dash-separated segments
    if !(1..=3).contains(&parts.len()) {
        return None;
    }
    let y: i64 = parts.first()?.parse().ok()?;
    // Clamp year to 4 digits (0..=9999) for fixed-width lexicographic ordering
    if !(0..=9999).contains(&y) {
        return None;
    }
    if parts.len() == 1 {
        return Some((y, 0, None));
    }
    let m: u32 = parts.get(1)?.parse().ok()?;
    if !(1..=12).contains(&m) {
        return None;
    }
    if parts.len() == 2 {
        return Some((y, m, None));
    }
    let d: u32 = parts.get(2)?.parse().ok()?;
    if d < 1 || d > days_in_month(y, m) {
        return None;
    }
    Some((y, m, Some(d)))
}

fn edtf_marker(s: &str) -> bool {
    s.contains('~') || s.contains('?') || s.contains('X') || s.contains('x') || s.contains("..")
}

/// A strict `YYYY-MM-DDThh:mm:ssZ` datetime passes through unchanged if valid.
fn passthrough_datetime(s: &str) -> Option<String> {
    // Valid RFC3339 is ASCII-only; reject multi-byte chars to avoid split_at panic
    if !s.is_ascii() {
        return None;
    }
    // exactly 20 chars: 2024-03-01T09:30:00Z
    if s.len() != 20 || !s.ends_with('Z') || s.as_bytes().get(10) != Some(&b'T') {
        return None;
    }
    let (date, rest) = s.split_at(10);
    parse_date(date)?; // validates the date part
    let hms = &rest[1..rest.len() - 1]; // strip 'T' and 'Z'
    let t: Vec<&str> = hms.split(':').collect();
    let (h, mi, se): (u32, u32, u32) = (
        t.first()?.parse().ok()?,
        t.get(1)?.parse().ok()?,
        t.get(2)?.parse().ok()?,
    );
    if h > 23 || mi > 59 || se > 59 {
        return None;
    }
    Some(s.to_string())
}

fn normalize(s: &str, end: bool) -> Result<String> {
    let s = s.trim();
    if s.is_empty() {
        bail!("empty date");
    }
    if edtf_marker(s) {
        bail!("uncertain/EDTF dates ('{s}') are not supported yet (Phase 4)");
    }
    if let Some(dt) = passthrough_datetime(s) {
        return Ok(dt);
    }
    let (y, m, d) = parse_date(s).ok_or_else(|| anyhow::anyhow!("unparseable date: '{s}'"))?;
    let (mm, dd, time) = if m == 0 {
        (
            if end { 12 } else { 1 },
            if end { 31 } else { 1 },
            if end { "23:59:59" } else { "00:00:00" },
        )
    } else if d.is_none() {
        (
            m,
            if end { days_in_month(y, m) } else { 1 },
            if end { "23:59:59" } else { "00:00:00" },
        )
    } else {
        (m, d.unwrap(), if end { "23:59:59" } else { "00:00:00" })
    };
    Ok(format!("{y:04}-{mm:02}-{dd:02}T{time}Z"))
}

pub fn normalize_from(s: &str) -> Result<String> {
    normalize(s, false)
}
pub fn normalize_to(s: &str) -> Result<String> {
    normalize(s, true)
}
pub fn normalize_point(s: &str) -> Result<String> {
    normalize(s, false)
}

/// Unix seconds (UTC) -> the strict `YYYY-MM-DDThh:mm:ssZ` form [`normalize_point`] accepts
/// unchanged. Used as the default "now" reference instant when a caller has neither an explicit
/// `--as-of`/`as_of` nor a `--now` override. Hand-rolled — no date crate (Howard Hinnant's
/// `civil_from_days`: http://howardhinnant.github.io/date_algorithms.html).
pub fn epoch_to_rfc3339(secs: i64) -> String {
    let days = secs.div_euclid(86400);
    let rem = secs.rem_euclid(86400);
    let (h, mi, se) = (rem / 3600, (rem % 3600) / 60, rem % 60);
    let z = days + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = z - era * 146097; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365; // [0, 399]
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = doy - (153 * mp + 2) / 5 + 1; // [1, 31]
    let m = if mp < 10 { mp + 3 } else { mp - 9 }; // [1, 12]
    let y = if m <= 2 { y + 1 } else { y };
    format!("{y:04}-{m:02}-{d:02}T{h:02}:{mi:02}:{se:02}Z")
}

/// Status of a node's interval against instant `at` (all normalized).
pub fn status(from: Option<&str>, to: Option<&str>, superseded: bool, at: &str) -> Status {
    if superseded {
        return Status::Superseded;
    }
    if let Some(f) = from {
        if f > at {
            return Status::Future;
        }
    }
    if let Some(t) = to {
        if t < at {
            return Status::Expired;
        }
    }
    Status::Current
}

/// The inverse of [`epoch_to_rfc3339`]: the strict `YYYY-MM-DDThh:mm:ssZ` form -> unix seconds
/// (UTC), or `None` for anything else. Needed because comparisons against a file's or folder's
/// mtime are integer comparisons in seconds (`fdq`), and only the forward direction existed.
/// Hand-rolled — no date crate (Hinnant's `days_from_civil`, the exact counterpart of the
/// `civil_from_days` above).
pub fn rfc3339_to_epoch(s: &str) -> Option<i64> {
    let b = s.as_bytes();
    if b.len() != 20
        || b[4] != b'-'
        || b[7] != b'-'
        || b[10] != b'T'
        || b[13] != b':'
        || b[16] != b':'
        || b[19] != b'Z'
    {
        return None;
    }
    let num = |r: std::ops::Range<usize>| s.get(r)?.parse::<i64>().ok();
    let (y, m, d) = (num(0..4)?, num(5..7)?, num(8..10)?);
    let (hh, mi, se) = (num(11..13)?, num(14..16)?, num(17..19)?);
    if !(1..=12).contains(&m)
        || d < 1
        || d > i64::from(days_in_month(y, m as u32))
        || hh > 23
        || mi > 59
        || se > 59
    {
        return None;
    }
    // days_from_civil: March-based year, so a leap day lands at the end.
    let y = if m <= 2 { y - 1 } else { y };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400; // [0, 399]
    let mp = if m > 2 { m - 3 } else { m + 9 }; // [0, 11]
    let doy = (153 * mp + 2) / 5 + d - 1; // [0, 365]
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy; // [0, 146096]
    let days = era * 146_097 + doe - 719_468;
    Some(days * 86_400 + hh * 3_600 + mi * 60 + se)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_granularities_to_period_edges() {
        assert_eq!(normalize_from("2024").unwrap(), "2024-01-01T00:00:00Z");
        assert_eq!(normalize_to("2024").unwrap(), "2024-12-31T23:59:59Z");
        assert_eq!(normalize_from("2024-02").unwrap(), "2024-02-01T00:00:00Z");
        assert_eq!(normalize_to("2024-02").unwrap(), "2024-02-29T23:59:59Z"); // leap
        assert_eq!(normalize_to("2023-02").unwrap(), "2023-02-28T23:59:59Z");
        assert_eq!(
            normalize_from("2024-03-01").unwrap(),
            "2024-03-01T00:00:00Z"
        );
        assert_eq!(normalize_to("2024-03-01").unwrap(), "2024-03-01T23:59:59Z");
        assert_eq!(
            normalize_from("2024-03-01T09:30:00Z").unwrap(),
            "2024-03-01T09:30:00Z"
        );
        // ordering holds lexicographically
        assert!(normalize_from("2024-01-01").unwrap() < normalize_to("2024-12-31").unwrap());
    }

    #[test]
    fn normalizes_month_boundaries() {
        // 30-day months
        assert_eq!(normalize_to("2024-04").unwrap(), "2024-04-30T23:59:59Z");
        assert_eq!(normalize_to("2024-06").unwrap(), "2024-06-30T23:59:59Z");
        assert_eq!(normalize_to("2024-09").unwrap(), "2024-09-30T23:59:59Z");
        assert_eq!(normalize_to("2024-11").unwrap(), "2024-11-30T23:59:59Z");
        // 31-day months
        assert_eq!(normalize_to("2024-01").unwrap(), "2024-01-31T23:59:59Z");
        assert_eq!(normalize_to("2024-03").unwrap(), "2024-03-31T23:59:59Z");
        assert_eq!(normalize_to("2024-05").unwrap(), "2024-05-31T23:59:59Z");
        assert_eq!(normalize_to("2024-07").unwrap(), "2024-07-31T23:59:59Z");
        assert_eq!(normalize_to("2024-08").unwrap(), "2024-08-31T23:59:59Z");
        assert_eq!(normalize_to("2024-10").unwrap(), "2024-10-31T23:59:59Z");
        assert_eq!(normalize_to("2024-12").unwrap(), "2024-12-31T23:59:59Z");
    }

    #[test]
    fn normalizes_leap_years_century_rule() {
        // Century divisible by 400 = leap
        assert_eq!(normalize_to("2000-02").unwrap(), "2000-02-29T23:59:59Z");
        // Century not divisible by 400 = not leap
        assert_eq!(normalize_to("1900-02").unwrap(), "1900-02-28T23:59:59Z");
        assert_eq!(normalize_to("1800-02").unwrap(), "1800-02-28T23:59:59Z");
    }

    #[test]
    fn rejects_edtf_and_garbage() {
        // EDTF uncertainty markers
        assert!(normalize_from("~2019").is_err());
        assert!(normalize_from("2019?").is_err());
        assert!(normalize_from("2024-01-01?").is_err());
        assert!(normalize_from("202X-01-01").is_err());
        assert!(normalize_from("202x-01-01").is_err());
        assert!(normalize_from("2024-01-01..2024-01-02").is_err());
        // Malformed dates
        assert!(normalize_from("not-a-date").is_err());
        assert!(normalize_from("2024-13").is_err()); // bad month
                                                     // Trailing garbage (more than 3 dash-separated segments)
        assert!(normalize_from("2024-01-01-99").is_err());
        // 5-digit year (breaks fixed-width lexicographic ordering)
        assert!(normalize_from("12024").is_err());
        assert!(normalize_from("12024-01-01").is_err());
    }

    #[test]
    fn epoch_to_rfc3339_known_instants() {
        assert_eq!(epoch_to_rfc3339(0), "1970-01-01T00:00:00Z");
        assert_eq!(epoch_to_rfc3339(1_704_067_200), "2024-01-01T00:00:00Z");
        assert_eq!(epoch_to_rfc3339(1_719_788_645), "2024-06-30T23:04:05Z");
        // leap day
        assert_eq!(epoch_to_rfc3339(1_709_222_400), "2024-02-29T16:00:00Z");
    }

    #[test]
    fn status_derives() {
        let at = "2024-06-01T00:00:00Z";
        assert_eq!(
            status(Some("2025-01-01T00:00:00Z"), None, false, at),
            Status::Future
        );
        assert_eq!(
            status(
                Some("2024-01-01T00:00:00Z"),
                Some("2024-03-01T23:59:59Z"),
                false,
                at
            ),
            Status::Expired
        );
        assert_eq!(
            status(Some("2024-01-01T00:00:00Z"), None, false, at),
            Status::Current
        );
        assert_eq!(
            status(Some("2024-01-01T00:00:00Z"), None, true, at),
            Status::Superseded
        );
    }

    #[test]
    fn rfc3339_to_epoch_is_the_exact_inverse_of_epoch_to_rfc3339() {
        for e in [
            0i64,
            1,
            86_399,
            86_400,
            951_782_400,
            1_700_000_000,
            4_102_444_800,
        ] {
            assert_eq!(rfc3339_to_epoch(&epoch_to_rfc3339(e)), Some(e), "epoch {e}");
        }
    }

    #[test]
    fn rfc3339_to_epoch_rejects_anything_but_the_strict_20_char_form() {
        for bad in [
            "",
            "2026-10-27",
            "2026-10-27T10:00:00",
            "2026-10-27 10:00:00Z",
            "2026-13-27T10:00:00Z",
            "2026-10-32T10:00:00Z",
            "2026-10-27T25:00:00Z",
            "20261027T100000Z",
        ] {
            assert_eq!(rfc3339_to_epoch(bad), None, "{bad} must be rejected");
        }
    }
}
