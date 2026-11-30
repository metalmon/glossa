//! `fd`'s two argument grammars: the one `--changed-within`/`--changed-before` take, and the one
//! `-S/--size` takes. They share no code — different units, and only size carries a sign.

use anyhow::{bail, Result};

/// A `-S/--size` bound. `fd`'s leading sign is the comparison: `+` is a floor, `-` a ceiling, and
/// a bare number is an exact byte count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SizeBound {
    AtLeast(u64),
    AtMost(u64),
    Exactly(u64),
}

/// `fd`'s `--changed-within`/`--changed-before` argument, resolved against `as_of_secs` into an
/// absolute epoch-seconds bound so no caller re-derives "now". Takes fd's relative forms (`1d`,
/// `36h`, `35min`, `2weeks`), its `@<unix-ts>` form, and the absolute dates
/// [`crate::graph::temporal::normalize_point`] accepts plus fd's space-separated datetime.
pub fn parse_when(s: &str, as_of_secs: u64) -> Result<u64> {
    let s = s.trim();
    if s.is_empty() {
        bail!("empty date/duration: write a duration like '2weeks' or a date like '2026-10-27'");
    }
    if let Some(ts) = s.strip_prefix('@') {
        return ts
            .parse::<u64>()
            .map_err(|_| anyhow::anyhow!("'@' takes a unix timestamp in seconds, got '{ts}'"));
    }
    let digits = s.len() - s.trim_start_matches(|c: char| c.is_ascii_digit()).len();
    if digits > 0 {
        if let Some(secs) = duration_unit_secs(&s[digits..]) {
            let n: u64 = s[..digits].parse()?;
            let back = n.checked_mul(secs).ok_or_else(|| {
                anyhow::anyhow!("duration '{s}' is too large to resolve against the as-of")
            })?;
            return Ok(as_of_secs.saturating_sub(back));
        }
    }
    let iso = crate::graph::temporal::normalize_point(&as_rfc3339_candidate(s))?;
    let secs = crate::graph::temporal::rfc3339_to_epoch(&iso)
        .ok_or_else(|| anyhow::anyhow!("date '{s}' is outside the representable range"))?;
    u64::try_from(secs).map_err(|_| anyhow::anyhow!("date '{s}' is before the unix epoch"))
}

/// fd writes `YYYY-MM-DD HH:MM:SS`, which `normalize_point` does not take (it wants an exact
/// 20-char `…Z`). Every other form is handed over untouched.
fn as_rfc3339_candidate(s: &str) -> String {
    if s.len() == 19 && s.as_bytes()[10] == b' ' {
        format!("{}T{}Z", &s[..10], &s[11..])
    } else {
        s.to_string()
    }
}

/// Seconds per unit, for the units `fd` takes. `month` is 30 days and `year` 365, as fd has it.
fn duration_unit_secs(unit: &str) -> Option<u64> {
    Some(match unit {
        "s" | "sec" | "secs" | "second" | "seconds" => 1,
        "m" | "min" | "mins" | "minute" | "minutes" => 60,
        "h" | "hour" | "hours" => 3_600,
        "d" | "day" | "days" => 86_400,
        "week" | "weeks" => 7 * 86_400,
        "month" | "months" => 30 * 86_400,
        "year" | "years" => 365 * 86_400,
        _ => return None,
    })
}

/// `fd`'s `-S/--size` argument: an optional `+`/`-`, a byte count, and an optional unit — decimal
/// `b/k/m/g/t` or binary `ki/mi/gi/ti`, case-insensitively. Deliberately NOT shared with
/// [`parse_when`]: a time unit here is an error, not a quantity.
pub fn parse_size(s: &str) -> Result<SizeBound> {
    let s = s.trim();
    let (sign, rest) = match s.as_bytes().first() {
        Some(b'+') => (Some(true), &s[1..]),
        Some(b'-') => (Some(false), &s[1..]),
        _ => (None, s),
    };
    let digits = rest.len() - rest.trim_start_matches(|c: char| c.is_ascii_digit()).len();
    if digits == 0 {
        bail!("size '{s}' has no byte count: write it like '+10k', '-1M' or '512'");
    }
    let n: u64 = rest[..digits].parse()?;
    let unit = rest[digits..].to_ascii_lowercase();
    let factor = size_unit_factor(&unit).ok_or_else(|| {
        anyhow::anyhow!("'{unit}' is not a size unit (b, k, m, g, t, ki, mi, gi, ti)")
    })?;
    let bytes = n
        .checked_mul(factor)
        .ok_or_else(|| anyhow::anyhow!("size '{s}' overflows"))?;
    Ok(match sign {
        Some(true) => SizeBound::AtLeast(bytes),
        Some(false) => SizeBound::AtMost(bytes),
        None => SizeBound::Exactly(bytes),
    })
}

fn size_unit_factor(unit: &str) -> Option<u64> {
    Some(match unit {
        "" | "b" => 1,
        "k" => 1_000,
        "m" => 1_000_000,
        "g" => 1_000_000_000,
        "t" => 1_000_000_000_000,
        "ki" => 1 << 10,
        "mi" => 1 << 20,
        "gi" => 1 << 30,
        "ti" => 1 << 40,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_when_accepts_fds_relative_forms() {
        let now = 1_700_000_000u64;
        assert_eq!(parse_when("1d", now).unwrap(), now - 86_400);
        assert_eq!(parse_when("36h", now).unwrap(), now - 36 * 3_600);
        assert_eq!(parse_when("35min", now).unwrap(), now - 35 * 60);
        assert_eq!(parse_when("2weeks", now).unwrap(), now - 14 * 86_400);
        assert_eq!(parse_when("@1699999999", now).unwrap(), 1_699_999_999);
    }

    #[test]
    fn parse_when_accepts_absolute_dates_including_fds_datetime() {
        // `normalize_point` takes Y, Y-M, Y-M-D and an exact 20-char ...Z; fd also writes a space-
        // separated datetime, which it does not take. Asserted through `epoch_to_rfc3339`, the
        // already-tested forward direction, so a plausible-but-wrong epoch cannot pass.
        let secs = parse_when("2026-10-27", 0).unwrap();
        assert_eq!(
            crate::graph::temporal::epoch_to_rfc3339(secs as i64),
            "2026-10-27T00:00:00Z"
        );
        let secs = parse_when("2026-10-27 10:00:00", 0).unwrap();
        assert_eq!(
            crate::graph::temporal::epoch_to_rfc3339(secs as i64),
            "2026-10-27T10:00:00Z"
        );
    }

    #[test]
    fn parse_when_rejects_rather_than_guesses() {
        for bad in ["", "yesterday", "1x", "-1d", "@", "@abc", "2026-13-01"] {
            let Err(e) = parse_when(bad, 0) else {
                panic!("{bad} must be rejected");
            };
            assert!(!e.to_string().is_empty());
        }
    }

    #[test]
    fn parse_size_follows_fds_sign_and_units() {
        assert_eq!(parse_size("+10k").unwrap(), SizeBound::AtLeast(10_000));
        assert_eq!(parse_size("-1M").unwrap(), SizeBound::AtMost(1_000_000));
        assert_eq!(parse_size("512").unwrap(), SizeBound::Exactly(512));
        assert_eq!(parse_size("+1ki").unwrap(), SizeBound::AtLeast(1_024));
        assert!(parse_size("10d").is_err(), "a time unit is not a size unit");
    }
}
