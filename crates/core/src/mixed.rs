//! Mixed-language songs (Dutch with English lines, or the other way round).
//!
//! Whisper transcribes a whole file in one language. In a mixed song the
//! other language's lines still come through, but words that sound alike get
//! the wrong one ("Ik close my eyes" for "I close my eyes"), and auto-detect
//! has to label the song as one or the other.
//!
//! So the song is transcribed once per language, and for each stretch of the
//! song the version Whisper was more confident about is kept. Segment
//! boundaries differ between the two passes, so segments that overlap
//! substantially are grouped first and a whole group is taken from one pass:
//! that never duplicates or drops words where the passes split lines
//! differently.

use crate::Segment;

/// A segment with Whisper's confidence in its text tokens.
#[derive(Debug, Clone)]
pub struct Scored {
    pub segment: Segment,
    /// Sum of ln(p) over the text tokens.
    pub logp_sum: f32,
    pub tokens: u32,
}

impl Scored {
    fn duration(&self) -> u64 {
        self.segment
            .end_ms
            .saturating_sub(self.segment.start_ms)
            .max(1)
    }
}

/// Two segments belong together when they share at least this much of the shorter one.
const MIN_SHARED: f32 = 0.4;

/// What [`merge`] decided, for logging and the language label.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct MergeReport {
    /// Groups taken from each pass.
    pub groups_a: usize,
    pub groups_b: usize,
    /// One line per group: start time, chosen side, both scores and texts.
    pub decisions: Vec<String>,
}

/// Drop segments that [`crate::cleanup::clean_text`] would throw away anyway
/// ("ZANG EN MUZIEK", subtitle credits, "***"). Whisper is often very sure of
/// those, so left in they would outscore the real lyrics of the other pass.
pub fn drop_junk(pass: Vec<Scored>) -> Vec<Scored> {
    pass.into_iter()
        .filter(|s| crate::cleanup::clean_text(&s.segment.text).is_some())
        .collect()
}

/// Merge pass `a` and pass `b` (each in time order), keeping per group the
/// pass with the higher mean token log-probability. Ties go to `a`.
pub fn merge(a: &[Scored], b: &[Scored]) -> (Vec<Segment>, MergeReport) {
    // Union-find over a (0..a.len()) and b (a.len()..).
    let n = a.len() + b.len();
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    for (i, sa) in a.iter().enumerate() {
        for (j, sb) in b.iter().enumerate() {
            let start = sa.segment.start_ms.max(sb.segment.start_ms);
            let end = sa.segment.end_ms.min(sb.segment.end_ms);
            if end <= start {
                continue;
            }
            let shared = (end - start) as f32 / sa.duration().min(sb.duration()) as f32;
            if shared >= MIN_SHARED {
                let (ra, rb) = (find(&mut parent, i), find(&mut parent, a.len() + j));
                parent[ra] = rb;
            }
        }
    }

    // Collect groups in time order of their first segment.
    let mut groups: Vec<(u64, Vec<usize>, Vec<usize>)> = Vec::new();
    let mut index_of_root = std::collections::HashMap::new();
    let mut order: Vec<(u64, usize)> = a
        .iter()
        .enumerate()
        .map(|(i, s)| (s.segment.start_ms, i))
        .chain(
            b.iter()
                .enumerate()
                .map(|(j, s)| (s.segment.start_ms, a.len() + j)),
        )
        .collect();
    order.sort();
    for (start, k) in order {
        let root = find(&mut parent, k);
        let g = *index_of_root.entry(root).or_insert_with(|| {
            groups.push((start, Vec::new(), Vec::new()));
            groups.len() - 1
        });
        if k < a.len() {
            groups[g].1.push(k);
        } else {
            groups[g].2.push(k - a.len());
        }
    }

    let mut report = MergeReport::default();
    let mut out = Vec::new();
    for (start, ga, gb) in groups {
        let mean = |items: &[usize], side: &[Scored]| -> Option<f32> {
            let (sum, count) = items.iter().fold((0.0f32, 0u32), |(s, c), &i| {
                (s + side[i].logp_sum, c + side[i].tokens)
            });
            (count > 0).then(|| sum / count as f32)
        };
        let (ma, mb) = (mean(&ga, a), mean(&gb, b));
        let take_a = match (ma, mb) {
            (Some(x), Some(y)) => x >= y,
            (Some(_), None) => true,
            (None, Some(_)) => false,
            (None, None) => !ga.is_empty(),
        };
        let text = |items: &[usize], side: &[Scored]| {
            items
                .iter()
                .map(|&i| side[i].segment.text.trim())
                .collect::<Vec<_>>()
                .join(" / ")
        };
        report.decisions.push(format!(
            "{:>6.1}s {}  a={:>6} {:?}  b={:>6} {:?}",
            start as f32 / 1000.0,
            if take_a { "A" } else { "B" },
            ma.map(|m| format!("{m:.2}")).unwrap_or_else(|| "-".into()),
            text(&ga, a),
            mb.map(|m| format!("{m:.2}")).unwrap_or_else(|| "-".into()),
            text(&gb, b),
        ));
        if take_a {
            report.groups_a += 1;
            out.extend(ga.iter().map(|&i| a[i].segment.clone()));
        } else {
            report.groups_b += 1;
            out.extend(gb.iter().map(|&i| b[i].segment.clone()));
        }
    }
    out.sort_by_key(|s| s.start_ms);
    (out, report)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(start: u64, end: u64, text: &str, mean: f32) -> Scored {
        Scored {
            segment: Segment {
                start_ms: start,
                end_ms: end,
                text: text.into(),
                words: Vec::new(),
            },
            logp_sum: mean * 4.0,
            tokens: 4,
        }
    }

    #[test]
    fn picks_the_more_confident_pass_per_stretch() {
        let nl = [
            s(0, 4000, "Mijn moeite weg", -0.2),
            s(4000, 8000, "Ik close my eyes", -0.9),
        ];
        let en = [
            s(0, 4000, "My mother back", -1.1),
            s(4100, 8000, "I close my eyes", -0.3),
        ];
        let (out, report) = merge(&nl, &en);
        let texts: Vec<_> = out.iter().map(|s| s.text.as_str()).collect();
        assert_eq!(texts, ["Mijn moeite weg", "I close my eyes"]);
        assert_eq!((report.groups_a, report.groups_b), (1, 1));
    }

    #[test]
    fn differently_split_lines_move_as_one_group() {
        // Pass a has one long segment, pass b splits the same words in two.
        let a = [s(0, 8000, "one two three four", -0.5)];
        let b = [
            s(0, 4000, "one two", -0.2),
            s(4000, 8000, "three four", -0.2),
        ];
        let (out, _) = merge(&a, &b);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].text, "one two");
        assert_eq!(out[1].text, "three four");
    }

    #[test]
    fn keeps_lines_only_one_pass_heard() {
        let a = [s(0, 2000, "only in a", -0.5)];
        let b = [s(5000, 7000, "only in b", -0.5)];
        let (out, _) = merge(&a, &b);
        assert_eq!(out.len(), 2);
    }

    #[test]
    fn junk_never_beats_lyrics() {
        let a = drop_junk(vec![
            s(0, 4000, "ZANG EN MUZIEK", -0.02),
            s(4000, 8000, "***", -0.01),
        ]);
        let b = drop_junk(vec![s(
            0,
            4000,
            "Why am I starting to feel so alone?",
            -0.10,
        )]);
        let (out, report) = merge(&a, &b);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].text, "Why am I starting to feel so alone?");
        assert_eq!((report.groups_a, report.groups_b), (0, 1));
    }
}
