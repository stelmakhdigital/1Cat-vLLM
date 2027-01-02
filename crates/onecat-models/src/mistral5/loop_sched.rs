// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Mistral 5 looped-visit schedule (P1, L1).
//
// Pure visit list `(block_idx, pass_idx)`: prelude `0..core_start` once, core
// `core_start..core_end` repeated `num_passes` times, coda `core_end..num_blocks`
// once. At `num_passes == 1` the visits are exactly `0..num_blocks` with pass 0,
// i.e. identical to the stock single-pass order (L2 identity gate).

/// Deterministic visit schedule for one Mistral 5 rank.
#[derive(Clone)]
pub(super) struct LoopSchedule {
    pub visits: Vec<(usize, usize)>,
    pub core_start: usize,
    pub core_end: usize,
    pub num_passes: usize,
}

impl LoopSchedule {
    /// Default core window start (prelude is blocks `0..14`).
    pub(super) const DEFAULT_CORE_START: usize = 14;
    /// Default core window end (coda starts at block 30).
    pub(super) const DEFAULT_CORE_END: usize = 30;

    /// Builds the schedule, clamping the core window into `0..=num_blocks` and
    /// `num_passes` to at least 1 (so `--loop-passes 0` behaves as 1).
    pub(super) fn build(
        num_blocks: usize,
        core_start: usize,
        core_end: usize,
        num_passes: usize,
    ) -> Self {
        let num_passes = num_passes.max(1);
        let core_start = core_start.min(num_blocks);
        let core_end = core_end.clamp(core_start, num_blocks);
        let mut visits = Vec::with_capacity(
            core_start + (core_end - core_start) * num_passes + (num_blocks - core_end),
        );
        for i in 0..core_start {
            visits.push((i, 0));
        }
        for pass in 0..num_passes {
            for i in core_start..core_end {
                visits.push((i, pass));
            }
        }
        for i in core_end..num_blocks {
            visits.push((i, 0));
        }
        Self {
            visits,
            core_start,
            core_end,
            num_passes,
        }
    }

    /// True iff the schedule is the stock order: one sequential pass over every block.
    pub(super) fn is_identity(&self) -> bool {
        self.num_passes == 1
            && self
                .visits
                .iter()
                .enumerate()
                .all(|(idx, &(block, pass))| block == idx && pass == 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_pass_is_identity() {
        let sched = LoopSchedule::build(40, LoopSchedule::DEFAULT_CORE_START, LoopSchedule::DEFAULT_CORE_END, 1);
        assert_eq!(sched.visits.len(), 40);
        assert!(sched.is_identity());
        assert_eq!(sched.visits.first(), Some(&(0, 0)));
        assert_eq!(sched.visits.last(), Some(&(39, 0)));
        assert_eq!(sched.num_passes, 1);
        assert_eq!(sched.core_start, 14);
        assert_eq!(sched.core_end, 30);
    }

    #[test]
    fn two_passes_prepends_prelude_and_repeats_core() {
        let sched = LoopSchedule::build(40, 14, 30, 2);
        // 14 prelude + 16 * 2 core + 10 coda = 56 visits.
        assert_eq!(sched.visits.len(), 56);
        assert!(!sched.is_identity());
        assert_eq!(&sched.visits[..14], (0..14).map(|i| (i, 0)).collect::<Vec<_>>().as_slice());
        // Core pass 0, then pass 1.
        assert_eq!(sched.visits[14], (14, 0));
        assert_eq!(sched.visits[29], (29, 0));
        assert_eq!(sched.visits[30], (14, 1));
        assert_eq!(sched.visits[45], (29, 1));
        // Coda follows the last core pass, not `core_end + 1` relative to a block.
        assert_eq!(&sched.visits[46..], (30..40).map(|i| (i, 0)).collect::<Vec<_>>().as_slice());
    }

    #[test]
    fn three_passes_repeat_core_three_times() {
        let sched = LoopSchedule::build(40, 14, 30, 3);
        // 14 + 16 * 3 + 10 = 72 visits.
        assert_eq!(sched.visits.len(), 72);
        assert_eq!(sched.num_passes, 3);
        assert_eq!(sched.visits[46], (14, 2));
        assert_eq!(sched.visits[61], (29, 2));
        assert_eq!(sched.visits[62], (30, 0));
    }

    #[test]
    fn empty_coda_ends_on_last_core_visit() {
        let sched = LoopSchedule::build(30, 14, 30, 2);
        // 14 prelude + 16 * 2 core = 46 visits; last visit is core pass 1.
        assert_eq!(sched.visits.len(), 46);
        assert_eq!(sched.core_end, 30);
        assert_eq!(sched.visits.last(), Some(&(29, 1)));
    }

    #[test]
    fn zero_passes_clamps_to_one_identity() {
        let sched = LoopSchedule::build(40, 14, 30, 0);
        assert_eq!(sched.num_passes, 1);
        assert_eq!(sched.visits.len(), 40);
        assert!(sched.is_identity());
    }

    #[test]
    fn core_window_clamps_to_num_blocks() {
        let sched = LoopSchedule::build(10, 14, 30, 2);
        assert_eq!(sched.core_start, 10);
        assert_eq!(sched.core_end, 10);
        assert_eq!(sched.visits.len(), 10);
        // Empty core: every visit is prelude with pass 0, despite num_passes=2.
        assert!(sched.visits.iter().enumerate().all(|(idx, &(b, p))| b == idx && p == 0));

        let sched = LoopSchedule::build(40, 30, 14, 1);
        assert_eq!(sched.core_start, 30);
        assert_eq!(sched.core_end, 30);
        assert_eq!(sched.visits.len(), 40);
        assert!(sched.is_identity());
    }
}
