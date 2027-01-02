#![allow(clippy::iter_nth_zero)]

use fixedbitset::FixedBitSet;

#[cfg(target_family = "wasm")]
use wasm_bindgen_test::*;
#[cfg(target_family = "wasm")]
wasm_bindgen_test::wasm_bindgen_test_configure!(run_in_browser);

extern crate alloc;

fn build_pattern_bitsets() -> alloc::vec::Vec<FixedBitSet> {
    let mut sets = alloc::vec::Vec::new();
    let lengths: &[usize] = if cfg!(miri) {
        &[0, 1, 63, 64, 65, 320]
    } else {
        &[
            0, 1, 2, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 513, 700,
        ]
    };

    for &len in lengths {
        // Empty
        sets.push(FixedBitSet::with_capacity(len));

        // Full
        let mut full = FixedBitSet::with_capacity(len);
        full.insert_range(..);
        sets.push(full);

        // Alternating (50% density)
        let mut alt = FixedBitSet::with_capacity(len);
        for i in (0..len).step_by(2) {
            alt.insert(i);
        }
        sets.push(alt);

        // Boundary single bits
        if len > 0 {
            let mut edges = FixedBitSet::with_capacity(len);
            edges.insert(0);
            edges.insert(len - 1);
            for b in [31, 32, 63, 64, 127, 128, 255, 256] {
                if b < len {
                    edges.insert(b);
                }
            }
            sets.push(edges);
        }

        // Sparse (every 17th bit)
        let mut sparse = FixedBitSet::with_capacity(len);
        for i in (0..len).step_by(17) {
            sparse.insert(i);
        }
        sets.push(sparse);

        // Dense (missing every 17th bit)
        let mut dense = FixedBitSet::with_capacity(len);
        dense.insert_range(..);
        for i in (0..len).step_by(17) {
            dense.remove(i);
        }
        sets.push(dense);

        // Pseudo-random
        let mut prng = FixedBitSet::with_capacity(len);
        let mut state = 0x1234_5678_9abc_def0u64 ^ (len as u64);
        for i in 0..len {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            if state & 1 != 0 {
                prng.insert(i);
            }
        }
        sets.push(prng);
    }

    sets
}

fn check_double_ended_ones<I>(mut make_iter: impl FnMut() -> I, expected: &[usize])
where
    I: DoubleEndedIterator<Item = usize>,
{
    // count() and last() on fresh iterator
    assert_eq!(make_iter().count(), expected.len());
    assert_eq!(make_iter().last(), expected.last().copied());

    // Exhaustion with huge n
    {
        let mut it = make_iter();
        assert_eq!(it.nth(usize::MAX), None);
        assert_eq!(it.next(), None);
        assert_eq!(it.next_back(), None);
        assert_eq!(it.nth(0), None);
        assert_eq!(it.nth_back(0), None);
        assert_eq!(it.size_hint().0, 0);
        assert_eq!(it.count(), 0);
    }
    {
        let mut it = make_iter();
        assert_eq!(it.nth_back(usize::MAX), None);
        assert_eq!(it.next(), None);
        assert_eq!(it.next_back(), None);
        assert_eq!(it.nth(0), None);
        assert_eq!(it.nth_back(0), None);
        assert_eq!(it.size_hint().0, 0);
        assert_eq!(it.count(), 0);
    }

    // Direct nth(k) and nth_back(k) on selected indices including boundaries and past-end
    let mut indices = if cfg!(miri) {
        alloc::vec![0, 1, 63, 64, 256]
    } else {
        alloc::vec![0, 1, 2, 31, 32, 63, 64, 65, 255, 256, 257]
    };
    if !expected.is_empty() {
        indices.push(expected.len() - 1);
        indices.push(expected.len() / 2);
    }
    indices.push(expected.len());
    indices.push(expected.len() + 1);
    indices.push(expected.len() + 500);

    for &k in &indices {
        let mut it = make_iter();
        assert_eq!(it.nth(k), expected.get(k).copied());
        let rem = if k < expected.len() {
            &expected[k + 1..]
        } else {
            &[]
        };
        assert_eq!(it.size_hint().0, 0);
        assert!(it.size_hint().1.unwrap() >= rem.len());
        let collected: alloc::vec::Vec<usize> = it.collect();
        assert_eq!(collected, rem);

        let mut it_back = make_iter();
        let expected_back = if k < expected.len() {
            Some(expected[expected.len() - 1 - k])
        } else {
            None
        };
        assert_eq!(it_back.nth_back(k), expected_back);
        let rem_back = if k < expected.len() {
            &expected[..expected.len() - 1 - k]
        } else {
            &[]
        };
        assert_eq!(it_back.size_hint().0, 0);
        assert!(it_back.size_hint().1.unwrap() >= rem_back.len());
        let collected_back: alloc::vec::Vec<usize> = it_back.collect();
        assert_eq!(collected_back, rem_back);
    }

    // Repeated stepping from front and back
    let steps: &[usize] = if cfg!(miri) {
        &[0, 1, 64, 260]
    } else {
        &[0, 1, 2, 7, 31, 63, 64, 65, 260]
    };
    for &step in steps {
        let mut it = make_iter();
        let mut ref_it = expected.iter().copied();
        loop {
            let a = it.nth(step);
            let b = ref_it.nth(step);
            assert_eq!(a, b);
            if a.is_none() {
                assert_eq!(it.next(), None);
                assert_eq!(it.next_back(), None);
                break;
            }
        }

        let mut it = make_iter();
        let mut ref_it = expected.iter().copied();
        loop {
            let a = it.nth_back(step);
            let b = ref_it.nth_back(step);
            assert_eq!(a, b);
            if a.is_none() {
                assert_eq!(it.next(), None);
                assert_eq!(it.next_back(), None);
                break;
            }
        }
    }

    // Interleaved next / next_back / nth / nth_back until meeting in the middle
    let jumps: &[usize] = if cfg!(miri) {
        &[0, 3, 64]
    } else {
        &[0, 1, 3, 17, 64, 130]
    };
    for &jump in jumps {
        let mut it = make_iter();
        let mut ref_it = expected.iter().copied();
        let mut turn = 0usize;
        loop {
            let (a, b) = match turn % 4 {
                0 => (it.next(), ref_it.next()),
                1 => (it.next_back(), ref_it.next_back()),
                2 => (it.nth(jump), ref_it.nth(jump)),
                _ => (it.nth_back(jump), ref_it.nth_back(jump)),
            };
            assert_eq!(a, b);
            let (lo, hi) = it.size_hint();
            assert_eq!(lo, 0);
            assert!(hi.unwrap() >= ref_it.len());
            if a.is_none() {
                assert_eq!(it.count(), 0);
                break;
            }
            turn += 1;
        }
    }

    // Partial consumption followed by count() and last()
    if expected.len() >= 3 {
        let mut it = make_iter();
        assert_eq!(it.next(), Some(expected[0]));
        assert_eq!(it.next_back(), Some(expected[expected.len() - 1]));
        assert_eq!(it.count(), expected.len() - 2);

        let mut it = make_iter();
        assert_eq!(it.nth(1), Some(expected[1]));
        assert_eq!(it.last(), expected.last().copied());
    }
}

#[test]
#[cfg_attr(target_family = "wasm", wasm_bindgen_test)]
fn ones_nth_nth_back_count_last() {
    for fb in build_pattern_bitsets() {
        let expected: alloc::vec::Vec<usize> = (0..fb.len()).filter(|&i| fb.contains(i)).collect();
        check_double_ended_ones(|| fb.ones(), &expected);
        check_double_ended_ones(|| fb.clone().into_ones(), &expected);
    }
}

#[test]
#[cfg_attr(target_family = "wasm", wasm_bindgen_test)]
fn zeroes_nth_count_last() {
    for fb in build_pattern_bitsets() {
        let expected: alloc::vec::Vec<usize> = (0..fb.len()).filter(|&i| !fb.contains(i)).collect();

        assert_eq!(fb.zeroes().count(), expected.len());
        assert_eq!(fb.zeroes().last(), expected.last().copied());

        // Exhaustion with huge n
        {
            let mut it = fb.zeroes();
            assert_eq!(it.nth(usize::MAX), None);
            assert_eq!(it.next(), None);
            assert_eq!(it.nth(0), None);
            assert_eq!(it.count(), 0);
        }

        let mut indices = if cfg!(miri) {
            alloc::vec![0, 1, 63, 64, 256]
        } else {
            alloc::vec![0, 1, 2, 31, 32, 63, 64, 65, 255, 256, 257]
        };
        if !expected.is_empty() {
            indices.push(expected.len() - 1);
            indices.push(expected.len() / 2);
        }
        indices.push(expected.len());
        indices.push(expected.len() + 1);
        indices.push(expected.len() + 500);

        for &k in &indices {
            let mut it = fb.zeroes();
            assert_eq!(it.nth(k), expected.get(k).copied());
            let rem = if k < expected.len() {
                &expected[k + 1..]
            } else {
                &[]
            };
            let collected: alloc::vec::Vec<usize> = it.collect();
            assert_eq!(collected, rem);
        }

        // Repeated stepping
        let steps: &[usize] = if cfg!(miri) {
            &[0, 1, 64, 260]
        } else {
            &[0, 1, 2, 7, 31, 63, 64, 65, 260]
        };
        for &step in steps {
            let mut it = fb.zeroes();
            let mut ref_it = expected.iter().copied();
            loop {
                let a = it.nth(step);
                let b = ref_it.nth(step);
                assert_eq!(a, b);
                if a.is_none() {
                    assert_eq!(it.next(), None);
                    break;
                }
            }
        }

        // Partial next() followed by count() / last() / nth()
        if expected.len() >= 3 {
            let mut it = fb.zeroes();
            assert_eq!(it.next(), Some(expected[0]));
            assert_eq!(it.count(), expected.len() - 1);

            let mut it = fb.zeroes();
            assert_eq!(it.next(), Some(expected[0]));
            assert_eq!(it.last(), expected.last().copied());
        }

        // Fully exhausted via next() then count() / last() / nth()
        {
            let mut it = fb.zeroes();
            while it.next().is_some() {}
            assert_eq!(it.next(), None);
            assert_eq!(it.nth(0), None);
            assert_eq!(it.nth(5), None);
            assert_eq!(it.count(), 0);
        }
        {
            let mut it = fb.zeroes();
            while it.next().is_some() {}
            assert_eq!(it.last(), None);
        }
    }
}
