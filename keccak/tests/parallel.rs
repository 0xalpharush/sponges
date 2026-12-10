//! Tests for the `parallel` crate feature
#![cfg(feature = "parallel")]
use core::array;
use hybrid_array::Array;
use keccak::{Backend, BackendClosure, State1600};

const N: usize = 50;

/// Test that we get the same result for scalar and parallel functions.
fn test_fn<B: Backend>() {
    let f1600 = B::get_f1600();
    let par_f1600 = B::get_par_f1600();

    let mut buf: [State1600; N] = array::from_fn(|i| array::from_fn(|_| i as u64));
    let expected: [State1600; N] = buf.map(|mut s| {
        f1600(&mut s);
        s
    });

    let (chunks, tail) = Array::slice_as_chunks_mut(&mut buf[..]);

    chunks.iter_mut().for_each(par_f1600);
    tail.iter_mut().for_each(f1600);

    assert_eq!(buf, expected);
}

#[test]
fn keccak_par_f1600() {
    struct Closure;

    impl BackendClosure for Closure {
        fn call_once<B: Backend>(self) {
            test_fn::<B>();
        }
    }

    keccak::Keccak::new().with_backend(Closure);
}

/// Test the first-block function against the scalar one for a rate and an output length.
fn test_first_block<B: Backend, const RATE: usize, const OUT: usize>() {
    let f1600 = B::get_f1600();
    let first_block = B::get_par_f1600_first_block::<RATE, OUT>();

    let mut block: [Array<u64, B::ParSize1600>; RATE] = array::from_fn(|_| Array::default());
    for (i, lane) in block.iter_mut().enumerate() {
        for (k, word) in lane.iter_mut().enumerate() {
            *word = 0x9e37_79b9_7f4a_7c15_u64.wrapping_mul((25 * k + i + 1) as u64);
        }
    }
    let mut out: [Array<u64, B::ParSize1600>; OUT] = array::from_fn(|_| Array::default());
    first_block(&block, &mut out);

    for k in 0..block[0].len() {
        let mut state = State1600::default();
        for (word, lane) in state.iter_mut().zip(&block) {
            *word = lane[k];
        }
        f1600(&mut state);
        for (word, lane) in state.iter().zip(&out) {
            assert_eq!(lane[k], *word);
        }
    }
}

#[test]
fn keccak_par_f1600_first_block() {
    struct Closure;

    impl BackendClosure for Closure {
        fn call_once<B: Backend>(self) {
            test_first_block::<B, 17, 2>();
            test_first_block::<B, 17, 3>();
            test_first_block::<B, 17, 4>();
            test_first_block::<B, 17, 5>();
            test_first_block::<B, 21, 21>();
            test_first_block::<B, 1, 1>();
            test_first_block::<B, 8, 6>();
            test_first_block::<B, 25, 25>();
        }
    }

    keccak::Keccak::new().with_backend(Closure);
}
