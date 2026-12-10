//! Keccak backend implementations.
use crate::consts::F1600_ROUNDS;
#[cfg(feature = "parallel")]
use crate::consts::PLEN;
use crate::types::*;
#[cfg(feature = "parallel")]
use hybrid_array::{Array, ArraySize};

#[cfg(all(target_arch = "aarch64", not(target_abi = "softfloat")))]
pub(crate) mod aarch64_sha3;
#[cfg(any(
    keccak_backend = "simd128",
    keccak_backend = "simd256",
    keccak_backend = "simd512",
))]
pub(crate) mod simd;
pub(crate) mod soft;
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "sse2",
    not(keccak_backend = "soft")
))]
pub(crate) mod x86;

/// Trait used to define a closure which operates over Keccak backends.
pub trait BackendClosure {
    /// Execute closure with the provided backend.
    fn call_once<B: Backend>(self);
}

/// Trait implemented by a Keccak backend.
pub trait Backend {
    /// Parallelism width supported by the backend for [`State1600`].
    #[cfg(feature = "parallel")]
    type ParSize1600: ArraySize;

    /// Get scalar `p1600` function with the specified number of rounds.
    ///
    /// # Panics
    /// If `ROUNDS` is bigger than [`F1600_ROUNDS`].
    #[must_use]
    fn get_p1600<const ROUNDS: usize>() -> Fn1600;

    /// Get parallel `p1600` function with the specified number of rounds.
    ///
    /// # Panics
    /// If `ROUNDS` is bigger than [`F1600_ROUNDS`].
    #[cfg(feature = "parallel")]
    #[inline]
    #[must_use]
    fn get_par_p1600<const ROUNDS: usize>() -> ParFn1600<Self> {
        |par_state| par_state.iter_mut().for_each(Self::get_p1600::<ROUNDS>())
    }

    /// Get scalar `f1600` function.
    #[must_use]
    fn get_f1600() -> Fn1600 {
        Self::get_p1600::<F1600_ROUNDS>()
    }

    /// Get parallel `f1600` function.
    #[cfg(feature = "parallel")]
    #[inline]
    #[must_use]
    fn get_par_f1600() -> ParFn1600<Self> {
        Self::get_par_p1600::<F1600_ROUNDS>()
    }

    /// Get parallel f1600 function over lane-sliced states, which needs no transposition.
    #[cfg(feature = "parallel")]
    #[inline]
    #[must_use]
    fn get_par_f1600_lanes() -> ParLanesFn1600<Self> {
        |lanes| {
            let f = Self::get_par_f1600();
            let mut s = ParState1600::<Self>::default();
            for (k, st) in s.iter_mut().enumerate() {
                for i in 0..25 {
                    st[i] = lanes[i][k];
                }
            }
            f(&mut s);
            for (k, st) in s.iter().enumerate() {
                for i in 0..25 {
                    lanes[i][k] = st[i];
                }
            }
        }
    }

    /// Get parallel f1600 function for lane-sliced states whose words from `RATE` on are zero,
    /// which writes only the first `OUT` words of each permuted state.
    ///
    /// This is a sponge absorbing its first block and squeezing less than a block: the input is
    /// the block with its padding and the output is the start of the digest. Knowing which words
    /// are zero and which are wanted lets a backend skip part of the first and last rounds.
    ///
    /// # Panics
    /// If `RATE` or `OUT` is bigger than 25.
    #[cfg(feature = "parallel")]
    #[inline]
    #[must_use]
    fn get_par_f1600_first_block<const RATE: usize, const OUT: usize>()
    -> ParFirstBlockFn1600<Self, RATE, OUT> {
        |block, out| {
            const { assert!(RATE <= PLEN && OUT <= PLEN) };
            let mut lanes: ParLanes1600<Self> = core::array::from_fn(|_| Array::default());
            lanes[..RATE].clone_from_slice(block);
            Self::get_par_f1600_lanes()(&mut lanes);
            out.clone_from_slice(&lanes[..OUT]);
        }
    }
}
