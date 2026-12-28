//! NumPy 2.3.5 SeedSequence + PCG64 deterministic setup subset.
//! Based on NumPy bit_generator.pyx and PCG64 headers (see LICENSE-NUMPY-RNG);
//! only unsigned scalar-u64 seeds, source shuffle, small bounded integer and uniform draws.
use super::{Error, MAX_N};
#[derive(Clone, Debug)]
pub struct NumpyPcg64 {
    state: u128,
    inc: u128,
    cached: Option<u32>,
}
const MULT: u128 = (2549297995355413924u128 << 64) | 4865540595714422341u128;
fn hashmix(mut x: u32, h: &mut u32) -> u32 {
    x ^= *h;
    *h = h.wrapping_mul(0x931e8875);
    x = x.wrapping_mul(*h);
    x ^ (x >> 16)
}
fn mix(x: u32, y: u32) -> u32 {
    let a = 0xca01f9ddu32
        .wrapping_mul(x)
        .wrapping_sub(0x4973f715u32.wrapping_mul(y));
    a ^ (a >> 16)
}
fn words(seed: u64) -> [u64; 4] {
    let entropy = [seed as u32, (seed >> 32) as u32, 0, 0];
    let mut h = 0x43b0d7e5u32;
    let mut pool = entropy.map(|x| hashmix(x, &mut h));
    for i in 0..4 {
        for j in 0..4 {
            if i != j {
                pool[j] = mix(pool[j], hashmix(pool[i], &mut h));
            }
        }
    }
    h = 0x8b51f9dd;
    let mut out = [0u32; 8];
    for i in 0..8 {
        let mut a = pool[i % 4] ^ h;
        h = h.wrapping_mul(0x58f38ded);
        a = a.wrapping_mul(h);
        out[i] = a ^ (a >> 16);
    }
    std::array::from_fn(|i| out[2 * i] as u64 | ((out[2 * i + 1] as u64) << 32))
}
impl NumpyPcg64 {
    pub fn new(seed: u64) -> Self {
        let w = words(seed);
        let s = ((w[0] as u128) << 64) | (w[1] as u128);
        let inc = ((((w[2] as u128) << 64) | (w[3] as u128)) << 1) | 1;
        let state = inc.wrapping_add(s).wrapping_mul(MULT).wrapping_add(inc);
        Self {
            state,
            inc,
            cached: None,
        }
    }
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_mul(MULT).wrapping_add(self.inc);
        let hi = (self.state >> 64) as u64;
        (hi ^ self.state as u64).rotate_right((hi >> 58) as u32)
    }
    fn next_u32(&mut self) -> u32 {
        if let Some(x) = self.cached.take() {
            return x;
        }
        let x = self.next_u64();
        self.cached = Some((x >> 32) as u32);
        x as u32
    }
    /// NumPy permutation uses inclusive masked rejection, not Lemire.
    pub fn permutation(&mut self, n: usize) -> Result<Vec<usize>, Error> {
        if n > MAX_N {
            return Err(Error::Bounds);
        }
        let mut p: Vec<_> = (0..n).collect();
        for i in (1..n).rev() {
            let max = i as u32;
            let mask = u32::MAX >> max.leading_zeros();
            loop {
                let x = self.next_u32() & mask;
                if x <= max {
                    p.swap(i, x as usize);
                    break;
                }
            }
        }
        Ok(p)
    }
    /// NumPy Generator.integers(0, high), default int64 with small range.
    pub fn below(&mut self, high: usize) -> Result<usize, Error> {
        if high == 0 || high > MAX_N {
            return Err(Error::Bounds);
        }
        if high == 1 {
            return Ok(0);
        }
        let b = high as u32;
        let t = b.wrapping_neg() % b;
        loop {
            let v = self.next_u32() as u64 * b as u64;
            if v as u32 >= t {
                return Ok((v >> 32) as usize);
            }
        }
    }
    /// NumPy Generator.random f64.
    pub fn unit(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / 9007199254740992.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_numpy_2_3_5_oracle() {
        let mut r = NumpyPcg64::new(0);
        assert_eq!(
            (0..8).map(|_| r.next_u64()).collect::<Vec<_>>(),
            vec![
                11749869230777074271,
                4976686463289251617,
                755828109848996024,
                304881062738325533,
                15002187965291974971,
                16837368535893154894,
                11190454901533422207,
                13456836363123071557
            ]
        );
        let mut r = NumpyPcg64::new(0);
        assert_eq!(r.permutation(0).unwrap(), vec![]);
        assert_eq!(r.permutation(1).unwrap(), vec![0]);
        assert_eq!(r.permutation(2).unwrap(), vec![0, 1]);
        assert_eq!(r.permutation(7).unwrap(), vec![2, 4, 3, 6, 5, 0, 1]);
        assert_eq!(
            r.permutation(37).unwrap(),
            vec![
                27, 34, 4, 24, 26, 21, 2, 3, 35, 18, 1, 10, 11, 23, 28, 20, 29, 32, 15, 17, 0, 22,
                36, 9, 6, 33, 25, 19, 30, 8, 16, 13, 12, 7, 31, 5, 14
            ]
        );
        assert_eq!(
            r.permutation(17).unwrap(),
            vec![6, 11, 7, 4, 2, 3, 13, 16, 14, 8, 1, 9, 5, 10, 12, 15, 0]
        );
        let mut r = NumpyPcg64::new(0);
        assert_eq!(r.below(1).unwrap(), 0);
        assert_eq!(r.unit().to_bits(), 4603912460380616784);
        assert_eq!(r.below(3).unwrap(), 1);
        assert_eq!(r.unit().to_bits(), 4586065728143989712);
        assert_eq!(r.below(37).unwrap(), 9);
        assert_eq!(r.unit().to_bits(), 4580420988013710272);
        assert_eq!(r.below(4096).unwrap(), 717);
        assert_eq!(r.unit().to_bits(), 4606396590900692995);
        assert_eq!(r.below(13).unwrap(), 10);
        assert_eq!(r.unit().to_bits(), 4603639308852665782);
        assert_eq!(r.below(257).unwrap(), 249);
        assert_eq!(r.unit().to_bits(), 4603071758163262351);
        assert_eq!(r.below(2).unwrap(), 1);
        assert_eq!(r.unit().to_bits(), 4606597603183946455);
        let mut r = NumpyPcg64::new(1);
        assert_eq!(
            (0..8).map(|_| r.next_u64()).collect::<Vec<_>>(),
            vec![
                9441442522235856127,
                17532960557476522086,
                2659275481604167885,
                17499493567006797778,
                5752274989370667689,
                7808994663829368904,
                15268417917351259428,
                7548391743784893130
            ]
        );
        let mut r = NumpyPcg64::new(1);
        assert_eq!(r.permutation(0).unwrap(), vec![]);
        assert_eq!(r.permutation(1).unwrap(), vec![0]);
        assert_eq!(r.permutation(2).unwrap(), vec![0, 1]);
        assert_eq!(r.permutation(7).unwrap(), vec![5, 0, 1, 4, 2, 6, 3]);
        assert_eq!(
            r.permutation(37).unwrap(),
            vec![
                24, 30, 23, 13, 20, 0, 9, 7, 6, 15, 17, 3, 31, 19, 29, 16, 22, 1, 11, 33, 28, 27,
                35, 25, 34, 36, 26, 4, 14, 21, 18, 32, 2, 12, 10, 5, 8
            ]
        );
        assert_eq!(
            r.permutation(17).unwrap(),
            vec![0, 6, 12, 7, 14, 13, 11, 5, 4, 10, 8, 1, 15, 2, 3, 16, 9]
        );
        let mut r = NumpyPcg64::new(1);
        assert_eq!(r.below(1).unwrap(), 0);
        assert_eq!(r.unit().to_bits(), 4602785298901836892);
        assert_eq!(r.below(3).unwrap(), 2);
        assert_eq!(r.unit().to_bits(), 4594361917715543564);
        assert_eq!(r.below(37).unwrap(), 35);
        assert_eq!(r.unit().to_bits(), 4606719894138541453);
        assert_eq!(r.below(4096).unwrap(), 1020);
        assert_eq!(r.unit().to_bits(), 4601297591269301788);
        assert_eq!(r.below(13).unwrap(), 4);
        assert_eq!(r.unit().to_bits(), 4605630501731483085);
        assert_eq!(r.below(257).unwrap(), 66);
        assert_eq!(r.unit().to_bits(), 4603125519399295551);
        assert_eq!(r.below(2).unwrap(), 0);
        assert_eq!(r.unit().to_bits(), 4583600594984881152);
        let mut r = NumpyPcg64::new(20261228);
        assert_eq!(
            (0..8).map(|_| r.next_u64()).collect::<Vec<_>>(),
            vec![
                15847959500017607072,
                13850052192468598421,
                16599013616691577725,
                18412605949259142921,
                2118642865822699240,
                11117433344814464285,
                12701255199131194415,
                10663217680399215179
            ]
        );
        let mut r = NumpyPcg64::new(20261228);
        assert_eq!(r.permutation(0).unwrap(), vec![]);
        assert_eq!(r.permutation(1).unwrap(), vec![0]);
        assert_eq!(r.permutation(2).unwrap(), vec![1, 0]);
        assert_eq!(r.permutation(7).unwrap(), vec![3, 4, 6, 1, 0, 5, 2]);
        assert_eq!(
            r.permutation(37).unwrap(),
            vec![
                18, 33, 16, 30, 19, 25, 34, 14, 27, 12, 35, 24, 22, 1, 0, 4, 5, 17, 7, 13, 8, 20,
                2, 32, 28, 31, 10, 36, 26, 3, 6, 9, 21, 23, 11, 15, 29
            ]
        );
        assert_eq!(
            r.permutation(17).unwrap(),
            vec![9, 13, 4, 12, 6, 5, 15, 2, 14, 3, 16, 0, 11, 7, 10, 8, 1]
        );
        let mut r = NumpyPcg64::new(20261228);
        assert_eq!(r.below(1).unwrap(), 0);
        assert_eq!(r.unit().to_bits(), 4605913481019894388);
        assert_eq!(r.below(3).unwrap(), 1);
        assert_eq!(r.unit().to_bits(), 4606280206662801600);
        assert_eq!(r.below(37).unwrap(), 27);
        assert_eq!(r.unit().to_bits(), 4607165749793938106);
        assert_eq!(r.below(4096).unwrap(), 500);
        assert_eq!(r.unit().to_bits(), 4603603653795674103);
        assert_eq!(r.below(13).unwrap(), 1);
        assert_eq!(r.unit().to_bits(), 4604377004310477194);
        assert_eq!(r.below(257).unwrap(), 243);
        assert_eq!(r.unit().to_bits(), 4604048234244733066);
        assert_eq!(r.below(2).unwrap(), 1);
        assert_eq!(r.unit().to_bits(), 4601450797649672374);
        let mut r = NumpyPcg64::new(4294967313);
        assert_eq!(
            (0..8).map(|_| r.next_u64()).collect::<Vec<_>>(),
            vec![
                12091146384241914232,
                2931297448820609689,
                13530649441683085195,
                16625813882083635479,
                11770563011371245257,
                9525023048658347801,
                13315349201145798870,
                11824785615935541481
            ]
        );
        let mut r = NumpyPcg64::new(4294967313);
        assert_eq!(r.permutation(0).unwrap(), vec![]);
        assert_eq!(r.permutation(1).unwrap(), vec![0]);
        assert_eq!(r.permutation(2).unwrap(), vec![1, 0]);
        assert_eq!(r.permutation(7).unwrap(), vec![4, 0, 5, 2, 6, 1, 3]);
        assert_eq!(
            r.permutation(37).unwrap(),
            vec![
                11, 32, 8, 21, 17, 16, 26, 1, 28, 0, 35, 6, 20, 27, 34, 19, 4, 10, 14, 24, 2, 36,
                31, 7, 18, 33, 29, 13, 5, 23, 9, 3, 15, 30, 12, 22, 25
            ]
        );
        assert_eq!(
            r.permutation(17).unwrap(),
            vec![4, 14, 5, 3, 15, 12, 1, 7, 10, 9, 8, 16, 2, 0, 11, 13, 6]
        );
        let mut r = NumpyPcg64::new(4294967313);
        assert_eq!(r.below(1).unwrap(), 0);
        assert_eq!(r.unit().to_bits(), 4604079099615707038);
        assert_eq!(r.below(3).unwrap(), 2);
        assert_eq!(r.unit().to_bits(), 4604781981967973234);
        assert_eq!(r.below(37).unwrap(), 5);
        assert_eq!(r.unit().to_bits(), 4606293292729887566);
        assert_eq!(r.below(4096).unwrap(), 434);
        assert_eq!(r.unit().to_bits(), 4602826109705754124);
        assert_eq!(r.below(13).unwrap(), 8);
        assert_eq!(r.unit().to_bits(), 4604676854897398388);
        assert_eq!(r.below(257).unwrap(), 7);
        assert_eq!(r.unit().to_bits(), 4599983305280801324);
        assert_eq!(r.below(2).unwrap(), 1);
        assert_eq!(r.unit().to_bits(), 4594741419576275632);
        let mut r = NumpyPcg64::new(18446744073709551615);
        assert_eq!(
            (0..8).map(|_| r.next_u64()).collect::<Vec<_>>(),
            vec![
                12544278110101001871,
                15593249672699323225,
                136562751618339402,
                16501869284920798641,
                2378988675683841820,
                5881532399743467424,
                10873882424061752947,
                3369991147751838366
            ]
        );
        let mut r = NumpyPcg64::new(18446744073709551615);
        assert_eq!(r.permutation(0).unwrap(), vec![]);
        assert_eq!(r.permutation(1).unwrap(), vec![0]);
        assert_eq!(r.permutation(2).unwrap(), vec![0, 1]);
        assert_eq!(r.permutation(7).unwrap(), vec![0, 4, 3, 5, 6, 1, 2]);
        assert_eq!(
            r.permutation(37).unwrap(),
            vec![
                26, 18, 9, 25, 0, 22, 21, 7, 15, 10, 1, 8, 2, 13, 36, 29, 33, 20, 34, 11, 16, 6,
                17, 12, 19, 31, 27, 5, 3, 23, 4, 35, 30, 14, 32, 24, 28
            ]
        );
        assert_eq!(
            r.permutation(17).unwrap(),
            vec![16, 1, 0, 6, 2, 11, 13, 14, 8, 12, 4, 5, 3, 9, 15, 7, 10]
        );
        let mut r = NumpyPcg64::new(18446744073709551615);
        assert_eq!(r.below(1).unwrap(), 0);
        assert_eq!(r.unit().to_bits(), 4604300355341224170);
        assert_eq!(r.below(3).unwrap(), 2);
        assert_eq!(r.unit().to_bits(), 4575185194129829120);
        assert_eq!(r.below(37).unwrap(), 31);
        assert_eq!(r.unit().to_bits(), 4606232772907054149);
        assert_eq!(r.below(4096).unwrap(), 2476);
        assert_eq!(r.unit().to_bits(), 4599415303902030398);
        assert_eq!(r.below(13).unwrap(), 1);
        assert_eq!(r.unit().to_bits(), 4603484732447650318);
        assert_eq!(r.below(257).unwrap(), 9);
        assert_eq!(r.unit().to_bits(), 4606377628749274758);
        assert_eq!(r.below(2).unwrap(), 0);
        assert_eq!(r.unit().to_bits(), 4602782970059901471);
    }
    #[test]
    fn bounds() {
        let mut r = NumpyPcg64::new(0);
        assert!(r.permutation(MAX_N + 1).is_err());
        assert!(r.below(0).is_err());
        assert!(r.below(MAX_N + 1).is_err());
    }
}
