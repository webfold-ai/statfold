//! Source-faithful bounded CPU repulsion selector. Standard CPU parameters
//! from AnchorMap _params.py and anchor_native.cpp at the pinned revision.
//! State belongs to one fit; no effect on the pre-existing exact fit API.
use super::*;
#[derive(Clone, Copy, Debug)]
pub struct SelectorParams {
    pub cell: f32,
    pub max_n: usize,
    pub exact_n2: usize,
    pub robust: bool,
    /// None disables near/far; Some(r0,r1,coarse_cell), negative r0 forces split
    /// subject to the original exact-cheaper decision.
    pub p3m: Option<(f32, f32, f32)>,
    pub alpha: f32,
}
impl Default for SelectorParams {
    fn default() -> Self {
        Self {
            cell: 1.5,
            max_n: 2048,
            exact_n2: 20000,
            robust: true,
            p3m: Some((2., 6., 2.)),
            alpha: 1.,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Exact,
    Grid {
        size: usize,
        split: bool,
        outliers: usize,
    },
}
pub struct Selector {
    params: SelectorParams,
    skip: u8,
    cache: Vec<(usize, u64, Option<Split>, GridPlan)>,
}
struct Boxed {
    lo: [f64; 2],
    hi: [f64; 2],
    outside: Vec<bool>,
    outliers: Vec<usize>,
}
fn bounds(y: &[[f32; 2]], robust: bool, cell: f32) -> Boxed {
    let mut lo = y[0];
    let mut hi = y[0];
    for p in y {
        for d in 0..2 {
            lo[d] = lo[d].min(p[d]);
            hi[d] = hi[d].max(p[d]);
        }
    }
    let mut b = Boxed {
        lo: lo.map(|v| v as f64),
        hi: hi.map(|v| v as f64),
        outside: vec![false; y.len()],
        outliers: vec![],
    };
    if robust && y.len() >= 1000 {
        let s = y.len().min(8192);
        let ql = (0.005 * s as f64) as usize;
        let qh = ql.max((0.995 * s as f64).ceil() as usize - 1);
        let mut low = [0f64; 2];
        let mut high = low;
        for d in 0..2 {
            let mut v: Vec<_> = (0..s).map(|k| y[k * y.len() / s][d]).collect();
            v.select_nth_unstable_by(ql, f32::total_cmp);
            low[d] = v[ql] as f64;
            v.select_nth_unstable_by(qh, f32::total_cmp);
            high[d] = v[qh] as f64;
        }
        let er = (high[0] - low[0]).max(high[1] - low[1]);
        let mg = 0.25 * er + 2. * cell as f64;
        let rb = low.map(|v| v - mg);
        let re = high.map(|v| v + mg);
        if (b.hi[0] - b.lo[0]).max(b.hi[1] - b.lo[1]) > 1.5 * (re[0] - rb[0]).max(re[1] - rb[1]) {
            for (i, p) in y.iter().enumerate() {
                if (0..2).any(|d| (p[d] as f64) < rb[d] || (p[d] as f64) > re[d]) {
                    b.outside[i] = true;
                    b.outliers.push(i);
                }
            }
            if b.outliers.len() > y.len() / 50 {
                b.outside.fill(false);
                b.outliers.clear();
            } else {
                b.lo = rb;
                b.hi = re;
            }
        }
    }
    b
}
fn choose_n(extent: f64, cell: f32, max_n: usize) -> usize {
    let need = 2
        * ((max_n / 2 - 3).min(30usize.max(((extent / cell as f64) as usize).saturating_add(2)))
            + 3);
    let mut chosen = usize::MAX;
    let mut largest = 0usize;
    for a in 1..12 {
        for b in 0..3 {
            for d in 0..2 {
                let v = (1usize << a) * 3usize.pow(b) * 5usize.pow(d);
                if (64..=4096).contains(&v) {
                    largest = largest.max(v);
                    if v >= need {
                        chosen = chosen.min(v);
                    }
                }
            }
        }
    }
    if chosen == usize::MAX {
        chosen = largest;
    }
    chosen.min(max_n)
}
fn grid_ms(n: usize, fft: usize) -> f64 {
    0.15 + 1.3e-6 * (fft * fft) as f64 * (fft as f64).log2() + 1.5e-5 * n as f64
}
struct Cells {
    nx: usize,
    ny: usize,
    start: Vec<usize>,
    order: Vec<usize>,
    pairs: f64,
}
fn cells(y: &[[f32; 2]], b: &Boxed, r1: f32) -> Option<Cells> {
    let cs = 0.5 * r1 as f64;
    let nx = (((b.hi[0] - b.lo[0]) / cs) as usize).checked_add(1)?;
    let ny = (((b.hi[1] - b.lo[1]) / cs) as usize).checked_add(1)?;
    let count = nx.checked_mul(ny)?;
    if count > 16 * y.len() + 4096 {
        return None;
    }
    let mut cid = vec![usize::MAX; y.len()];
    let mut st = vec![0usize; count + 1];
    for (i, p) in y.iter().enumerate() {
        if b.outside[i] {
            continue;
        }
        let x = (((p[0] as f64 - b.lo[0]) / cs) as usize).min(nx - 1);
        let z = (((p[1] as f64 - b.lo[1]) / cs) as usize).min(ny - 1);
        cid[i] = x * ny + z;
        st[cid[i] + 1] += 1;
    }
    let mut pairs = 0f64;
    for x in 0..nx {
        for z in 0..ny {
            let cc = st[x * ny + z + 1];
            if cc == 0 {
                continue;
            }
            let mut nb = 0;
            for xx in x.saturating_sub(2)..=(x + 2).min(nx - 1) {
                for zz in z.saturating_sub(2)..=(z + 2).min(ny - 1) {
                    nb += st[xx * ny + zz + 1];
                }
            }
            pairs += cc as f64 * nb as f64;
        }
    }
    for i in 1..=count {
        st[i] += st[i - 1];
    }
    let mut fill = st[..count].to_vec();
    let mut order = vec![0; st[count]];
    for (i, &c) in cid.iter().enumerate() {
        if c != usize::MAX {
            order[fill[c]] = i;
            fill[c] += 1;
        }
    }
    Some(Cells {
        nx,
        ny,
        start: st,
        order,
        pairs,
    })
}
fn near(y: &[[f32; 2]], cells: &Cells, s: Split) -> Vec<[f32; 3]> {
    let mut nf = vec![[0.; 3]; y.len()];
    let r0 = s.r0.abs();
    let r0sq = r0 * r0;
    let r1sq = s.r1 * s.r1;
    let idr = 1. / (r1sq - r0sq);
    for cx in 0..cells.nx {
        for cy in 0..cells.ny {
            let c = cx * cells.ny + cy;
            for &i in &cells.order[cells.start[c]..cells.start[c + 1]] {
                let (mut z, mut f0, mut f1) = (0f32, 0f32, 0f32);
                for ax in cx.saturating_sub(2)..=(cx + 2).min(cells.nx - 1) {
                    let lo = cy.saturating_sub(2);
                    let hi = (cy + 2).min(cells.ny - 1);
                    for &j in &cells.order
                        [cells.start[ax * cells.ny + lo]..cells.start[ax * cells.ny + hi + 1]]
                    {
                        let d0 = y[i][0] - y[j][0];
                        let d1 = y[i][1] - y[j][1];
                        let d2 = d0 * d0 + d1 * d1;
                        let k = 1. / (1. + d2);
                        let u = ((d2 - r0sq) * idr).clamp(0., 1.);
                        let wn = 1. - u * u * u * (u * (6. * u - 15.) + 10.);
                        let kw = if d2 < r1sq { k * wn } else { 0. };
                        z += kw;
                        f0 += kw * k * d0;
                        f1 += kw * k * d1;
                    }
                }
                nf[i] = [f0, f1, z - 1.];
            }
        }
    }
    nf
}
fn exact_kernel(d2: f64, a: f64) -> (f32, f32) {
    if a == 1. {
        let k = (1. / (1. + d2)) as f32;
        (k, k * k)
    } else {
        let w = (1. + d2 / a).powf(-a);
        (w as f32, w.powf(1. + 1. / a) as f32)
    }
}
impl Selector {
    pub fn new(params: SelectorParams) -> Result<Self, Error> {
        if params.max_n < 64
            || params.max_n > 4096
            || !params.cell.is_finite()
            || params.cell <= 0.
            || !params.alpha.is_finite()
            || params.alpha <= 0.
            || params.p3m.is_some_and(|(a, b, c)| {
                !a.is_finite()
                    || !b.is_finite()
                    || !c.is_finite()
                    || a.abs() >= b
                    || b <= 0.
                    || c <= 0.
            })
        {
            return Err(Error::Parameter);
        }
        Ok(Self {
            params,
            skip: 0,
            cache: vec![],
        })
    }
    /// The CPU fit's source-specified stage schedule updates cell size; skip
    /// state belongs to the same fit and is not reset on ordinary size change.
    pub fn set_cell(&mut self, cell: f32) -> Result<(), Error> {
        if !cell.is_finite() || cell <= 0. {
            return Err(Error::Parameter);
        }
        self.params.cell = cell;
        Ok(())
    }
    pub fn split_cooldown(&self) -> u8 {
        self.skip
    }
    pub fn repulsion(&mut self, y: &[[f32; 2]]) -> Result<(Vec<[f32; 2]>, f64, Mode), Error> {
        if !checked_points(y) {
            return Err(Error::Shape);
        }
        let p = self.params;
        let n = y.len();
        let b = bounds(y, p.robust, p.cell);
        let extent = (b.hi[0] - b.lo[0]).max(b.hi[1] - b.lo[1]) + 1e-6;
        let mut fft = choose_n(extent, p.cell, p.max_n);
        let exact_ms = 1.5e-7 * n as f64 * n as f64;
        let eval = self.skip == 0;
        if !eval {
            self.skip -= 1;
        }
        let mut selected = None;
        if let Some((r0, r1, coarse)) = p.p3m.filter(|_| p.alpha == 1. && eval) {
            if let Some(c) = cells(y, &b, r1) {
                let nf = choose_n(extent, coarse, p.max_n);
                let std = grid_ms(n, fft);
                let split_ms = grid_ms(n, nf) + 2.7e-7 * c.pairs;
                let exact_cheaper = n <= p.exact_n2 && exact_ms < std.min(split_ms);
                if (split_ms < std || r0 < 0.) && !exact_cheaper {
                    fft = nf;
                    self.skip = 0;
                    selected = Some((Split { r0, r1 }, c));
                } else {
                    self.skip = 7;
                }
            }
        }
        if selected.is_none() && n <= p.exact_n2 && exact_ms < grid_ms(n, fft) {
            if n > super::super::MAX_N {
                return Err(Error::Bounds);
            }
            let (f, z) = super::super::repulsion_exact(y, p.alpha)?;
            return Ok((f, z, Mode::Exact));
        }
        // Bound actual near/outlier loop work, not the cost model itself.
        // Do not change selected mode on quota failure.
        const MAX_CORRECTION_PAIRS: f64 = 100_000_000.;
        if selected
            .as_ref()
            .is_some_and(|(_, c)| c.pairs > MAX_CORRECTION_PAIRS)
            || 2. * n as f64 * b.outliers.len() as f64 > MAX_CORRECTION_PAIRS
        {
            return Err(Error::Bounds);
        }
        let spec = GridSpec::from_box(b.lo, b.hi, fft)?;
        let split = selected.as_ref().map(|(s, _)| *s);
        let key = spec.spacing.to_bits();
        let at = if let Some(i) = self
            .cache
            .iter()
            .position(|(n, k, s, _)| *n == fft && *k == key && *s == split)
        {
            i
        } else {
            if self.cache.len() >= 8 {
                self.cache.remove(0);
            }
            self.cache
                .push((fft, key, split, GridPlan::with_split(spec, p.alpha, split)?));
            self.cache.len() - 1
        };
        let plan = &mut self.cache[at].3;
        plan.spec = spec;
        let inside: Vec<_> = y
            .iter()
            .enumerate()
            .filter(|(i, _)| !b.outside[*i])
            .map(|(_, p)| *p)
            .collect();
        let (acc, mut z) = plan.raw(&inside)?;
        let mut f = vec![[0f32; 2]; n];
        let nf = selected.as_ref().map(|(s, c)| near(y, c, *s));
        let a = p.alpha as f64;
        let mut k = 0;
        for (i, point) in y.iter().enumerate() {
            if b.outside[i] {
                continue;
            }
            let (mut zo, mut f0, mut f1) = (0f32, 0f32, 0f32);
            for &j in &b.outliers {
                let d0 = point[0] - y[j][0];
                let d1 = point[1] - y[j][1];
                let (w, ww) = exact_kernel(d0 as f64 * d0 as f64 + d1 as f64 * d1 as f64, a);
                zo += w;
                f0 += ww * d0;
                f1 += ww * d1;
            }
            let v = acc[k];
            k += 1;
            let near = nf.as_ref().map_or([0.; 3], |x| x[i]);
            f[i] = [
                point[0] * v[0] - (v[1] - f0) + near[0],
                point[1] * v[0] - (v[2] - f1) + near[1],
            ];
            z += zo as f64;
        }
        for &i in &b.outliers {
            let (mut row_z, mut f0, mut f1) = (0f64, 0f64, 0f64);
            for (j, p) in y.iter().enumerate() {
                if j == i {
                    continue;
                }
                let d0 = y[i][0] - p[0];
                let d1 = y[i][1] - p[1];
                let (w, ww) = exact_kernel(d0 as f64 * d0 as f64 + d1 as f64 * d1 as f64, a);
                row_z += w as f64;
                f0 += (ww * d0) as f64;
                f1 += (ww * d1) as f64;
            }
            z += row_z;
            f[i] = [f0 as f32, f1 as f32];
        }
        if let Some(nf) = nf {
            z += nf.iter().map(|v| v[2] as f64).sum::<f64>();
        }
        if !z.is_finite() {
            return Err(Error::NonFinite);
        }
        let z = z.max(1e-12);
        let iz = (1. / z) as f32;
        for v in &mut f {
            v[0] *= iz;
            v[1] *= iz;
        }
        if f.iter().flatten().any(|v| !v.is_finite()) {
            return Err(Error::NonFinite);
        }
        Ok((
            f,
            z,
            Mode::Grid {
                size: fft,
                split: split.is_some(),
                outliers: b.outliers.len(),
            },
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture(n: usize, scale: f32, outliers: bool) -> Vec<[f32; 2]> {
        (0..n)
            .map(|i| {
                let p = [
                    (((i * 73 + i * i * 7) % 997) as f32 - 498.) / 17. * scale,
                    (((i * 31 + i * i * 3) % 991) as f32 - 495.) / 19. * scale,
                ];
                if outliers && i < 6 {
                    [p[0] + 1000., p[1] - 2000.]
                } else {
                    p
                }
            })
            .collect()
    }
    #[test]
    fn exact_and_nine_call_skip_match_original_source() {
        let y = fixture(128, 1., false);
        let mut s = Selector::new(SelectorParams::default()).unwrap();
        for skip in [7, 6, 5, 4, 3, 2, 1, 0, 7] {
            let (f, z, m) = s.repulsion(&y).unwrap();
            let (o, oz) = super::super::super::repulsion_exact(&y, 1.).unwrap();
            assert_eq!((f, z), (o, oz));
            assert_eq!(m, Mode::Exact);
            assert_eq!(s.split_cooldown(), skip);
        }
    }
    #[test]
    fn robust_split_and_mixed_grid_modes_are_explicit() {
        let y = fixture(2048, 1., false);
        let mut s = Selector::new(SelectorParams::default()).unwrap();
        assert_eq!(
            s.repulsion(&y).unwrap().2,
            Mode::Grid {
                size: 90,
                split: false,
                outliers: 0
            }
        );
        let mut forced = Selector::new(SelectorParams {
            p3m: Some((-2., 6., 2.)),
            ..Default::default()
        })
        .unwrap();
        assert_eq!(
            forced.repulsion(&y).unwrap().2,
            Mode::Grid {
                size: 72,
                split: true,
                outliers: 0
            }
        );
        let y = fixture(2048, 1., true);
        assert_eq!(
            forced.repulsion(&y).unwrap().2,
            Mode::Grid {
                size: 120,
                split: true,
                outliers: 6
            }
        );
        let y = fixture(8192, 4., false);
        let mut default = Selector::new(SelectorParams::default()).unwrap();
        assert_eq!(
            default.repulsion(&y).unwrap().2,
            Mode::Grid {
                size: 256,
                split: true,
                outliers: 0
            }
        );
    }
    #[test]
    fn unsupported_extent_refuses_without_switching_to_unrequested_grid() {
        let y = fixture(1024, 1000., false);
        let mut s = Selector::new(SelectorParams {
            exact_n2: 0,
            p3m: None,
            ..Default::default()
        })
        .unwrap();
        assert!(matches!(s.repulsion(&y), Err(Error::Bounds)));
        assert!(s.set_cell(f32::NAN).is_err());
        assert!(Selector::new(SelectorParams {
            p3m: Some((6., 2., 1.)),
            ..Default::default()
        })
        .is_err());
    }
}
