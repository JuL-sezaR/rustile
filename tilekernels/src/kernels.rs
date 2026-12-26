//! The tile kernels. Each entry is launched from a safe wrapper in this
//! crate, which checks the shapes and picks the tile from [`crate::tiles`].

#[cutile::module]
pub(crate) mod entries {
    use cutile::core::*;
    use cutile::tileir::*;

    /// Softmax along the columns. The tile spans the whole row, so the
    /// columns past the end of the tensor, which read as 0, are replaced by
    /// `-inf` before the maximum and the sum are taken. Rows past the end
    /// compute garbage that the clipped store drops.
    #[cutile::entry()]
    fn softmax_f32<E: ElementType, const BM: i32, const BN: i32>(
        y: &mut Tensor<f32, { [BM, BN] }>,
        x: &Tensor<E, { [-1, -1] }>,
    ) {
        let tx: Tile<E, { [BM, BN] }> = x.load_like(y);
        let tx: Tile<f32, { [BM, BN] }> = convert_tile(tx);
        let n: i32 = x.shape()[1];
        let idx: Tile<i32, { [BN] }> = iota(shape![BN]);
        let nn: Tile<i32, { [BN] }> = n.broadcast(shape![BN]);
        let mask: Tile<bool, { [BN] }> = lt_tile(idx, nn);
        let mask: Tile<bool, { [BM, BN] }> = mask.reshape(shape![1, BN]).broadcast(shape![BM, BN]);
        let ninf: Tile<f32, { [BM, BN] }> = constant(f32::NEG_INFINITY, shape![BM, BN]);
        let tx: Tile<f32, { [BM, BN] }> = select(mask, tx, ninf);
        let mx: Tile<f32, { [BM] }> = reduce_max(tx, 1i32);
        let mx: Tile<f32, { [BM, BN] }> = mx.reshape(shape![BM, 1]).broadcast(shape![BM, BN]);
        let num: Tile<f32, { [BM, BN] }> = exp(tx - mx);
        let den: Tile<f32, { [BM] }> = reduce_sum(num, 1i32);
        let den: Tile<f32, { [BM, BN] }> = den.reshape(shape![BM, 1]).broadcast(shape![BM, BN]);
        y.store(num / den);
    }

    /// The same in `f64`.
    #[cutile::entry()]
    fn softmax_f64<const BM: i32, const BN: i32>(
        y: &mut Tensor<f64, { [BM, BN] }>,
        x: &Tensor<f64, { [-1, -1] }>,
    ) {
        let tx: Tile<f64, { [BM, BN] }> = x.load_like(y);
        let n: i32 = x.shape()[1];
        let idx: Tile<i32, { [BN] }> = iota(shape![BN]);
        let nn: Tile<i32, { [BN] }> = n.broadcast(shape![BN]);
        let mask: Tile<bool, { [BN] }> = lt_tile(idx, nn);
        let mask: Tile<bool, { [BM, BN] }> = mask.reshape(shape![1, BN]).broadcast(shape![BM, BN]);
        let ninf: Tile<f64, { [BM, BN] }> = constant(f64::NEG_INFINITY, shape![BM, BN]);
        let tx: Tile<f64, { [BM, BN] }> = select(mask, tx, ninf);
        let mx: Tile<f64, { [BM] }> = reduce_max(tx, 1i32);
        let mx: Tile<f64, { [BM, BN] }> = mx.reshape(shape![BM, 1]).broadcast(shape![BM, BN]);
        let num: Tile<f64, { [BM, BN] }> = exp(tx - mx);
        let den: Tile<f64, { [BM] }> = reduce_sum(num, 1i32);
        let den: Tile<f64, { [BM, BN] }> = den.reshape(shape![BM, 1]).broadcast(shape![BM, BN]);
        y.store(num / den);
    }

    /// RMSNorm along the columns. The tile spans the whole row. Columns past
    /// the end read as 0, so they add nothing to the sum of squares, and the
    /// mean divides by the real column count. `g` is loaded as one tile,
    /// zero-padded the same way.
    #[cutile::entry()]
    fn rmsnorm_f32<E: ElementType, const BM: i32, const BD: i32>(
        y: &mut Tensor<f32, { [BM, BD] }>,
        x: &Tensor<E, { [-1, -1] }>,
        g: &Tensor<E, { [-1] }>,
        eps: f32,
    ) {
        let tx: Tile<E, { [BM, BD] }> = x.load_like(y);
        let tx: Tile<f32, { [BM, BD] }> = convert_tile(tx);
        let d: i32 = x.shape()[1];
        let df: f32 = convert_scalar(d);
        let ss: Tile<f32, { [BM] }> = reduce_sum(tx * tx, 1i32);
        let ss: Tile<f32, { [BM, BD] }> = ss.reshape(shape![BM, 1]).broadcast(y.shape());
        let dt: Tile<f32, { [BM, BD] }> = df.broadcast(y.shape());
        let et: Tile<f32, { [BM, BD] }> = eps.broadcast(y.shape());
        let inv: Tile<f32, { [BM, BD] }> = rsqrt(ss / dt + et, ftz::Disabled);
        let tg: Tile<E, { [BD] }> = g.partition(shape![BD]).load([0i32]);
        let tg: Tile<f32, { [BD] }> = convert_tile(tg);
        let tg: Tile<f32, { [BM, BD] }> = tg.reshape(shape![1, BD]).broadcast(y.shape());
        y.store(tx * inv * tg);
    }

    /// The same in `f64`.
    #[cutile::entry()]
    fn rmsnorm_f64<const BM: i32, const BD: i32>(
        y: &mut Tensor<f64, { [BM, BD] }>,
        x: &Tensor<f64, { [-1, -1] }>,
        g: &Tensor<f64, { [-1] }>,
        eps: f64,
    ) {
        let tx: Tile<f64, { [BM, BD] }> = x.load_like(y);
        let d: i32 = x.shape()[1];
        let df: f64 = convert_scalar(d);
        let ss: Tile<f64, { [BM] }> = reduce_sum(tx * tx, 1i32);
        let ss: Tile<f64, { [BM, BD] }> = ss.reshape(shape![BM, 1]).broadcast(y.shape());
        let dt: Tile<f64, { [BM, BD] }> = df.broadcast(y.shape());
        let et: Tile<f64, { [BM, BD] }> = eps.broadcast(y.shape());
        let inv: Tile<f64, { [BM, BD] }> = rsqrt(ss / dt + et, ftz::Disabled);
        let tg: Tile<f64, { [BD] }> = g.partition(shape![BD]).load([0i32]);
        let tg: Tile<f64, { [BM, BD] }> = tg.reshape(shape![1, BD]).broadcast(y.shape());
        y.store(tx * inv * tg);
    }

    /// Embedding gather. Block `(p0, p1)` loads `BM` ids and copies columns
    /// `p1 * BD ..` of those rows. The view pads with zeros, so an id outside
    /// the table reads a row of zeros. Ids past the end of `ids` read as 0
    /// (a row that exists) and the rows they produce are clipped, as are
    /// columns past the end.
    ///
    /// # Safety
    /// `table`, `ids` and `y` must stay alive and unwritten by anything else
    /// until the launch has finished.
    #[cutile::entry()]
    unsafe fn gather<E: ElementType, const BM: i32, const BD: i32>(
        y: &mut Tensor<E, { [BM, BD] }>,
        table: &Tensor<E, { [-1, -1] }>,
        ids: &Tensor<i32, { [-1] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let tid: Tile<i32, { [BM] }> = ids.partition(shape![BM]).load([pid.0]);
        let view: GatherScatterView<E, { [BM, BD] }, 0> =
            unsafe { make_gather_scatter_view(table, shape![BM, BD], padding::Zero) };
        let (t, _tok): (Tile<E, { [BM, BD] }>, Token) = unsafe {
            load_gather_scatter_view_tko(
                &view,
                tid,
                pid.1 * BD,
                new_token_unordered(),
                ordering::Relaxed,
                scope::TileBlock,
            )
        };
        y.store(t);
    }

    /// A linear layer, `y = x @ w^T + b`, with `w` of shape `[n, k]`. Each
    /// weight tile is transposed as it is loaded, so no transposed copy of
    /// the weight is ever made. The loop over `k` runs `ceil(k / BK)` times;
    /// the last `x` and `w` tiles are both zero-padded along `k`, so the
    /// padding adds 0. Padded output rows and columns are clipped.
    #[cutile::entry()]
    fn linear_f32<E: ElementType, const BM: i32, const BN: i32, const BK: i32>(
        y: &mut Tensor<f32, { [BM, BN] }>,
        x: &Tensor<E, { [-1, -1] }>,
        w: &Tensor<E, { [-1, -1] }>,
        b: &Tensor<f32, { [-1] }>,
    ) {
        let part_x = x.partition(shape![BM, BK]);
        let part_w = w.partition(shape![BN, BK]);
        let pid: (i32, i32, i32) = get_tile_block_id();
        let k: i32 = x.shape()[1];
        let nk: i32 = ceil_div(k, BK);
        let mut acc: Tile<f32, { [BM, BN] }> = constant(0.0f32, shape![BM, BN]);
        for i in 0i32..nk {
            let tx: Tile<E, { [BM, BK] }> = part_x.load([pid.0, i]);
            let tw: Tile<E, { [BN, BK] }> = part_w.load([pid.1, i]);
            let twt: Tile<E, { [BK, BN] }> = tw.transpose();
            acc = mma(tx, twt, acc);
        }
        let tb: Tile<f32, { [BN] }> = b.partition(shape![BN]).load([pid.1]);
        let tb: Tile<f32, { [BM, BN] }> = tb.reshape(shape![1, BN]).broadcast(shape![BM, BN]);
        y.store(acc + tb);
    }

    /// The same in `f64`.
    #[cutile::entry()]
    fn linear_f64<const BM: i32, const BN: i32, const BK: i32>(
        y: &mut Tensor<f64, { [BM, BN] }>,
        x: &Tensor<f64, { [-1, -1] }>,
        w: &Tensor<f64, { [-1, -1] }>,
        b: &Tensor<f64, { [-1] }>,
    ) {
        let part_x = x.partition(shape![BM, BK]);
        let part_w = w.partition(shape![BN, BK]);
        let pid: (i32, i32, i32) = get_tile_block_id();
        let k: i32 = x.shape()[1];
        let nk: i32 = ceil_div(k, BK);
        let mut acc: Tile<f64, { [BM, BN] }> = constant(0.0f64, shape![BM, BN]);
        for i in 0i32..nk {
            let tx: Tile<f64, { [BM, BK] }> = part_x.load([pid.0, i]);
            let tw: Tile<f64, { [BN, BK] }> = part_w.load([pid.1, i]);
            let twt: Tile<f64, { [BK, BN] }> = tw.transpose();
            acc = mma(tx, twt, acc);
        }
        let tb: Tile<f64, { [BN] }> = b.partition(shape![BN]).load([pid.1]);
        let tb: Tile<f64, { [BM, BN] }> = tb.reshape(shape![1, BN]).broadcast(shape![BM, BN]);
        y.store(acc + tb);
    }

    /// [`linear_f32`] with `f32` input and weights of type `E`, converted to
    /// `f32` a tile at a time.
    #[cutile::entry()]
    fn linear_mixed_f32<E: ElementType, const BM: i32, const BN: i32, const BK: i32>(
        y: &mut Tensor<f32, { [BM, BN] }>,
        x: &Tensor<f32, { [-1, -1] }>,
        w: &Tensor<E, { [-1, -1] }>,
        b: &Tensor<f32, { [-1] }>,
    ) {
        let part_x = x.partition(shape![BM, BK]);
        let part_w = w.partition(shape![BN, BK]);
        let pid: (i32, i32, i32) = get_tile_block_id();
        let k: i32 = x.shape()[1];
        let nk: i32 = ceil_div(k, BK);
        let mut acc: Tile<f32, { [BM, BN] }> = constant(0.0f32, shape![BM, BN]);
        for i in 0i32..nk {
            let tx: Tile<f32, { [BM, BK] }> = part_x.load([pid.0, i]);
            let tw: Tile<E, { [BN, BK] }> = part_w.load([pid.1, i]);
            let tw: Tile<f32, { [BN, BK] }> = convert_tile(tw);
            let twt: Tile<f32, { [BK, BN] }> = tw.transpose();
            acc = mma(tx, twt, acc);
        }
        let tb: Tile<f32, { [BN] }> = b.partition(shape![BN]).load([pid.1]);
        let tb: Tile<f32, { [BM, BN] }> = tb.reshape(shape![1, BN]).broadcast(shape![BM, BN]);
        y.store(acc + tb);
    }

    /// [`linear_mixed_f32`] without the bias term.
    #[cutile::entry()]
    fn linear_mixed_f32_no_bias<E: ElementType, const BM: i32, const BN: i32, const BK: i32>(
        y: &mut Tensor<f32, { [BM, BN] }>,
        x: &Tensor<f32, { [-1, -1] }>,
        w: &Tensor<E, { [-1, -1] }>,
    ) {
        let part_x = x.partition(shape![BM, BK]);
        let part_w = w.partition(shape![BN, BK]);
        let pid: (i32, i32, i32) = get_tile_block_id();
        let k: i32 = x.shape()[1];
        let nk: i32 = ceil_div(k, BK);
        let mut acc: Tile<f32, { [BM, BN] }> = constant(0.0f32, shape![BM, BN]);
        for i in 0i32..nk {
            let tx: Tile<f32, { [BM, BK] }> = part_x.load([pid.0, i]);
            let tw: Tile<E, { [BN, BK] }> = part_w.load([pid.1, i]);
            let tw: Tile<f32, { [BN, BK] }> = convert_tile(tw);
            let twt: Tile<f32, { [BK, BN] }> = tw.transpose();
            acc = mma(tx, twt, acc);
        }
        y.store(acc);
    }

    /// `x @ w^T` of one block, with `x` in `f32` and `w` in `bf16`, from three
    /// `bf16` products that add up to the `f32` one.
    ///
    /// `x` is cut, not rounded, into three pieces of 8 significant bits:
    /// clearing the low 16 bits of an `f32` leaves the first, the same of what
    /// remains the second, and the rest is the third. Each is exact in `bf16`,
    /// they have the sign of `x`, and they sum to `x` (above `2^-110`). So
    /// every product is exact in `f32` and no piece is larger than `x`. An
    /// `inf` or a NaN stays whole in the first piece.
    ///
    /// With one `mma` accumulator carried along the row, the error of rows
    /// whose terms share a sign grew with `k` past the limit. The likely cause
    /// is that the tensor cores' accumulator truncates; that is inferred from
    /// the errors, not shown. So each tile along `k` is accumulated on its own,
    /// smallest piece first, and the tiles are summed in `f32` with the
    /// rounding error of each addition carried along, which removed the growth
    /// on the rows measured. `tests/linear_split.rs` and `tests/same_sign.rs`
    /// hold the result to the limit.
    fn split_product<const BM: i32, const BN: i32, const BK: i32>(
        x: &Tensor<f32, { [-1, -1] }>,
        w: &Tensor<bf16, { [-1, -1] }>,
    ) -> Tile<f32, { [BM, BN] }> {
        let part_x = x.partition(shape![BM, BK]);
        let part_w = w.partition(shape![BN, BK]);
        let pid: (i32, i32, i32) = get_tile_block_id();
        let k: i32 = x.shape()[1];
        let nk: i32 = ceil_div(k, BK);
        let mut sum: Tile<f32, { [BM, BN] }> = constant(0.0f32, shape![BM, BN]);
        let mut lost: Tile<f32, { [BM, BN] }> = constant(0.0f32, shape![BM, BN]);
        for i in 0i32..nk {
            let tx: Tile<f32, { [BM, BK] }> = part_x.load([pid.0, i]);
            let inf: Tile<f32, { [BM, BK] }> = constant(f32::INFINITY, shape![BM, BK]);
            let zero: Tile<f32, { [BM, BK] }> = constant(0.0f32, shape![BM, BK]);
            let top: Tile<i32, { [BM, BK] }> = constant(-65536i32, shape![BM, BK]);
            let finite: Tile<bool, { [BM, BK] }> = lt_tile(absf(tx), inf);
            let bits: Tile<i32, { [BM, BK] }> = bitcast(tx);
            let cut: Tile<f32, { [BM, BK] }> = bitcast(andi(bits, top));
            let high: Tile<f32, { [BM, BK] }> = select(finite, cut, tx);
            let rest: Tile<f32, { [BM, BK] }> = select(finite, tx - high, zero);
            let bits: Tile<i32, { [BM, BK] }> = bitcast(rest);
            let mid: Tile<f32, { [BM, BK] }> = bitcast(andi(bits, top));
            let x1: Tile<bf16, { [BM, BK] }> = convert_tile(high);
            let x2: Tile<bf16, { [BM, BK] }> = convert_tile(mid);
            let x3: Tile<bf16, { [BM, BK] }> = convert_tile(rest - mid);
            let tw: Tile<bf16, { [BN, BK] }> = part_w.load([pid.1, i]);
            let twt: Tile<bf16, { [BK, BN] }> = tw.transpose();
            let mut part: Tile<f32, { [BM, BN] }> = constant(0.0f32, shape![BM, BN]);
            part = mma(x3, twt, part);
            part = mma(x2, twt, part);
            part = mma(x1, twt, part);
            // Knuth's two-sum: `lost` gathers what `sum + part` rounds away.
            let next: Tile<f32, { [BM, BN] }> = sum + part;
            let taken: Tile<f32, { [BM, BN] }> = next - sum;
            lost = lost + ((sum - (next - taken)) + (part - taken));
            sum = next;
        }
        // With a sum that is not finite, `lost` is NaN and would replace an
        // `inf`.
        let inf: Tile<f32, { [BM, BN] }> = constant(f32::INFINITY, shape![BM, BN]);
        let finite: Tile<bool, { [BM, BN] }> = lt_tile(absf(lost), inf);
        select(finite, sum + lost, sum)
    }

    /// [`linear_mixed_f32`] from three `bf16` products ([`split_product`]).
    #[cutile::entry()]
    fn linear_split<const BM: i32, const BN: i32, const BK: i32>(
        y: &mut Tensor<f32, { [BM, BN] }>,
        x: &Tensor<f32, { [-1, -1] }>,
        w: &Tensor<bf16, { [-1, -1] }>,
        b: &Tensor<f32, { [-1] }>,
    ) {
        let acc: Tile<f32, { [BM, BN] }> = split_product::<BM, BN, BK>(x, w);
        // The compiler gives a tile from a helper its sizes as numbers and
        // then takes `{ [BM, BN] }` for another type; `reshape` names them
        // again.
        let acc: Tile<f32, { [BM, BN] }> = acc.reshape(shape![BM, BN]);
        let pid: (i32, i32, i32) = get_tile_block_id();
        let tb: Tile<f32, { [BN] }> = b.partition(shape![BN]).load([pid.1]);
        let tb: Tile<f32, { [BM, BN] }> = tb.reshape(shape![1, BN]).broadcast(shape![BM, BN]);
        y.store(acc + tb);
    }

    /// [`linear_split`] without the bias term.
    #[cutile::entry()]
    fn linear_split_no_bias<const BM: i32, const BN: i32, const BK: i32>(
        y: &mut Tensor<f32, { [BM, BN] }>,
        x: &Tensor<f32, { [-1, -1] }>,
        w: &Tensor<bf16, { [-1, -1] }>,
    ) {
        y.store(split_product::<BM, BN, BK>(x, w));
    }

    /// [`rmsnorm_f32`] with `f32` input and the gain `1 + w`, `w` of type `E`.
    #[cutile::entry()]
    fn rmsnorm_zero_centered_f32<E: ElementType, const BM: i32, const BD: i32>(
        y: &mut Tensor<f32, { [BM, BD] }>,
        x: &Tensor<f32, { [-1, -1] }>,
        w: &Tensor<E, { [-1] }>,
        eps: f32,
    ) {
        let tx: Tile<f32, { [BM, BD] }> = x.load_like(y);
        let d: i32 = x.shape()[1];
        let df: f32 = convert_scalar(d);
        let ss: Tile<f32, { [BM] }> = reduce_sum(tx * tx, 1i32);
        let ss: Tile<f32, { [BM, BD] }> = ss.reshape(shape![BM, 1]).broadcast(y.shape());
        let dt: Tile<f32, { [BM, BD] }> = df.broadcast(y.shape());
        let et: Tile<f32, { [BM, BD] }> = eps.broadcast(y.shape());
        let inv: Tile<f32, { [BM, BD] }> = rsqrt(ss / dt + et, ftz::Disabled);
        let tw: Tile<E, { [BD] }> = w.partition(shape![BD]).load([0i32]);
        let tw: Tile<f32, { [BD] }> = convert_tile(tw);
        let tw: Tile<f32, { [BM, BD] }> = tw.reshape(shape![1, BD]).broadcast(y.shape());
        let one: Tile<f32, { [BM, BD] }> = constant(1.0f32, shape![BM, BD]);
        y.store(tx * inv * (one + tw));
    }

    /// `silu(a) * b`, elementwise, with `silu(x) = x / (1 + exp(-x))`. For a
    /// very negative `x` the exponential is `inf` and the quotient 0.
    #[cutile::entry()]
    fn silu_mul<const BM: i32, const BN: i32>(
        y: &mut Tensor<f32, { [BM, BN] }>,
        a: &Tensor<f32, { [-1, -1] }>,
        b: &Tensor<f32, { [-1, -1] }>,
    ) {
        let ta: Tile<f32, { [BM, BN] }> = a.load_like(y);
        let tb: Tile<f32, { [BM, BN] }> = b.load_like(y);
        let zero: Tile<f32, { [BM, BN] }> = constant(0.0f32, shape![BM, BN]);
        let one: Tile<f32, { [BM, BN] }> = constant(1.0f32, shape![BM, BN]);
        y.store(ta / (one + exp(zero - ta)) * tb);
    }

    /// `a * sigmoid(b)`, elementwise.
    #[cutile::entry()]
    fn sigmoid_mul<const BM: i32, const BN: i32>(
        y: &mut Tensor<f32, { [BM, BN] }>,
        a: &Tensor<f32, { [-1, -1] }>,
        b: &Tensor<f32, { [-1, -1] }>,
    ) {
        let ta: Tile<f32, { [BM, BN] }> = a.load_like(y);
        let tb: Tile<f32, { [BM, BN] }> = b.load_like(y);
        let zero: Tile<f32, { [BM, BN] }> = constant(0.0f32, shape![BM, BN]);
        let one: Tile<f32, { [BM, BN] }> = constant(1.0f32, shape![BM, BN]);
        y.store(ta / (one + exp(zero - tb)));
    }

    /// `a + b`, elementwise.
    #[cutile::entry()]
    fn add<const BM: i32, const BN: i32>(
        y: &mut Tensor<f32, { [BM, BN] }>,
        a: &Tensor<f32, { [-1, -1] }>,
        b: &Tensor<f32, { [-1, -1] }>,
    ) {
        let ta: Tile<f32, { [BM, BN] }> = a.load_like(y);
        let tb: Tile<f32, { [BM, BN] }> = b.load_like(y);
        y.store(ta + tb);
    }

    /// Copies block `first + p1 * step` of `x`'s columns into block `p1` of
    /// `y`, for the row tile `p0`.
    #[cutile::entry()]
    fn take_blocks<const BM: i32, const BW: i32>(
        y: &mut Tensor<f32, { [BM, BW] }>,
        x: &Tensor<f32, { [-1, -1] }>,
        first: i32,
        step: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let t: Tile<f32, { [BM, BW] }> = x
            .partition(shape![BM, BW])
            .load([pid.0, first + pid.1 * step]);
        y.store(t);
    }

    /// `y[d] = x[d] * cos[d] + x[d ^ BH] * sin[d]` within heads of
    /// `blocks * BH` columns, `blocks` even. A block holds `BH` columns, so
    /// the partner of column `d` is the same position in the neighbouring
    /// block.
    #[cutile::entry()]
    fn rotate_pairs<const BM: i32, const BH: i32>(
        y: &mut Tensor<f32, { [BM, BH] }>,
        x: &Tensor<f32, { [-1, -1] }>,
        cos: &Tensor<f32, { [-1, -1] }>,
        sin: &Tensor<f32, { [-1, -1] }>,
        blocks: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let block: i32 = pid.1;
        let partner: i32 = block + 1 - 2 * (block % 2);
        let within: i32 = block % blocks;
        let part_x = x.partition(shape![BM, BH]);
        let tx: Tile<f32, { [BM, BH] }> = part_x.load([pid.0, block]);
        let tp: Tile<f32, { [BM, BH] }> = part_x.load([pid.0, partner]);
        let tc: Tile<f32, { [BM, BH] }> = cos.partition(shape![BM, BH]).load([pid.0, within]);
        let ts: Tile<f32, { [BM, BH] }> = sin.partition(shape![BM, BH]).load([pid.0, within]);
        y.store(tx * tc + tp * ts);
    }

    /// Causal attention for query head `p1`, which reads key/value head
    /// `p1 / group`. Block `(p, p1)` takes the `BT` queries from `p * BT` and
    /// walks the key blocks `0..=p`, none of them wholly past the end, with a
    /// running softmax: `mx` is the largest score so far in each row, and
    /// `out` and `den` are the sums of `exp(s - mx) * v` and of
    /// `exp(s - mx)`. A block that raises the maximum scales what the earlier
    /// ones gave by `exp(old - new)`. On block 0 `old` is `-inf` and every row
    /// sees key 0, so that factor is 0. Tokens past the end read as zero; the
    /// causal mask hides them from every real token, and their own rows are
    /// clipped by the store.
    ///
    /// A masked score is `-inf` and weighs exactly 0, and `0 * inf` is NaN, so
    /// a bad value in `v` would reach every earlier row. The product is taken
    /// on `v` with the non-finite values set to 0, and a second one with the
    /// causal mask on a 0/1 flag of where they were says which rows read one:
    /// those are NaN. (An `inf` comes out as NaN.) A NaN or `+inf` score
    /// makes its own `exp(s - mx)` NaN, whatever the maximum does with it,
    /// and that stays in the row's sums.
    #[cutile::entry()]
    fn causal_attention<const BT: i32, const BD: i32>(
        y: &mut Tensor<f32, { [BT, BD] }>,
        q: &Tensor<f32, { [-1, -1] }>,
        k: &Tensor<f32, { [-1, -1] }>,
        v: &Tensor<f32, { [-1, -1] }>,
        group: i32,
        scale: f32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let p: i32 = pid.0;
        let head: i32 = pid.1;
        let kv: i32 = head / group;
        let bt: i32 = BT;
        let tq: Tile<f32, { [BT, BD] }> = q.partition(shape![BT, BD]).load([p, head]);
        let part_k = k.partition(shape![BT, BD]);
        let part_v = v.partition(shape![BT, BD]);
        let st: Tile<f32, { [BT, BT] }> = scale.broadcast(shape![BT, BT]);
        let idx: Tile<i32, { [BT] }> = iota(shape![BT]);
        let row: Tile<i32, { [BT, BT] }> = idx.reshape(shape![BT, 1]).broadcast(shape![BT, BT]);
        let col: Tile<i32, { [BT, BT] }> = idx.reshape(shape![1, BT]).broadcast(shape![BT, BT]);
        let zero: Tile<f32, { [BT, BT] }> = constant(0.0f32, shape![BT, BT]);
        let one: Tile<f32, { [BT, BT] }> = constant(1.0f32, shape![BT, BT]);
        let ninf: Tile<f32, { [BT, BT] }> = constant(f32::NEG_INFINITY, shape![BT, BT]);
        let zeros: Tile<f32, { [BT, BD] }> = constant(0.0f32, shape![BT, BD]);
        let ones: Tile<f32, { [BT, BD] }> = constant(1.0f32, shape![BT, BD]);
        let inf: Tile<f32, { [BT, BD] }> = constant(f32::INFINITY, shape![BT, BD]);

        // One value per query row, kept as a column so that it broadcasts.
        let mut mx: Tile<f32, { [BT, 1] }> = constant(f32::NEG_INFINITY, shape![BT, 1]);
        let mut den: Tile<f32, { [BT, 1] }> = constant(0.0f32, shape![BT, 1]);
        let mut out: Tile<f32, { [BT, BD] }> = constant(0.0f32, shape![BT, BD]);
        let mut spoiled: Tile<f32, { [BT, BD] }> = constant(0.0f32, shape![BT, BD]);
        for j in 0i32..p + 1i32 {
            let tk: Tile<f32, { [BT, BD] }> = part_k.load([j, kv]);
            let tv: Tile<f32, { [BT, BD] }> = part_v.load([j, kv]);
            let tkt: Tile<f32, { [BD, BT] }> = tk.transpose();
            let scores: Tile<f32, { [BT, BT] }> = mma(tq, tkt, zero);
            let scores: Tile<f32, { [BT, BT] }> = scores * st;
            // Row `row` sees key `col` of this block when
            // `j * BT + col <= p * BT + row`.
            let ahead: i32 = (p - j) * bt;
            let aheads: Tile<i32, { [BT, BT] }> = ahead.broadcast(shape![BT, BT]);
            let seen: Tile<bool, { [BT, BT] }> = le_tile(col, row + aheads);
            let scores: Tile<f32, { [BT, BT] }> = select(seen, scores, ninf);

            let top: Tile<f32, { [BT] }> = reduce_max(scores, 1i32);
            let top: Tile<f32, { [BT, 1] }> = top.reshape(shape![BT, 1]);
            let raised: Tile<f32, { [BT, 1] }> = max_tile(mx, top);
            let keep: Tile<f32, { [BT, 1] }> = exp(mx - raised);
            mx = raised;
            let at: Tile<f32, { [BT, BT] }> = raised.broadcast(shape![BT, BT]);
            let num: Tile<f32, { [BT, BT] }> = exp(scores - at);
            let sum: Tile<f32, { [BT] }> = reduce_sum(num, 1i32);
            let sum: Tile<f32, { [BT, 1] }> = sum.reshape(shape![BT, 1]);
            den = den * keep + sum;

            let finite: Tile<bool, { [BT, BD] }> = eq_tile(tv - tv, zeros);
            let flag: Tile<f32, { [BT, BD] }> = select(finite, zeros, ones);
            let tv: Tile<f32, { [BT, BD] }> = select(finite, tv, zeros);
            let keep: Tile<f32, { [BT, BD] }> = keep.broadcast(shape![BT, BD]);
            out = mma(num, tv, out * keep);
            let visible: Tile<f32, { [BT, BT] }> = select(seen, one, zero);
            spoiled = mma(visible, flag, spoiled);
        }
        let den: Tile<f32, { [BT, BD] }> = den.broadcast(shape![BT, BD]);
        y.store(select(gt_tile(spoiled, zeros), inf - inf, out / den));
    }

    /// `1 / (1 + exp(-x))`, elementwise.
    #[cutile::entry()]
    fn sigmoid<const BM: i32, const BN: i32>(
        y: &mut Tensor<f32, { [BM, BN] }>,
        x: &Tensor<f32, { [-1, -1] }>,
    ) {
        let tx: Tile<f32, { [BM, BN] }> = x.load_like(y);
        let zero: Tile<f32, { [BM, BN] }> = constant(0.0f32, shape![BM, BN]);
        let one: Tile<f32, { [BM, BN] }> = constant(1.0f32, shape![BM, BN]);
        y.store(one / (one + exp(zero - tx)));
    }

    /// `max(x, 0)`, elementwise. A NaN stays NaN: a comparison with NaN is
    /// false, so `x <= 0` is false for it and `select` keeps `x`. The other way
    /// round (`x > 0 ? x : 0`) would turn it into 0 and hide a bad value.
    #[cutile::entry()]
    fn relu<const BM: i32, const BN: i32>(
        y: &mut Tensor<f32, { [BM, BN] }>,
        x: &Tensor<f32, { [-1, -1] }>,
    ) {
        let tx: Tile<f32, { [BM, BN] }> = x.load_like(y);
        let zero: Tile<f32, { [BM, BN] }> = constant(0.0f32, shape![BM, BN]);
        y.store(select(le_tile(tx, zero), zero, tx));
    }

    /// `(x - mean) / scale`, with one mean and one scale per column. The
    /// columns past the end of `mean` and `scale` read as 0, so the padding of
    /// the last column block divides by 0; those elements are past the end of
    /// `y` and the store drops them.
    #[cutile::entry()]
    fn standardize<const BM: i32, const BN: i32>(
        y: &mut Tensor<f32, { [BM, BN] }>,
        x: &Tensor<f32, { [-1, -1] }>,
        mean: &Tensor<f32, { [-1] }>,
        scale: &Tensor<f32, { [-1] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let tx: Tile<f32, { [BM, BN] }> = x.load_like(y);
        let tm: Tile<f32, { [BN] }> = mean.partition(shape![BN]).load([pid.1]);
        let tm: Tile<f32, { [BM, BN] }> = tm.reshape(shape![1, BN]).broadcast(shape![BM, BN]);
        let ts: Tile<f32, { [BN] }> = scale.partition(shape![BN]).load([pid.1]);
        let ts: Tile<f32, { [BM, BN] }> = ts.reshape(shape![1, BN]).broadcast(shape![BM, BN]);
        y.store((tx - tm) / ts);
    }

    /// A causal depthwise convolution along the rows, then SiLU. `w` is
    /// `[channels, 1, width]` with `width <= BT + 1`.
    ///
    /// Block `(p, c)` writes the rows from `p * BT` of column tile `c`. It
    /// loads tile `p` of `x` and the tile before it, which is as far back as
    /// a window reaches; block 0 has no tile before and takes zeros, so the
    /// rows before the first are zero. The rows `s` back are `P @ x` on the
    /// block's own tile plus `Q @ x` on the one before, where `P` has ones at
    /// `col + s == row` and `Q` at `col + s == row + BT`.
    ///
    /// An `inf` or NaN in `x` must stay in its channel and its window, but
    /// `0 * inf` is NaN, so the matrix product would carry it to every row.
    /// The product is taken on `x` with the non-finite values set to 0. A 0/1
    /// flag of where they were, times the band of the window (one matrix per
    /// tile), says which rows read one: those are NaN. (An `inf` in the input
    /// therefore comes out as NaN, not `inf`.)
    #[cutile::entry()]
    fn causal_conv_silu<E: ElementType, const BT: i32, const BC: i32>(
        y: &mut Tensor<f32, { [BT, BC] }>,
        x: &Tensor<f32, { [-1, -1] }>,
        w: &Tensor<E, { [-1, -1, -1] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let p: i32 = pid.0;
        let part_x = x.partition(shape![BT, BC]);
        let tx: Tile<f32, { [BT, BC] }> = part_x.load([p, pid.1]);
        let before: i32 = max(p, 1i32) - 1i32;
        let tb: Tile<f32, { [BT, BC] }> = part_x.load([before, pid.1]);
        let zeros: Tile<f32, { [BT, BC] }> = constant(0.0f32, shape![BT, BC]);
        let blocks: Tile<i32, { [BT, BC] }> = p.broadcast(shape![BT, BC]);
        let block_0: Tile<i32, { [BT, BC] }> = constant(0i32, shape![BT, BC]);
        let first: Tile<bool, { [BT, BC] }> = eq_tile(blocks, block_0);
        let tb: Tile<f32, { [BT, BC] }> = select(first, zeros, tb);
        let ones_c: Tile<f32, { [BT, BC] }> = constant(1.0f32, shape![BT, BC]);
        // cutile 0.4 has no NaN constant ("Constant not supported").
        let inf: Tile<f32, { [BT, BC] }> = constant(f32::INFINITY, shape![BT, BC]);
        let nan: Tile<f32, { [BT, BC] }> = inf - inf;
        // `x - x` is 0 for a finite x and NaN for `inf` and NaN, and a
        // comparison with NaN is false. (cutile 0.4 has no `f32::MAX`.)
        let finite: Tile<bool, { [BT, BC] }> = eq_tile(tx - tx, zeros);
        let flag: Tile<f32, { [BT, BC] }> = select(finite, zeros, ones_c);
        let tx: Tile<f32, { [BT, BC] }> = select(finite, tx, zeros);
        let finite: Tile<bool, { [BT, BC] }> = eq_tile(tb - tb, zeros);
        let flag_before: Tile<f32, { [BT, BC] }> = select(finite, zeros, ones_c);
        let tb: Tile<f32, { [BT, BC] }> = select(finite, tb, zeros);

        let part_w = w.partition(shape![BC, 1, 1]);
        let width: i32 = w.shape()[2];
        let bt: i32 = BT;
        let idx: Tile<i32, { [BT] }> = iota(shape![BT]);
        let row: Tile<i32, { [BT, BT] }> = idx.reshape(shape![BT, 1]).broadcast(shape![BT, BT]);
        let col: Tile<i32, { [BT, BT] }> = idx.reshape(shape![1, BT]).broadcast(shape![BT, BT]);
        let step: Tile<i32, { [BT, BT] }> = bt.broadcast(shape![BT, BT]);
        // The row as counted from the start of the tile before.
        let later: Tile<i32, { [BT, BT] }> = row + step;
        let one: Tile<f32, { [BT, BT] }> = constant(1.0f32, shape![BT, BT]);
        let none: Tile<f32, { [BT, BT] }> = constant(0.0f32, shape![BT, BT]);

        // A row reads the tokens of its window: `col <= row < col + width`,
        // and in the tile before, `row + BT < col + width`.
        let widths: Tile<i32, { [BT, BT] }> = width.broadcast(shape![BT, BT]);
        let end: Tile<i32, { [BT, BT] }> = col + widths;
        let near: Tile<bool, { [BT, BT] }> = lt_tile(row, end);
        let band: Tile<f32, { [BT, BT] }> = select(near, one, none);
        let causal: Tile<bool, { [BT, BT] }> = le_tile(col, row);
        let band: Tile<f32, { [BT, BT] }> = select(causal, band, none);
        let near: Tile<bool, { [BT, BT] }> = lt_tile(later, end);
        let band_before: Tile<f32, { [BT, BT] }> = select(near, one, none);
        let spoiled: Tile<f32, { [BT, BC] }> = mma(band, flag, zeros);
        let spoiled: Tile<f32, { [BT, BC] }> = mma(band_before, flag_before, spoiled);

        let mut acc: Tile<f32, { [BT, BC] }> = constant(0.0f32, shape![BT, BC]);
        for back in 0i32..width {
            let backs: Tile<i32, { [BT, BT] }> = back.broadcast(shape![BT, BT]);
            let from: Tile<i32, { [BT, BT] }> = col + backs;
            let at: Tile<bool, { [BT, BT] }> = eq_tile(from, row);
            let shift: Tile<f32, { [BT, BT] }> = select(at, one, none);
            let at: Tile<bool, { [BT, BT] }> = eq_tile(from, later);
            let shift_before: Tile<f32, { [BT, BT] }> = select(at, one, none);
            let moved: Tile<f32, { [BT, BC] }> = mma(shift, tx, zeros);
            let moved: Tile<f32, { [BT, BC] }> = mma(shift_before, tb, moved);
            let tw: Tile<E, { [BC, 1, 1] }> = part_w.load([pid.1, 0i32, width - 1 - back]);
            let tw: Tile<f32, { [BC, 1, 1] }> = convert_tile(tw);
            let tw: Tile<f32, { [1, BC] }> = tw.reshape(shape![1, BC]);
            let tw: Tile<f32, { [BT, BC] }> = tw.broadcast(shape![BT, BC]);
            acc = acc + moved * tw;
        }
        let out: Tile<f32, { [BT, BC] }> = acc / (ones_c + exp(zeros - acc));
        y.store(select(gt_tile(spoiled, zeros), nan, out));
    }

    /// `exp(-exp(a_log) * softplus(a + dt))` per token and head, with
    /// `softplus(x) = max(x, 0) + ln(1 + exp(-|x|))`, which does not
    /// overflow.
    #[cutile::entry()]
    fn delta_decay<E: ElementType, const BM: i32, const BN: i32>(
        y: &mut Tensor<f32, { [BM, BN] }>,
        a: &Tensor<f32, { [-1, -1] }>,
        a_log: &Tensor<f32, { [-1] }>,
        dt: &Tensor<E, { [-1] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let ta: Tile<f32, { [BM, BN] }> = a.load_like(y);
        let tl: Tile<f32, { [BN] }> = a_log.partition(shape![BN]).load([pid.1]);
        let tl: Tile<f32, { [BM, BN] }> = tl.reshape(shape![1, BN]).broadcast(shape![BM, BN]);
        let td: Tile<E, { [BN] }> = dt.partition(shape![BN]).load([pid.1]);
        let td: Tile<f32, { [BN] }> = convert_tile(td);
        let td: Tile<f32, { [BM, BN] }> = td.reshape(shape![1, BN]).broadcast(shape![BM, BN]);
        let x: Tile<f32, { [BM, BN] }> = ta + td;
        let zero: Tile<f32, { [BM, BN] }> = constant(0.0f32, shape![BM, BN]);
        let one: Tile<f32, { [BM, BN] }> = constant(1.0f32, shape![BM, BN]);
        let low: Tile<f32, { [BM, BN] }> = exp(zero - absf(x));
        let softplus: Tile<f32, { [BM, BN] }> = max_tile(x, zero) + log(one + low);
        let rate: Tile<f32, { [BM, BN] }> = exp(tl);
        y.store(exp(zero - rate * softplus));
    }

    /// The gated delta rule. One block per head walks the tile rows of `y`
    /// in order, `BT` tokens each, carrying the `[BD, BD]` state from one to
    /// the next, and stores each of them: the token axis is owned by the
    /// block (`MAP` is 0, "owned", there), the head axis is streamed. So the
    /// work grows with the number of tokens. The last tile may be partly past
    /// the last token: its loop stops there and the store is clipped.
    ///
    /// Each token's output row is put into the output tile with a `select` on
    /// the row index, not an `mma` with a one-hot column: `0 * inf` is NaN, so
    /// that would spread a bad value in one token to every row of the head.
    #[cutile::entry()]
    fn gated_delta<const BT: i32, const BD: i32, const MAP: [i32; 2]>(
        mut y: MappedPartitionMut<f32, { [BT, BD] }, MAP>,
        q: &Tensor<f32, { [-1, -1] }>,
        k: &Tensor<f32, { [-1, -1] }>,
        v: &Tensor<f32, { [-1, -1] }>,
        decay: &Tensor<f32, { [-1, -1] }>,
        beta: &Tensor<f32, { [-1, -1] }>,
        eps: f32,
        q_scale: f32,
    ) {
        let chunks = num_tiles(&y, 0).into_dim();
        let tokens: i32 = q.shape()[0];
        let bt: i32 = BT;
        let part_q = q.partition(shape![1, BD]);
        let part_k = k.partition(shape![1, BD]);
        let part_v = v.partition(shape![1, BD]);
        let part_decay = decay.partition(shape![1, 1]);
        let part_beta = beta.partition(shape![1, 1]);
        let idx: Tile<i32, { [BT] }> = iota(shape![BT]);
        let rows: Tile<i32, { [BT, BD] }> = idx.reshape(shape![BT, 1]).broadcast(shape![BT, BD]);
        let eps_row: Tile<f32, { [1, BD] }> = eps.broadcast(shape![1, BD]);
        let scale_row: Tile<f32, { [1, BD] }> = q_scale.broadcast(shape![1, BD]);
        for index in y.iter_indices() {
            let (_owned, head) = index.components();
            let mut state: Tile<f32, { [BD, BD] }> = constant(0.0f32, shape![BD, BD]);
            for chunk in chunks {
                let first: i32 = chunk * bt;
                let here: i32 = min(bt, tokens - first);
                let mut out: Tile<f32, { [BT, BD] }> = constant(0.0f32, shape![BT, BD]);
                for r in 0i32..here {
                    let t: i32 = first + r;
                    let key: Tile<f32, { [1, BD] }> = part_k.load([t, head]);
                    let sum: Tile<f32, { [1] }> = reduce_sum(key * key, 1i32);
                    let sum: Tile<f32, { [1, BD] }> =
                        sum.reshape(shape![1, 1]).broadcast(shape![1, BD]);
                    let key: Tile<f32, { [1, BD] }> = key * rsqrt(sum + eps_row, ftz::Disabled);
                    let query: Tile<f32, { [1, BD] }> = part_q.load([t, head]);
                    let sum: Tile<f32, { [1] }> = reduce_sum(query * query, 1i32);
                    let sum: Tile<f32, { [1, BD] }> =
                        sum.reshape(shape![1, 1]).broadcast(shape![1, BD]);
                    let query: Tile<f32, { [1, BD] }> =
                        query * rsqrt(sum + eps_row, ftz::Disabled) * scale_row;
                    let value: Tile<f32, { [1, BD] }> = part_v.load([t, head]);

                    let d: Tile<f32, { [1, 1] }> = part_decay.load([t, head]);
                    let d: Tile<f32, { [BD, BD] }> = d.broadcast(shape![BD, BD]);
                    state = state * d;
                    let none: Tile<f32, { [1, BD] }> = constant(0.0f32, shape![1, BD]);
                    let recalled: Tile<f32, { [1, BD] }> = mma(key, state, none);
                    let b: Tile<f32, { [1, 1] }> = part_beta.load([t, head]);
                    let b: Tile<f32, { [1, BD] }> = b.broadcast(shape![1, BD]);
                    let delta: Tile<f32, { [1, BD] }> = (value - recalled) * b;
                    let key_column: Tile<f32, { [BD, 1] }> = key.transpose();
                    state = mma(key_column, delta, state);

                    let none: Tile<f32, { [1, BD] }> = constant(0.0f32, shape![1, BD]);
                    let row: Tile<f32, { [1, BD] }> = mma(query, state, none);
                    let now: Tile<i32, { [BT, BD] }> = r.broadcast(shape![BT, BD]);
                    let at: Tile<bool, { [BT, BD] }> = eq_tile(rows, now);
                    let row: Tile<f32, { [BT, BD] }> = row.broadcast(shape![BT, BD]);
                    out = select(at, row, out);
                }
                y.store(out, coord((chunk, head)));
            }
        }
    }
}
