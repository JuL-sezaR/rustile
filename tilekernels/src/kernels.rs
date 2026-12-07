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
    /// `p1 / group`. The tile holds the whole sequence. Tokens past the end
    /// read as zero; the causal mask hides them from every real token, and
    /// their own rows are clipped by the store.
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
        let head: i32 = pid.1;
        let kv: i32 = head / group;
        let tq: Tile<f32, { [BT, BD] }> = q.partition(shape![BT, BD]).load([0i32, head]);
        let tk: Tile<f32, { [BT, BD] }> = k.partition(shape![BT, BD]).load([0i32, kv]);
        let tv: Tile<f32, { [BT, BD] }> = v.partition(shape![BT, BD]).load([0i32, kv]);
        let tkt: Tile<f32, { [BD, BT] }> = tk.transpose();
        let zero: Tile<f32, { [BT, BT] }> = constant(0.0f32, shape![BT, BT]);
        let scores: Tile<f32, { [BT, BT] }> = mma(tq, tkt, zero);
        let st: Tile<f32, { [BT, BT] }> = scale.broadcast(shape![BT, BT]);
        let scores: Tile<f32, { [BT, BT] }> = scores * st;
        let idx: Tile<i32, { [BT] }> = iota(shape![BT]);
        let row: Tile<i32, { [BT, BT] }> = idx.reshape(shape![BT, 1]).broadcast(shape![BT, BT]);
        let col: Tile<i32, { [BT, BT] }> = idx.reshape(shape![1, BT]).broadcast(shape![BT, BT]);
        let seen: Tile<bool, { [BT, BT] }> = le_tile(col, row);
        let ninf: Tile<f32, { [BT, BT] }> = constant(f32::NEG_INFINITY, shape![BT, BT]);
        let scores: Tile<f32, { [BT, BT] }> = select(seen, scores, ninf);
        let mx: Tile<f32, { [BT] }> = reduce_max(scores, 1i32);
        let mx: Tile<f32, { [BT, BT] }> = mx.reshape(shape![BT, 1]).broadcast(shape![BT, BT]);
        let num: Tile<f32, { [BT, BT] }> = exp(scores - mx);
        let den: Tile<f32, { [BT] }> = reduce_sum(num, 1i32);
        let den: Tile<f32, { [BT, BT] }> = den.reshape(shape![BT, 1]).broadcast(shape![BT, BT]);
        let weights: Tile<f32, { [BT, BT] }> = num / den;
        let out: Tile<f32, { [BT, BD] }> = constant(0.0f32, shape![BT, BD]);
        y.store(mma(weights, tv, out));
    }
}
