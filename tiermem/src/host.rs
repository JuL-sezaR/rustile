//! Page-locked host memory for spilled contents.
//!
//! Page-locking is the slow part of a first spill (about 0.3 ms per MiB on
//! the development machine), so memory that has been locked is kept and
//! serves a later spill. The pool works in one of two ways:
//!
//! - [`HostAlloc::Lazy`](crate::HostAlloc): a chunk is locked for each block
//!   and holds only that block. An unused chunk is reused by a block of the
//!   same size, and unlocked when the limit needs its room for another size.
//!   Nothing is ever split, so nothing fragments.
//! - [`HostAlloc::Eager`](crate::HostAlloc): one arena is locked up front and
//!   blocks are cut from it. Blocks of different sizes can leave free space
//!   in pieces; [`HostPool::compact`] moves the blocks together when a
//!   request fits the free space but not any one piece.
//!
//! The pool hands out bytes, not elements, so tensors of every element type
//! share it. Blocks are packed without padding: they are only ever read or
//! written as bytes, by a driver copy, by [`HostBlock::fill_from`] or by
//! [`Manager::host_rows`](crate::Manager::host_rows), none of which needs
//! alignment.
//!
//! [`Manager::estimate`](crate::Manager::estimate) works on a **shadow** of a
//! pool ([`HostPool::shadow`]): the same limit, chunks and free ranges, with no
//! memory behind them. It does all the same accounting, and locks, unlocks,
//! reads and writes nothing.

use cutile::cuda_core::{Device, DriverError, sys};
use std::mem::MaybeUninit;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// The free byte ranges of one chunk as `(offset, len)`, sorted by offset.
/// Neighbouring ranges are merged, so a chunk with nothing in use is one
/// range.
#[derive(Debug, Clone, PartialEq)]
struct FreeList(Vec<(usize, usize)>);

impl FreeList {
    fn whole(len: usize) -> Self {
        Self(vec![(0, len)])
    }

    /// The smallest free range that holds `len` bytes: its index and length.
    fn best_fit(&self, len: usize) -> Option<(usize, usize)> {
        self.0
            .iter()
            .enumerate()
            .filter(|&(_, &(_, free))| free >= len)
            .min_by_key(|&(_, &(_, free))| free)
            .map(|(index, &(_, free))| (index, free))
    }

    /// Takes `len` bytes from the front of range `index`, which must hold
    /// them. Returns their offset.
    fn take(&mut self, index: usize, len: usize) -> usize {
        let (offset, free) = self.0[index];
        if len == free {
            self.0.remove(index);
        } else {
            self.0[index] = (offset + len, free - len);
        }
        offset
    }

    fn give(&mut self, offset: usize, len: usize) {
        let at = self.0.partition_point(|&(o, _)| o < offset);
        self.0.insert(at, (offset, len));
        if at + 1 < self.0.len() && offset + len == self.0[at + 1].0 {
            self.0[at].1 += self.0[at + 1].1;
            self.0.remove(at + 1);
        }
        if at > 0 && self.0[at - 1].0 + self.0[at - 1].1 == offset {
            self.0[at - 1].1 += self.0[at].1;
            self.0.remove(at);
        }
    }

    fn is_whole(&self, len: usize) -> bool {
        self.0 == [(0, len)]
    }

    fn total(&self) -> usize {
        self.0.iter().map(|&(_, len)| len).sum()
    }
}

/// One page-locked allocation.
struct Chunk {
    id: u64,
    /// `None` in a shadow pool, which has no memory.
    ptr: Option<NonNull<u8>>,
    bytes: usize,
    free: FreeList,
}

struct Inner {
    limit: usize,
    chunks: Vec<Chunk>,
    next_id: u64,
    pinned_bytes: usize,
    pin_time: Duration,
    /// The device whose context the chunks were allocated in.
    device: Option<Arc<Device>>,
    /// The pool only keeps accounts: no chunk of it has memory.
    shadow: bool,
}

// SAFETY: the chunks are plain host memory, and the pointers into them are
// only used while the lock is held or through a `HostBlock`, which owns its
// range exclusively.
unsafe impl Send for Inner {}

impl Inner {
    fn add_chunk(&mut self, ptr: Option<NonNull<u8>>, bytes: usize) {
        self.pinned_bytes += bytes;
        let id = self.next_id;
        self.next_id += 1;
        self.chunks.push(Chunk {
            id,
            ptr,
            bytes,
            free: FreeList::whole(bytes),
        });
    }

    fn pin(&mut self, device: &Arc<Device>, bytes: usize) -> Result<(), DriverError> {
        let start = Instant::now();
        device.bind_to_thread()?;
        let mut raw = std::ptr::null_mut();
        // SAFETY: the device's context is current and `raw` is a valid
        // out-pointer.
        let code = unsafe { sys::cuMemAllocHost_v2(&mut raw, bytes) };
        if code != sys::cudaError_enum_CUDA_SUCCESS {
            return Err(DriverError(code));
        }
        let ptr = NonNull::new(raw.cast::<u8>())
            .ok_or(DriverError(sys::cudaError_enum_CUDA_ERROR_OUT_OF_MEMORY))?;
        self.pin_time += start.elapsed();
        self.device.get_or_insert_with(|| device.clone());
        self.add_chunk(Some(ptr), bytes);
        Ok(())
    }

    fn unpin(&mut self, index: usize) {
        let chunk = self.chunks.swap_remove(index);
        self.pinned_bytes -= chunk.bytes;
        let Some(ptr) = chunk.ptr else {
            return;
        };
        if let Some(device) = &self.device {
            let _ = device.bind_to_thread();
        }
        // SAFETY: allocated by `cuMemAllocHost_v2` and freed exactly once.
        // The chunk has no block in use, so no copy can still be reading or
        // writing it.
        unsafe { sys::cuMemFreeHost(ptr.as_ptr().cast()) };
    }
}

impl Drop for Inner {
    fn drop(&mut self) {
        // Every block holds a reference to the pool, so none is left.
        while !self.chunks.is_empty() {
            self.unpin(0);
        }
    }
}

/// A pool of page-locked host memory, limited to `limit` bytes.
pub(crate) struct HostPool(Arc<Mutex<Inner>>);

fn lock(inner: &Mutex<Inner>) -> MutexGuard<'_, Inner> {
    inner
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

impl HostPool {
    pub(crate) fn new(limit: usize) -> Self {
        Self(Arc::new(Mutex::new(Inner {
            limit,
            chunks: Vec::new(),
            next_id: 0,
            pinned_bytes: 0,
            pin_time: Duration::ZERO,
            device: None,
            shadow: false,
        })))
    }

    /// A pool with no memory behind it that accounts as this one would from
    /// here on: the same limit, chunks in the same order, and free ranges. The
    /// ranges that are in use here are in use there, until a block made for one
    /// with [`HostPool::shadow_block`] is dropped.
    pub(crate) fn shadow(&self) -> HostPool {
        let inner = lock(&self.0);
        let chunks = inner
            .chunks
            .iter()
            .map(|chunk| Chunk {
                id: chunk.id,
                ptr: None,
                bytes: chunk.bytes,
                free: chunk.free.clone(),
            })
            .collect();
        HostPool(Arc::new(Mutex::new(Inner {
            limit: inner.limit,
            chunks,
            next_id: inner.next_id,
            pinned_bytes: inner.pinned_bytes,
            pin_time: Duration::ZERO,
            device: None,
            shadow: true,
        })))
    }

    /// The block of a shadow pool that stands for a block of the pool it was
    /// made from, whose [`HostBlock::range`] is `range`. Its range is already
    /// marked as used; dropping the block gives it back. Make one for each
    /// block in use, and no more.
    ///
    /// Panics on a pool with memory: such a block would give back a range that
    /// its real owner still uses.
    pub(crate) fn shadow_block(&self, range: BlockRange) -> HostBlock {
        assert!(lock(&self.0).shadow, "not a shadow pool");
        HostBlock {
            ptr: None,
            bytes: range.bytes,
            home: range.home,
            pool: self.0.clone(),
        }
    }

    /// Page-locks one chunk of `bytes` now, to be cut into blocks.
    pub(crate) fn reserve(&self, device: &Arc<Device>, bytes: usize) -> Result<(), DriverError> {
        if bytes == 0 {
            return Ok(());
        }
        lock(&self.0).pin(device, bytes)
    }

    /// A block of `bytes` bytes, or `None` if the pool has no room for it.
    ///
    /// With `grow` (lazy allocation) the block gets a chunk of its own: an
    /// unused chunk of exactly this size, or a newly locked one. Unused
    /// chunks of other sizes are unlocked first if the limit requires it.
    /// Without `grow` the block is cut from the smallest free range that
    /// holds it.
    pub(crate) fn alloc(
        &self,
        device: &Arc<Device>,
        bytes: usize,
        grow: bool,
    ) -> Result<Option<HostBlock>, DriverError> {
        self.alloc_on(Some(device), bytes, grow)
    }

    /// [`HostPool::alloc`] on a shadow pool, which needs no device.
    pub(crate) fn alloc_shadow(
        &self,
        bytes: usize,
        grow: bool,
    ) -> Result<Option<HostBlock>, DriverError> {
        self.alloc_on(None, bytes, grow)
    }

    /// `device` is `None` for a shadow pool and only then.
    fn alloc_on(
        &self,
        device: Option<&Arc<Device>>,
        bytes: usize,
        grow: bool,
    ) -> Result<Option<HostBlock>, DriverError> {
        let block = |ptr, home| HostBlock {
            ptr,
            bytes,
            home,
            pool: self.0.clone(),
        };
        let mut inner = lock(&self.0);
        assert_eq!(
            inner.shadow,
            device.is_none(),
            "a shadow pool is used without a device, and no other pool is"
        );
        if bytes == 0 {
            let ptr = (!inner.shadow).then(NonNull::dangling);
            return Ok(Some(block(ptr, None)));
        }
        let unused = |chunk: &Chunk| chunk.free.is_whole(chunk.bytes);
        let (index, range) = if grow {
            match inner
                .chunks
                .iter()
                .position(|chunk| chunk.bytes == bytes && unused(chunk))
            {
                Some(index) => (index, 0),
                None => {
                    while inner.pinned_bytes.saturating_add(bytes) > inner.limit {
                        match inner.chunks.iter().position(unused) {
                            Some(index) => inner.unpin(index),
                            None => return Ok(None),
                        }
                    }
                    match device {
                        Some(device) => inner.pin(device, bytes)?,
                        None => inner.add_chunk(None, bytes),
                    }
                    (inner.chunks.len() - 1, 0)
                }
            }
        } else {
            let fit = inner
                .chunks
                .iter()
                .enumerate()
                .filter_map(|(c, chunk)| chunk.free.best_fit(bytes).map(|(r, free)| (free, c, r)))
                .min();
            match fit {
                Some((_, index, range)) => (index, range),
                None => return Ok(None),
            }
        };
        let chunk = &mut inner.chunks[index];
        let offset = chunk.free.take(range, bytes);
        // SAFETY: `offset + bytes` lies within the chunk.
        let ptr = chunk.ptr.map(|base| unsafe { base.add(offset) });
        Ok(Some(block(ptr, Some((chunk.id, offset)))))
    }

    /// An arena in a shadow pool, for tests that build a manager's state
    /// without a GPU.
    #[cfg(test)]
    pub(crate) fn reserve_shadow(&self, bytes: usize) {
        let mut inner = lock(&self.0);
        assert!(inner.shadow, "not a shadow pool");
        inner.add_chunk(None, bytes);
    }

    /// Free bytes in chunks that are partly in use: room that exists but may
    /// be in pieces too small for a request.
    pub(crate) fn fragmented_free_bytes(&self) -> usize {
        lock(&self.0)
            .chunks
            .iter()
            .filter(|chunk| !chunk.free.is_whole(chunk.bytes))
            .map(|chunk| chunk.free.total())
            .sum()
    }

    /// Moves the blocks of each chunk together, so that its free bytes
    /// become one range. `blocks` must be every block in use; holding each
    /// one exclusively is what makes moving it safe. Returns false, moving
    /// nothing, if some block of a chunk is missing from `blocks`.
    pub(crate) fn compact(&self, blocks: &mut [&mut HostBlock]) -> bool {
        let mut inner = lock(&self.0);
        let in_chunk =
            |block: &HostBlock, chunk: &Chunk| block.home.is_some_and(|(id, _)| id == chunk.id);
        for chunk in &inner.chunks {
            let held: usize = blocks
                .iter()
                .filter(|block| in_chunk(block, chunk))
                .map(|block| block.bytes)
                .sum();
            if held + chunk.free.total() != chunk.bytes {
                return false;
            }
        }
        blocks.sort_by_key(|block| block.home);
        for chunk in &mut inner.chunks {
            let mut end = 0;
            for block in blocks.iter_mut().filter(|block| in_chunk(block, chunk)) {
                let offset = block.home.map_or(0, |(_, offset)| offset);
                if offset != end {
                    if let Some(base) = chunk.ptr {
                        // SAFETY: both ranges lie inside the chunk. The block
                        // is borrowed exclusively and every other block of the
                        // chunk is in `blocks` too (checked above), so no copy
                        // is reading or writing either range. They may overlap,
                        // which `copy` allows.
                        unsafe {
                            let at = base.as_ptr();
                            std::ptr::copy(at.add(offset), at.add(end), block.bytes);
                            block.ptr = Some(base.add(end));
                        }
                    }
                    block.home = Some((chunk.id, end));
                }
                end += block.bytes;
            }
            chunk.free = FreeList(if end < chunk.bytes {
                vec![(end, chunk.bytes - end)]
            } else {
                Vec::new()
            });
        }
        true
    }

    /// Unlocks every chunk with no block in use, and returns the bytes
    /// unlocked. A block that a copy is still using is in use, so its chunk is
    /// kept.
    pub(crate) fn release_unused(&self) -> usize {
        let mut inner = lock(&self.0);
        let before = inner.pinned_bytes;
        while let Some(index) = inner
            .chunks
            .iter()
            .position(|chunk| chunk.free.is_whole(chunk.bytes))
        {
            inner.unpin(index);
        }
        before - inner.pinned_bytes
    }

    /// Bytes page-locked, in use or not.
    pub(crate) fn pinned_bytes(&self) -> usize {
        lock(&self.0).pinned_bytes
    }

    /// Total time spent page-locking.
    pub(crate) fn pin_time(&self) -> Duration {
        lock(&self.0).pin_time
    }
}

/// An exclusively owned range of page-locked memory holding the contents of
/// one tensor. Dropping it gives the range back to the pool.
///
/// The memory starts out uninitialized; a block is only made reachable as a
/// tensor's host copy once the device or [`HostBlock::fill_from`] has filled
/// it.
pub(crate) struct HostBlock {
    /// `None` for a block of a shadow pool.
    ptr: Option<NonNull<u8>>,
    bytes: usize,
    /// Chunk id and offset of the range; `None` for an empty block.
    home: Option<(u64, usize)>,
    pool: Arc<Mutex<Inner>>,
}

/// Where a block is in its pool, which is all a shadow pool needs to know
/// about it.
#[derive(Debug, Clone, Copy)]
pub(crate) struct BlockRange {
    home: Option<(u64, usize)>,
    bytes: usize,
}

// SAFETY: plain host memory owned by this block; after it has been filled it
// is only read.
unsafe impl Send for HostBlock {}
unsafe impl Sync for HostBlock {}

impl HostBlock {
    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }

    pub(crate) fn range(&self) -> BlockRange {
        BlockRange {
            home: self.home,
            bytes: self.bytes,
        }
    }

    /// The start of the block. It is not aligned for `T`: use it only as the
    /// host side of a driver copy or to copy bytes out, never to read or
    /// write a `T` directly.
    ///
    /// Panics for a block of a shadow pool, which has no memory.
    pub(crate) fn as_ptr<T>(&self) -> *mut T {
        self.ptr
            .expect("a shadow block has no memory")
            .as_ptr()
            .cast()
    }

    /// Copies `bytes` into the block, which must be exactly as long. The bytes
    /// may include uninitialized ones (the padding of an element type): they
    /// are only ever copied, by this and by the driver, never read as `u8` on
    /// the host.
    pub(crate) fn fill_from(&mut self, bytes: &[MaybeUninit<u8>]) {
        assert_eq!(
            bytes.len(),
            self.bytes,
            "the source and the block differ in size"
        );
        // SAFETY: the block is valid for writes of `self.bytes` bytes, which
        // is the length of `bytes` (asserted above); an empty block has a
        // dangling pointer, which a copy of nothing allows. A copy by the
        // driver holds the block or a shared handle to it, so with `&mut
        // self` none is reading or writing the range. The pool hands out no
        // reference into its memory, so `bytes` cannot overlap it.
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                self.as_ptr::<MaybeUninit<u8>>(),
                self.bytes,
            )
        };
    }
}

impl Drop for HostBlock {
    fn drop(&mut self) {
        let Some((id, offset)) = self.home else {
            return;
        };
        let mut inner = lock(&self.pool);
        if let Some(chunk) = inner.chunks.iter_mut().find(|chunk| chunk.id == id) {
            chunk.free.give(offset, self.bytes);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cutile::cuda_async::device_context::{get_default_device, with_device};

    // The `pool_` tests lock host memory, which needs a GPU. CI skips them by
    // that prefix where there is none.

    const S: usize = 4096;

    fn device() -> Arc<Device> {
        with_device(get_default_device(), |device| device.new_stream())
            .unwrap()
            .unwrap()
            .device()
            .clone()
    }

    fn fill(block: &mut HostBlock, value: u8) {
        block.fill_from(&vec![MaybeUninit::new(value); block.bytes()]);
    }

    fn holds(block: &HostBlock, value: u8) -> bool {
        // SAFETY: the tests read only blocks they have filled, and the block
        // is borrowed, so nothing writes or moves it meanwhile.
        let bytes = unsafe { std::slice::from_raw_parts(block.as_ptr::<u8>(), block.bytes()) };
        bytes.iter().all(|&b| b == value)
    }

    #[test]
    fn pool_locks_a_chunk_for_each_block_and_reuses_one_of_the_same_size() {
        let (device, pool) = (device(), HostPool::new(usize::MAX));
        let empty = pool.alloc(&device, 0, true).unwrap().unwrap();
        assert_eq!((empty.bytes(), pool.pinned_bytes()), (0, 0));

        let mut a = pool.alloc(&device, S, true).unwrap().unwrap();
        let mut b = pool.alloc(&device, S, true).unwrap().unwrap();
        fill(&mut a, 1);
        fill(&mut b, 2);
        assert!(holds(&a, 1) && holds(&b, 2), "the blocks do not overlap");
        assert_eq!(pool.pinned_bytes(), 2 * S);
        assert!(pool.pin_time() > Duration::ZERO);

        let first = a.as_ptr::<u8>();
        drop(a);
        let again = pool.alloc(&device, S, true).unwrap().unwrap();
        assert_eq!(again.as_ptr::<u8>(), first);
        assert_eq!(pool.pinned_bytes(), 2 * S);
        let other = pool.alloc(&device, 2 * S, true).unwrap().unwrap();
        assert_eq!(other.bytes(), 2 * S);
        assert_eq!(pool.pinned_bytes(), 4 * S);
    }

    #[test]
    fn pool_stays_within_its_limit_and_unlocks_unused_chunks_to_do_so() {
        let (device, pool) = (device(), HostPool::new(2 * S));
        let a = pool.alloc(&device, S, true).unwrap().unwrap();
        let b = pool.alloc(&device, S, true).unwrap().unwrap();
        assert!(pool.alloc(&device, S, true).unwrap().is_none());
        assert_eq!(pool.pinned_bytes(), 2 * S);

        // Another size cannot use a free chunk, but its room can be given up.
        drop(a);
        let c = pool.alloc(&device, S / 2, true).unwrap().unwrap();
        assert_eq!(pool.pinned_bytes(), S + S / 2);
        // More than the unused chunks can give: nothing to return.
        assert!(pool.alloc(&device, 2 * S, true).unwrap().is_none());
        drop((b, c));
        assert!(pool.alloc(&device, 2 * S, true).unwrap().is_some());
        assert_eq!(pool.pinned_bytes(), 2 * S);
    }

    #[test]
    fn pool_compaction_moves_the_blocks_together_and_keeps_their_bytes() {
        let (device, pool) = (device(), HostPool::new(4 * S));
        pool.reserve(&device, 4 * S).unwrap();
        let cut = || pool.alloc(&device, S, false).unwrap().unwrap();
        let (a, mut b, c, mut d) = (cut(), cut(), cut(), cut());
        fill(&mut b, 2);
        fill(&mut d, 4);
        assert!(pool.alloc(&device, S, false).unwrap().is_none(), "full");
        assert_eq!(pool.fragmented_free_bytes(), 0);
        drop((a, c));
        assert_eq!(pool.fragmented_free_bytes(), 2 * S);
        assert!(pool.alloc(&device, 2 * S, false).unwrap().is_none());

        let before = (b.as_ptr::<u8>(), d.as_ptr::<u8>());
        assert!(!pool.compact(&mut [&mut d]), "`b` is missing");
        assert_eq!((b.as_ptr::<u8>(), d.as_ptr::<u8>()), before);

        assert!(pool.compact(&mut [&mut d, &mut b]));
        assert!(holds(&b, 2) && holds(&d, 4));
        let mut wide = pool.alloc(&device, 2 * S, false).unwrap().unwrap();
        fill(&mut wide, 5);
        assert!(holds(&b, 2) && holds(&d, 4), "the free range is free");
        assert_eq!(pool.pinned_bytes(), 4 * S, "the arena never grows");
    }

    #[test]
    fn pool_release_unlocks_only_the_chunks_with_no_block_in_use() {
        let (device, pool) = (device(), HostPool::new(usize::MAX));
        let a = pool.alloc(&device, S, true).unwrap().unwrap();
        let mut b = pool.alloc(&device, 2 * S, true).unwrap().unwrap();
        fill(&mut b, 2);
        assert_eq!(pool.release_unused(), 0);
        drop(a);
        assert_eq!(pool.release_unused(), S);
        assert_eq!(pool.pinned_bytes(), 2 * S);
        assert!(holds(&b, 2));
        drop(b);
        assert_eq!(pool.release_unused(), 2 * S);
        assert_eq!(pool.pinned_bytes(), 0);
    }

    // The `shadow_` tests use pools made by `shadow` only, lock nothing and
    // need no GPU.

    fn empty_shadow(limit: usize) -> HostPool {
        HostPool::new(limit).shadow()
    }

    #[test]
    fn shadow_chunks_count_against_the_limit_and_are_reused() {
        let pool = empty_shadow(2 * S);
        let a = pool.alloc_shadow(S, true).unwrap().unwrap();
        let b = pool.alloc_shadow(S, true).unwrap().unwrap();
        assert!(pool.alloc_shadow(S, true).unwrap().is_none());
        assert_eq!(pool.pinned_bytes(), 2 * S);
        assert_eq!(pool.pin_time(), Duration::ZERO);

        drop(a);
        let c = pool.alloc_shadow(S / 2, true).unwrap().unwrap();
        assert_eq!(
            pool.pinned_bytes(),
            S + S / 2,
            "the unused chunk was given up"
        );
        drop((b, c));
        assert_eq!(pool.release_unused(), S + S / 2);
        assert_eq!(pool.pinned_bytes(), 0);
    }

    #[test]
    fn shadow_arena_compacts_by_offsets_alone() {
        let pool = empty_shadow(4 * S);
        pool.reserve_shadow(4 * S);
        let cut = || pool.alloc_shadow(S, false).unwrap().unwrap();
        let (a, mut b, c, mut d) = (cut(), cut(), cut(), cut());
        drop((a, c));
        assert_eq!(pool.fragmented_free_bytes(), 2 * S);
        assert!(pool.alloc_shadow(2 * S, false).unwrap().is_none());
        assert!(pool.compact(&mut [&mut d, &mut b]));
        assert_eq!(
            (b.range().home, d.range().home),
            (Some((0, 0)), Some((0, S)))
        );
        assert!(pool.alloc_shadow(2 * S, false).unwrap().is_some());
    }

    #[test]
    fn shadow_block_stands_for_a_used_range_and_gives_it_back_once_dropped() {
        let source = empty_shadow(2 * S);
        let a = source.alloc_shadow(S, true).unwrap().unwrap();
        let _b = source.alloc_shadow(S, true).unwrap().unwrap();

        let shadow = source.shadow();
        assert!(shadow.alloc_shadow(S, true).unwrap().is_none(), "both used");
        let stand_in = shadow.shadow_block(a.range());
        drop(stand_in);
        let again = shadow.alloc_shadow(S, true).unwrap().unwrap();
        assert_eq!(again.range().home, a.range().home);
        // The pool the shadow was made from has not changed.
        assert!(source.alloc_shadow(S, true).unwrap().is_none());
    }

    #[test]
    #[should_panic(expected = "a shadow block has no memory")]
    fn shadow_blocks_cannot_be_read_or_written() {
        let pool = empty_shadow(S);
        let block = pool.alloc_shadow(S, true).unwrap().unwrap();
        block.as_ptr::<u8>();
    }

    #[test]
    fn a_take_comes_from_the_front_of_its_range_and_is_not_padded() {
        let mut free = FreeList::whole(1024);
        assert_eq!(free.take(0, 100), 0);
        assert_eq!(free.take(0, 64), 100);
        assert_eq!(free, FreeList(vec![(164, 860)]));
        assert_eq!(free.total(), 860);
    }

    #[test]
    fn taking_a_whole_range_removes_it() {
        let mut free = FreeList::whole(100);
        assert_eq!(free.take(0, 100), 0);
        assert_eq!(free, FreeList(vec![]));
        assert_eq!(free.total(), 0);
    }

    #[test]
    fn best_fit_prefers_the_smallest_range_that_holds_the_request() {
        let free = FreeList(vec![(0, 512), (1024, 128), (2048, 256)]);
        assert_eq!(free.best_fit(128), Some((1, 128)));
        assert_eq!(free.best_fit(200), Some((2, 256)));
        assert_eq!(free.best_fit(1024), None);
    }

    #[test]
    fn giving_back_merges_with_both_neighbours() {
        let mut free = FreeList::whole(384);
        let a = free.take(0, 128);
        let b = free.take(0, 128);
        let c = free.take(0, 128);
        free.give(a, 128);
        free.give(c, 128);
        assert_eq!(free, FreeList(vec![(0, 128), (256, 128)]));
        assert!(!free.is_whole(384));
        free.give(b, 128);
        assert!(free.is_whole(384));
    }
}
