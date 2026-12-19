//! `Manager::host_rows` on a real GPU: rows of a tensor read from its copy in
//! host memory.

use cutile::api;
use cutile::prelude::*;
use tiermem::{Config, Hint, HostAlloc, Manager, Policy, TensorId, TierError};

const ROWS: usize = 5;
const WIDTH: usize = 3;
const BYTES: usize = ROWS * WIDTH * size_of::<f32>();

/// Big enough that a copy of it is still running when its submission returns.
const BIG_N: usize = 8 * 1024 * 1024;
const BIG: usize = BIG_N * size_of::<f32>();

/// A `ROWS` x `WIDTH` table in which element `(row, column)` is
/// `10 * row + column`.
fn table() -> Vec<f32> {
    expected(&[0, 1, 2, 3, 4])
}

/// The elements of `rows` of [`table`], in that order.
fn expected(rows: &[usize]) -> Vec<f32> {
    rows.iter()
        .flat_map(|&row| (0..WIDTH).map(move |column| (10 * row + column) as f32))
        .collect()
}

/// Room for exactly one table on the device.
fn manager() -> Manager {
    Manager::new(Config::new(BYTES, Policy::EvictLru))
}

fn from_host(m: &mut Manager) -> TensorId {
    m.register_host(&table(), &[ROWS, WIDTH], Hint::Evictable)
        .unwrap()
}

fn read(m: &Manager, id: TensorId, rows: &[usize]) -> Option<Vec<f32>> {
    m.host_rows::<f32>(id, rows).unwrap()
}

fn filled(value: f32, shape: &[usize]) -> Tensor<f32> {
    api::full(value, shape).sync().unwrap()
}

/// Makes `id` leave the device, by admitting another tensor of its size.
fn push_out(m: &mut Manager, id: TensorId, bytes: usize) {
    let other = filled(0.0, &[bytes / size_of::<f32>()]);
    m.register(other, Hint::Evictable).unwrap();
    assert!(!m.is_resident(id));
}

fn assert_invalid(result: Result<Option<Vec<f32>>, TierError>, needle: &str) {
    match result {
        Err(TierError::InvalidArgument(why)) => assert!(why.contains(needle), "{why}"),
        other => panic!("expected InvalidArgument about {needle}, got {other:?}"),
    }
}

#[test]
fn rows_of_a_spilled_tensor_come_in_the_order_asked() {
    let mut m = manager();
    let a = from_host(&mut m);
    assert_eq!(
        read(&m, a, &[3, 0, 3, 4]),
        Some(expected(&[3, 0, 3, 4])),
        "registered from host memory and never loaded"
    );
    assert_eq!(read(&m, a, &[]), Some(Vec::new()));
    assert_eq!(m.stats().resident_bytes, 0, "nothing was loaded");

    m.ensure_resident(&[a]).unwrap();
    push_out(&mut m, a, BYTES);
    assert_eq!(read(&m, a, &[4, 1]), Some(expected(&[4, 1])));
}

#[test]
fn a_resident_tensor_with_a_clean_copy_is_read() {
    let mut m = manager();
    let a = from_host(&mut m);
    m.ensure_resident(&[a]).unwrap();
    assert_eq!(read(&m, a, &[2, 0]), Some(expected(&[2, 0])));
    assert!(m.is_resident(a));
}

#[test]
fn a_reload_in_flight_leaves_the_host_copy_readable() {
    let mut m = Manager::new(Config::new(BIG, Policy::EvictLru));
    let data: Vec<f32> = (0..BIG_N).map(|i| i as f32).collect();
    let a = m
        .register_host(&data, &[BIG_N / 1024, 1024], Hint::Evictable)
        .unwrap();
    assert_eq!(m.prefetch(&[a]).unwrap(), 1);
    assert_eq!(m.stats().reloads, 0, "still in flight");

    let last = BIG_N / 1024 - 1;
    let got = read(&m, a, &[last, 0]).expect("the source of the reload");
    assert_eq!(got[..1024], data[last * 1024..]);
    assert_eq!(got[1024..], data[..1024]);
    assert_eq!(m.stats().reloads, 0, "the read did not wait for it");
}

#[test]
fn a_tensor_without_a_host_copy_gets_one_when_it_is_spilled() {
    let mut m = manager();
    let device = api::full(6.0f32, &[ROWS, WIDTH]).sync().unwrap();
    let a = m.register(device, Hint::Evictable).unwrap();
    assert_eq!(
        read(&m, a, &[0]),
        None,
        "its contents are only on the device"
    );

    push_out(&mut m, a, BYTES);
    assert_eq!(read(&m, a, &[0]), Some(vec![6.0; WIDTH]));
}

#[test]
fn writing_to_a_tensor_ends_the_copy_until_the_next_spill() {
    let mut m = manager();
    let a = from_host(&mut m);
    m.ensure_resident(&[a]).unwrap();
    *m.tensor_mut::<f32>(a).unwrap() = filled(9.0, &[ROWS, WIDTH]);
    assert_eq!(read(&m, a, &[1]), None, "the copy is stale");

    push_out(&mut m, a, BYTES);
    assert_eq!(read(&m, a, &[1]), Some(vec![9.0; WIDTH]));
}

#[test]
fn a_clean_copy_freed_for_the_host_limit_is_gone() {
    let mut m = Manager::new(Config {
        host_limit_bytes: BYTES,
        ..Config::new(BYTES, Policy::EvictLru)
    });
    let a = from_host(&mut m);
    m.ensure_resident(&[a]).unwrap();
    let b = from_host(&mut m);
    assert_eq!(m.stats().clean_copies_dropped, 1);
    assert_eq!(read(&m, a, &[0]), None, "b's host block was a's copy");
    assert_eq!(read(&m, b, &[2]), Some(expected(&[2])));
}

#[test]
fn a_tensor_being_written_back_gives_none_until_the_copy_is_noticed() {
    let mut m = Manager::new(Config::new(BIG, Policy::EvictLru));
    let a = m.register(filled(7.0, &[BIG_N]), Hint::Evictable).unwrap();
    assert_eq!(m.write_back(&[a]).unwrap(), 1);
    assert_eq!(
        read(&m, a, &[0, BIG_N - 1]),
        None,
        "the block is being written"
    );

    push_out(&mut m, a, BIG);
    assert_eq!(read(&m, a, &[0, BIG_N - 1]), Some(vec![7.0, 7.0]));
}

#[test]
fn a_rebuilt_tensor_has_no_host_copy() {
    let mut m = manager();
    let a = m
        .register_reconstructible(filled(5.0, &[ROWS, WIDTH]), Hint::Evictable, || {
            Ok(api::full(5.0f32, &[ROWS, WIDTH]).sync()?)
        })
        .unwrap();
    assert_eq!(read(&m, a, &[0]), None);
    push_out(&mut m, a, BYTES);
    assert_eq!(read(&m, a, &[0]), None);
}

#[test]
fn a_row_is_everything_below_the_first_dimension() {
    let mut m = manager();
    let data: Vec<f32> = (0..12).map(|i| i as f32).collect();
    let flat = m.register_host(&data, &[12], Hint::Evictable).unwrap();
    assert_eq!(read(&m, flat, &[11, 0, 5]), Some(vec![11.0, 0.0, 5.0]));

    let cube = m.register_host(&data, &[3, 2, 2], Hint::Evictable).unwrap();
    assert_eq!(
        read(&m, cube, &[2, 1]),
        Some(vec![8.0, 9.0, 10.0, 11.0, 4.0, 5.0, 6.0, 7.0])
    );
}

/// The arena packs blocks without padding, so a table registered after a
/// single byte does not start where its element type would need it.
#[test]
fn a_block_that_is_not_aligned_for_its_type_is_read() {
    let mut m = Manager::new(Config {
        host_alloc: HostAlloc::Eager,
        host_limit_bytes: 1 + BYTES,
        ..Config::new(BYTES, Policy::EvictLru)
    });
    let byte = m.register_host(&[200u8], &[1], Hint::Evictable).unwrap();
    let a = from_host(&mut m);
    assert_eq!(read(&m, a, &[4, 2]), Some(expected(&[4, 2])));
    assert_eq!(m.host_rows::<u8>(byte, &[0]).unwrap(), Some(vec![200]));
}

#[test]
fn every_error_is_reported_wherever_the_tensor_is() {
    let mut m = manager();
    let on_host = from_host(&mut m);
    let no_copy = m
        .register(filled(1.0, &[ROWS, WIDTH]), Hint::Evictable)
        .unwrap();
    assert_eq!(read(&m, no_copy, &[0]), None);

    for id in [on_host, no_copy] {
        assert_invalid(m.host_rows::<f32>(id, &[0, ROWS]), "row 5");
        assert_invalid(m.host_rows::<f32>(id, &[usize::MAX]), "out of range");
        let wrong = m.host_rows::<i32>(id, &[0]);
        assert!(
            matches!(wrong, Err(TierError::WrongDType { .. })),
            "{wrong:?}"
        );
    }

    let scalar = m.register_host(&[1.0f32], &[], Hint::Evictable).unwrap();
    assert_invalid(m.host_rows::<f32>(scalar, &[0]), "rank 0");
    assert_invalid(m.host_rows::<f32>(scalar, &[]), "rank 0");

    m.unregister::<f32>(on_host).unwrap();
    let gone = m.host_rows::<f32>(on_host, &[0]);
    assert!(
        matches!(gone, Err(TierError::UnknownTensor(id)) if id == on_host),
        "{gone:?}"
    );
}

#[test]
fn reading_changes_nothing() {
    let mut m = Manager::new(Config::new(2 * BYTES, Policy::EvictLru));
    let spilled = from_host(&mut m);
    let resident = from_host(&mut m);
    m.ensure_resident(&[resident]).unwrap();
    let device = m
        .register(filled(1.0, &[ROWS, WIDTH]), Hint::Evictable)
        .unwrap();
    m.expect_accesses(&[spilled, device]).unwrap();

    // The snapshot holds each tensor's residency and last use.
    let state = |m: &Manager| {
        format!(
            "{:?} {:?} {} {}",
            m.stats(),
            m.snapshot(),
            m.trace().events().len(),
            m.expected_accesses()
        )
    };
    let before = state(&m);
    assert!(read(&m, spilled, &[1]).is_some());
    assert!(read(&m, resident, &[1]).is_some());
    assert!(read(&m, device, &[1]).is_none());
    assert!(m.host_rows::<f32>(spilled, &[ROWS]).is_err());
    assert_eq!(state(&m), before);
}
