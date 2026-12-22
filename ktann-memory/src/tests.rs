use super::*;

#[tokio::test]
async fn old_writers_expire_without_expiring_read_snapshots_and_history_is_reclaimed() {
    let backend = MemoryBackend::new();
    let key = Bytes::from_static(b"retained");
    let mut initial = backend.begin_write().await.unwrap();
    initial
        .put(key.clone(), Bytes::from_static(b"old"))
        .await
        .unwrap();
    initial.commit().await.unwrap();
    let mut snapshot = backend.begin_read().await.unwrap();
    let mut old = backend.begin_write().await.unwrap();
    old.get_for_update(key.clone()).await.unwrap();

    // Keep a writer open while actual commits exceed the conflict byte window.
    for _ in 0..10 {
        let mut write = backend.begin_write().await.unwrap();
        for n in 0..100_u16 {
            let mut deleted_key = vec![0; 9_000];
            deleted_key[..2].copy_from_slice(&n.to_be_bytes());
            write.delete(Bytes::from(deleted_key)).await.unwrap();
        }
        write.commit().await.unwrap();
    }
    assert_eq!(
        old.commit().await.unwrap_err().kind(),
        ErrorKind::RetryableAbort
    );
    assert_eq!(
        snapshot.get(key).await.unwrap(),
        Some(Bytes::from_static(b"old"))
    );
    assert!(backend.lock().unwrap().conflicts.is_idle());
}

#[tokio::test]
async fn dropped_and_rolled_back_writers_release_conflict_history() {
    let backend = MemoryBackend::new();
    let first = backend.begin_write().await.unwrap();
    let second = backend.begin_write().await.unwrap();
    let mut committed = backend.begin_write().await.unwrap();
    committed
        .delete(Bytes::from_static(b"absent"))
        .await
        .unwrap();
    committed.commit().await.unwrap();
    drop(first);
    assert!(!backend.lock().unwrap().conflicts.is_idle());
    second.rollback().await;
    assert!(backend.lock().unwrap().conflicts.is_idle());
}

#[test]
fn clear_range_preserves_exclusive_end_and_removes_inclusive_start() {
    let mut map: OrdMap<Bytes, Bytes> = [
        (Bytes::from_static(b"a"), Bytes::from_static(b"1")),
        (Bytes::from_static(b"b"), Bytes::from_static(b"2")),
        (Bytes::from_static(b"c"), Bytes::from_static(b"3")),
        (Bytes::from_static(b"d"), Bytes::from_static(b"4")),
        (Bytes::from_static(b"e"), Bytes::from_static(b"5")),
    ]
    .into_iter()
    .collect();

    clear_range_from_map(&mut map, &KeyRange::new(b"b".to_vec(), b"d".to_vec()));
    let remaining: Vec<(&[u8], &[u8])> =
        map.iter().map(|(k, v)| (k.as_ref(), v.as_ref())).collect();
    assert_eq!(
        remaining,
        vec![
            (&b"a"[..], &b"1"[..]),
            (&b"d"[..], &b"4"[..]),
            (&b"e"[..], &b"5"[..]),
        ]
    );

    // Clearing a range matching no keys leaves all keys intact.
    clear_range_from_map(&mut map, &KeyRange::new(b"b".to_vec(), b"d".to_vec()));
    assert_eq!(map.len(), 3);

    // Clearing a single exact key [d, d\0) removes `d` and keeps `e`.
    clear_range_from_map(&mut map, &KeyRange::new(b"d".to_vec(), b"d\0".to_vec()));
    let remaining: Vec<(&[u8], &[u8])> =
        map.iter().map(|(k, v)| (k.as_ref(), v.as_ref())).collect();
    assert_eq!(
        remaining,
        vec![(&b"a"[..], &b"1"[..]), (&b"e"[..], &b"5"[..])]
    );
}

#[test]
fn clear_range_matches_an_ordered_model_and_leaves_snapshots_intact() {
    // Enough entries for a multi-level tree. Only even keys are present, so
    // bounds land both on and between keys.
    let key = |n: u16| Bytes::copy_from_slice(&n.to_be_bytes());
    let full: BTreeMap<Bytes, Bytes> = (0..10_000).step_by(2).map(|n| (key(n), key(n))).collect();
    let mut seed = 0x9E37_79B9_7F4A_7C15_u64;
    let mut bound = |limit: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % limit) as u16
    };
    for case in 0..8 {
        let mut model = full.clone();
        let mut map: OrdMap<Bytes, Bytes> = full.clone().into_iter().collect();
        for round in 0..24 {
            let start = bound(10_000);
            // Alternate short ranges with arbitrary, possibly inverted, ones.
            let end = if round % 4 == 0 {
                bound(10_000)
            } else {
                start + bound(200)
            };
            let range = KeyRange::new(key(start).to_vec(), key(end).to_vec());
            let snapshot = map.clone();
            clear_range_from_map(&mut map, &range);
            assert!(
                snapshot.iter().eq(model.iter()),
                "case {case} round {round}: clearing {start}..{end} changed a snapshot"
            );
            model.retain(|key, _| !range.contains(key));
            assert!(
                map.iter().eq(model.iter()),
                "case {case} round {round}: clearing {start}..{end} left wrong entries"
            );
            assert_eq!(map.len(), model.len());
        }
        // Clearing everything left leaves an empty, reusable map.
        clear_range_from_map(&mut map, &KeyRange::new(Vec::new(), vec![0xff; 3]));
        assert!(map.is_empty() && map.iter().next().is_none());
        map.insert(key(1), key(1));
        assert_eq!(map.get(&key(1)), Some(&key(1)));
    }
}
