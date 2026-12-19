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
fn clear_range_split_preserves_exclusive_end_and_removes_inclusive_start() {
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
