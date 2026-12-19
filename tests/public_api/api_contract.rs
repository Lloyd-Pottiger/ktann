//! Backend-neutral public API contract tests.

use std::error::Error as _;
use std::io;
use std::sync::Arc;

use bytes::Bytes;
use ktann::api::{
    CompareOp, DataType, Error, ErrorKind, FieldId, FieldSchema, IndexConfig, IndexName, Metric,
    Mutation, PartitionKey, PayloadProjection, Predicate, Record, RuntimeConfig, SearchBudgets,
    SearchOptions, SearchRequest, TreeId, Value, VerifyMode, VerifyOptions, VerifyShardRange,
    VerifyShardSummary, validate_mutations,
};

fn assert_invalid<T>(result: ktann::api::Result<T>) {
    match result {
        Ok(_) => panic!("expected InvalidArgument"),
        Err(error) => assert_eq!(error.kind(), ErrorKind::InvalidArgument),
    }
}

#[test]
fn runtime_cache_defaults_to_physical_memory_fraction() -> ktann::api::Result<()> {
    let mut system = sysinfo::System::new();
    system.refresh_memory_specifics(sysinfo::MemoryRefreshKind::nothing().with_ram());
    let config = RuntimeConfig::default();
    assert_eq!(
        config.partition_cache_bytes(),
        (system.total_memory() / 4).min(usize::MAX as u64),
    );

    for bytes in [0, 4096] {
        let overridden = config.clone().with_partition_cache_bytes(bytes)?;
        assert_eq!(overridden.partition_cache_bytes(), bytes);
    }
    Ok(())
}

#[test]
fn immutable_configuration_enforces_schema_contract() -> ktann::api::Result<()> {
    assert_invalid(IndexConfig::new(0, Metric::L2));
    assert_invalid(IndexConfig::new(16_385, Metric::L2));

    let duplicate_fields = vec![
        FieldSchema::new("tag", DataType::String)?,
        FieldSchema::new("tag", DataType::String)?,
    ];
    assert_invalid(IndexConfig::new(4, Metric::L2)?.with_fields(duplicate_fields));

    let nullable_tree_key = FieldSchema::new("tenant", DataType::I64)?.nullable();
    let config = IndexConfig::new(4, Metric::L2)?
        .with_fields(vec![nullable_tree_key])?
        .with_tree_key_fields(vec![FieldId(0)])?;
    assert_invalid(config.validate());

    let field = FieldSchema::new("tenant", DataType::I64)?;
    let config = IndexConfig::new(4, Metric::L2)?.with_fields(vec![field])?;
    assert_invalid(
        config
            .clone()
            .with_tree_key_fields(vec![FieldId(0), FieldId(0)]),
    );
    assert_invalid(config.with_leaf_partition_entries(65_536, 65_536));

    let tree_keys_first = IndexConfig::new(4, Metric::L2)?
        .with_tree_key_fields(vec![FieldId(0)])?
        .with_fields(vec![FieldSchema::new("tenant", DataType::I64)?])?;
    tree_keys_first.validate()?;

    let non_tree_key_fields = IndexConfig::new(4, Metric::L2)?
        .with_fields(vec![
            FieldSchema::new("tenant", DataType::I64)?,
            FieldSchema::new("score", DataType::I64)?,
            FieldSchema::new("note", DataType::String)?,
        ])?
        .with_tree_key_fields(vec![FieldId(0)])?;
    non_tree_key_fields.validate()?;
    Ok(())
}

#[test]
fn records_validate_finite_vectors_and_typed_fields() -> ktann::api::Result<()> {
    assert_invalid(Record::new(
        Bytes::from_static(b"id"),
        Arc::from([f32::NAN]),
        Vec::<Value>::new(),
    ));

    let schema = vec![FieldSchema::new("score", DataType::F64)?];
    let mut record = Record::new(
        Bytes::from_static(b"id"),
        Arc::from([1.0_f32, 2.0]),
        vec![Value::F64(-0.0)],
    )?;
    record.validate(2, &schema)?;
    let Value::F64(score) = record.fields()[0] else {
        panic!("validated field has the declared type");
    };
    assert_eq!(score.to_bits(), 0.0_f64.to_bits());

    let mut wrong_type = Record::new(
        Bytes::from_static(b"other"),
        Arc::from([1.0_f32, 2.0]),
        vec![Value::Bool(true)],
    )?;
    assert_invalid(wrong_type.validate(2, &schema));
    Ok(())
}

#[test]
fn mutation_batches_reject_duplicate_ids_with_position() -> ktann::api::Result<()> {
    let first = Record::new(
        Bytes::from_static(b"same"),
        Arc::from([1.0_f32]),
        Vec::<Value>::new(),
    )?;
    let mut mutations = vec![
        Mutation::Insert(first),
        Mutation::Delete(Bytes::from_static(b"same")),
    ];
    let error = validate_mutations(&mut mutations, 1, &[]).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    assert_eq!(error.position(), Some(1));
    Ok(())
}

#[test]
fn empty_in_validates_field_references() -> ktann::api::Result<()> {
    let fields = vec![FieldSchema::new("score", DataType::I64)?];
    for schema in [&[][..], fields.as_slice()] {
        let invalid = Predicate::In {
            field: FieldId(u16::try_from(schema.len()).unwrap()),
            values: vec![],
        };
        for predicate in [
            invalid.clone(),
            Predicate::And(vec![invalid.clone()]),
            Predicate::Or(vec![invalid.clone()]),
            Predicate::Not(Box::new(invalid)),
        ] {
            assert_invalid(predicate.validate(schema));
        }
    }
    Predicate::In {
        field: FieldId(0),
        values: vec![],
    }
    .validate(&fields)?;
    Ok(())
}

#[test]
fn predicates_enforce_shape_and_types() -> ktann::api::Result<()> {
    let fields = vec![
        FieldSchema::new("published", DataType::Bool)?,
        FieldSchema::new("score", DataType::F64)?,
        FieldSchema::new("name", DataType::String)?,
    ];
    let compare_null = Predicate::Compare {
        field: FieldId(0),
        op: CompareOp::Eq,
        value: Value::Null,
    };
    assert_invalid(compare_null.validate(&fields));

    let wrong_type = Predicate::In {
        field: FieldId(0),
        values: vec![Value::I64(1)],
    };
    assert_invalid(wrong_type.validate(&fields));

    let null_in_list = Predicate::In {
        field: FieldId(0),
        values: vec![Value::Bool(true), Value::Null],
    };
    assert_invalid(null_in_list.validate(&fields));

    let unknown_field = Predicate::IsNull(FieldId(3));
    assert_invalid(unknown_field.validate(&fields));

    let non_finite = Predicate::Compare {
        field: FieldId(1),
        op: CompareOp::Eq,
        value: Value::F64(f64::INFINITY),
    };
    assert_invalid(non_finite.validate(&fields));

    let oversized_string = Predicate::Compare {
        field: FieldId(2),
        op: CompareOp::Eq,
        value: Value::String("x".repeat(1_025)),
    };
    assert_invalid(oversized_string.validate(&fields));

    let maximum_in = Predicate::In {
        field: FieldId(0),
        values: vec![Value::Bool(false); 1_024],
    };
    maximum_in.validate(&fields)?;
    let oversized_in = Predicate::In {
        field: FieldId(0),
        values: vec![Value::Bool(false); 1_025],
    };
    assert_invalid(oversized_in.validate(&fields));

    let maximum_nodes = Predicate::And(vec![Predicate::IsNull(FieldId(0)); 1_023]);
    maximum_nodes.validate(&fields)?;
    let oversized_nodes = Predicate::And(vec![Predicate::IsNull(FieldId(0)); 1_024]);
    assert_invalid(oversized_nodes.validate(&fields));

    let mut maximum_depth = Predicate::And(vec![]);
    for _ in 0..63 {
        maximum_depth = Predicate::Not(Box::new(maximum_depth));
    }
    maximum_depth.validate(&fields)?;
    let mut too_deep = Predicate::And(vec![]);
    for _ in 0..64 {
        too_deep = Predicate::Not(Box::new(too_deep));
    }
    assert_invalid(too_deep.validate(&fields));

    let negative_zero = Predicate::Compare {
        field: FieldId(1),
        op: CompareOp::Eq,
        value: Value::F64(-0.0),
    };
    negative_zero.validate(&fields)?;
    let Value::F64(canonical_zero) = Value::f64(-0.0)? else {
        panic!("Value::f64 returns F64");
    };
    assert_eq!(canonical_zero.to_bits(), 0.0_f64.to_bits());
    Ok(())
}

#[test]
fn search_rejects_invalid_k_dimension_and_budgets() -> ktann::api::Result<()> {
    assert_invalid(SearchRequest::new([1.0_f32], 0));
    assert_invalid(SearchRequest::new([f32::INFINITY], 1));
    assert_invalid(SearchOptions::default().with_visited_partitions(16_385));
    assert_invalid(SearchOptions::default().with_leaf_beam_size(0));
    assert_invalid(SearchOptions::default().with_leaf_beam_size(16_385));
    assert_eq!(
        SearchOptions::default()
            .with_leaf_beam_size(8)?
            .leaf_beam_size(),
        Some(8)
    );
    assert_eq!(SearchOptions::default().leaf_beam_size(), None);

    let config = IndexConfig::new(2, Metric::L2)?;

    let custom_budgets = SearchBudgets::new(512, 64)?;
    assert_eq!(custom_budgets.scanned_tree_keys(), 512);
    assert_eq!(custom_budgets.visited_partitions(), 64);
    assert_eq!(SearchBudgets::default().scanned_tree_keys(), 4_096);
    assert_eq!(SearchBudgets::default().visited_partitions(), 4_096);
    assert_invalid(SearchBudgets::new(0, 64));
    assert_invalid(SearchBudgets::new(512, 0));
    let request = SearchRequest::new([1.0_f32, 2.0], 10)?;
    assert_eq!(request.validate(&config, custom_budgets)?, custom_budgets);
    for k in [1, 10, 51, 52, 100, 101, 65_536] {
        let request = SearchRequest::new([1.0_f32, 2.0], k)?;
        assert_eq!(
            request.validate(&config, SearchBudgets::default())?,
            SearchBudgets::default()
        );
    }

    assert_eq!(
        SearchOptions::default().resolve(custom_budgets),
        custom_budgets
    );

    let wrong_dimension = SearchRequest::new([1.0_f32], 1)?;
    assert_invalid(wrong_dimension.validate(&config, SearchBudgets::default()));
    Ok(())
}

#[test]
fn runtime_and_verify_limits_fail_closed() {
    assert_eq!(RuntimeConfig::default().write_beam_size(), 4);
    assert_eq!(RuntimeConfig::default().default_leaf_beam_size(), 196);
    assert_invalid(RuntimeConfig::default().with_default_leaf_beam_size(0));
    assert_invalid(RuntimeConfig::default().with_default_leaf_beam_size(16_385));
    assert_eq!(
        RuntimeConfig::default()
            .with_default_leaf_beam_size(64)
            .expect("valid default leaf beam")
            .default_leaf_beam_size(),
        64
    );
    assert_eq!(
        RuntimeConfig::default()
            .with_default_search_budgets(SearchBudgets::new(128, 32).expect("budgets"))
            .default_search_budgets(),
        SearchBudgets::new(128, 32).expect("budgets")
    );
    assert_eq!(
        RuntimeConfig::default()
            .with_recovery_probe_interval(std::time::Duration::ZERO)
            .recovery_probe_base_interval(),
        std::time::Duration::ZERO,
    );
    assert_eq!(
        RuntimeConfig::default()
            .with_recovery_probe_interval(std::time::Duration::ZERO)
            .recovery_probe_interval(2),
        std::time::Duration::ZERO,
    );
    assert_eq!(
        RuntimeConfig::default().recovery_probe_interval(1),
        std::time::Duration::from_millis(500),
    );
    let override_probe = std::time::Duration::from_millis(17);
    assert_eq!(
        RuntimeConfig::default()
            .with_recovery_probe_interval(override_probe)
            .recovery_probe_interval(1),
        override_probe,
    );
    assert_invalid(RuntimeConfig::default().with_write_beam_size(0));
    assert_invalid(RuntimeConfig::default().with_write_beam_size(16_385));
    assert_eq!(
        RuntimeConfig::default()
            .with_write_beam_size(8)
            .expect("positive write beam")
            .write_beam_size(),
        8
    );
    assert_invalid(RuntimeConfig::default().with_foreground_operation_limit(0));
    assert_invalid(RuntimeConfig::default().with_foreground_operation_limit(65_537));
    assert_eq!(
        RuntimeConfig::default()
            .with_foreground_operation_limit(7)
            .expect("positive foreground limit")
            .foreground_operation_limit(),
        7
    );
    assert_invalid(RuntimeConfig::default().with_maintenance(2, 1));
    assert_invalid(RuntimeConfig::default().with_maintenance(1, 0));
    // Zero workers disables background maintenance scheduling and permits a
    // zero queue capacity.
    let disabled = RuntimeConfig::default()
        .with_maintenance(0, 0)
        .expect("zero workers allows zero queue capacity");
    assert_eq!(disabled.maintenance_workers(), 0);
    assert_eq!(disabled.fixup_queue_capacity(), 0);
    assert_eq!(
        RuntimeConfig::default()
            .with_maintenance(0, 1_024)
            .expect("zero workers disables background maintenance")
            .maintenance_workers(),
        0
    );
    let read_only = RuntimeConfig::read_only();
    assert_eq!(read_only.maintenance_workers(), 0);
    assert_eq!(read_only.fixup_queue_capacity(), 0);
    assert_eq!(read_only.background_hint_sweep(), None);
    assert_invalid(
        RuntimeConfig::default().with_background_hint_sweep(Some(std::time::Duration::ZERO)),
    );
    assert_eq!(
        RuntimeConfig::default()
            .with_background_hint_sweep(None)
            .expect("none disables periodic sweep")
            .background_hint_sweep(),
        None
    );
    assert_eq!(
        RuntimeConfig::default()
            .with_background_hint_sweep(Some(std::time::Duration::from_secs(5)))
            .expect("positive sweep interval")
            .background_hint_sweep(),
        Some(std::time::Duration::from_secs(5))
    );
    assert_invalid(RuntimeConfig::default().with_attempts(0, 8));
    assert_invalid(RuntimeConfig::default().with_attempts(8, 0));
    assert_invalid(RuntimeConfig::default().with_attempts(257, 8));
    assert_invalid(RuntimeConfig::default().with_attempts(8, 257));
    let attempts = RuntimeConfig::default()
        .with_attempts(1, 256)
        .expect("attempt bounds accept 1..=256");
    assert_eq!(attempts.fixup_attempts(), 1);
    assert_eq!(attempts.foreground_attempts(), 256);
    assert_invalid(VerifyOptions::default().with_issue_limit(10_001));
    assert_invalid(VerifyOptions::default().with_object_limit(0));
    assert_eq!(
        VerifyOptions::default()
            .with_object_limit(u64::MAX)
            .expect("unbounded positive object limit")
            .object_limit(),
        u64::MAX
    );
    assert_eq!(VerifyOptions::default().mode(), VerifyMode::SingleSnapshot);
    assert_eq!(
        VerifyOptions::default()
            .with_mode(VerifyMode::Quiescent)
            .mode(),
        VerifyMode::Quiescent
    );
    assert_invalid(VerifyOptions::default().with_memory_limit_bytes(1_073_741_825));
}

#[test]
fn errors_preserve_sources_without_rendering_them() {
    let secret = "sensitive-record-id";
    let error = Error::with_source(
        ErrorKind::Backend,
        io::Error::other(format!("backend failed for {secret}")),
    );
    assert!(error.source().is_some());
    assert!(!error.to_string().contains(secret));
    assert!(!format!("{error:?}").contains(secret));
}

#[test]
fn sensitive_public_values_have_redacted_debug() -> ktann::api::Result<()> {
    let index_name = IndexName::new("secret-index")?;
    assert!(!format!("{index_name:?}").contains(index_name.as_str()));

    let record = Record::new(
        Bytes::from_static(b"secret-id"),
        Arc::from([42.0_f32]),
        vec![Value::String("secret-field".into())],
    )?
    .with_payload(Bytes::from_static(b"secret-payload"))?;
    let debug = format!("{record:?}");
    for secret in ["secret-id", "42", "secret-field", "secret-payload"] {
        assert!(!debug.contains(secret));
    }
    assert!(!format!("{:?}", Value::String("secret-field".into())).contains("secret-field"));
    assert!(
        !format!(
            "{:?}",
            Predicate::In {
                field: FieldId(0),
                values: vec![Value::String("secret-field".into())],
            }
        )
        .contains("secret-field")
    );
    assert!(
        !format!(
            "{:?}",
            PayloadProjection::Present(Bytes::from_static(b"secret-payload"))
        )
        .contains("secret-payload")
    );
    let shard_range = VerifyShardRange::Records {
        start: Some(Bytes::from_static(b"secret-start")),
        end: Some(Bytes::from_static(b"secret-end")),
    };
    let range_debug = format!("{shard_range:?}");
    assert!(!range_debug.contains("secret-start"));
    assert!(!range_debug.contains("secret-end"));
    Ok(())
}

#[test]
fn owned_public_values_are_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}

    assert_send_sync::<Record>();
    assert_send_sync::<SearchRequest>();
    assert_send_sync::<RuntimeConfig>();
    assert_send_sync::<TreeId>();
    assert_send_sync::<PartitionKey>();
    assert_send_sync::<VerifyMode>();
    assert_send_sync::<VerifyOptions>();
    assert_send_sync::<VerifyShardRange>();
    assert_send_sync::<VerifyShardSummary>();
    assert_send_sync::<Error>();
}

#[test]
fn independent_partition_capacity_bounds_and_recovery_probe_interval() {
    let config = IndexConfig::new(2, Metric::L2).unwrap();
    assert_eq!(
        (
            config.min_leaf_partition_entries(),
            config.max_leaf_partition_entries()
        ),
        (64, 512)
    );
    assert_eq!(
        (
            config.min_internal_partition_entries(),
            config.max_internal_partition_entries()
        ),
        (64, 4_096)
    );
    for (minimum, maximum) in [(0, 2), (2, 3), (1, 65_537), (u32::MAX, u32::MAX)] {
        assert_invalid(config.clone().with_leaf_partition_entries(minimum, maximum));
        assert_invalid(
            config
                .clone()
                .with_internal_partition_entries(minimum, maximum),
        );
    }
    for (minimum, maximum) in [(1, 2), (512, 65_536)] {
        let changed = config
            .clone()
            .with_leaf_partition_entries(minimum, maximum)
            .unwrap();
        assert_eq!(changed.max_internal_partition_entries(), 4_096);
        changed
            .with_internal_partition_entries(minimum.min(128), maximum.min(16_384))
            .unwrap()
            .validate()
            .unwrap();
    }
    // Schema-aware atomic merge transaction bounds reject oversized minimums
    // (<= 4 MiB physical, <= 8 MiB affected, <= 10,000 mutations).
    assert_invalid(config.clone().with_leaf_partition_entries(32_768, 65_536));
    // Max dimension (16,384) with max min_internal (128) fits inside the 4 MiB
    // physical / 8 MiB affected atomic merge ceilings (~2.18 MiB physical).
    IndexConfig::new(16_384, Metric::L2)
        .unwrap()
        .with_internal_partition_entries(128, 16_384)
        .unwrap()
        .validate()
        .unwrap();
    // Defaults (64/64) fit inside the 4 MiB atomic merge cap even at max
    // dimension and 16 max-width non-Tree-Key String fields.
    let wide_fields = (0..16)
        .map(|i| FieldSchema::new(format!("s{i}"), DataType::String).unwrap())
        .collect::<Vec<_>>();
    IndexConfig::new(16_384, Metric::L2)
        .unwrap()
        .with_fields(wide_fields.clone())
        .unwrap()
        .validate()
        .unwrap();
    // Adding 16 wide String fields tightens the schema-aware leaf minimum cap,
    // both immediately in `with_leaf_partition_entries` and when `with_fields`
    // is applied afterward and checked by `validate`.
    assert_invalid(
        IndexConfig::new(768, Metric::L2)
            .unwrap()
            .with_fields(wide_fields.clone())
            .unwrap()
            .with_leaf_partition_entries(500, 1_024),
    );
    assert_invalid(
        IndexConfig::new(768, Metric::L2)
            .unwrap()
            .with_leaf_partition_entries(500, 1_024)
            .unwrap()
            .with_fields(wide_fields)
            .unwrap()
            .validate(),
    );
    let runtime = RuntimeConfig::default();
    assert_eq!(
        runtime.recovery_probe_interval(1),
        std::time::Duration::from_millis(500)
    );
    assert_eq!(
        runtime.recovery_probe_interval(2),
        std::time::Duration::from_secs(2)
    );
    let runtime = runtime.with_recovery_probe_interval(std::time::Duration::from_millis(17));
    assert_eq!(
        runtime.recovery_probe_interval(1),
        std::time::Duration::from_millis(17)
    );
    assert_eq!(
        runtime.recovery_probe_interval(3),
        std::time::Duration::from_millis(68)
    );
    assert_eq!(
        RuntimeConfig::default()
            .with_recovery_probe_interval(std::time::Duration::from_secs(20))
            .recovery_probe_interval(2),
        std::time::Duration::from_secs(30)
    );
}

#[test]
fn internal_partition_configuration_enforces_fanout_bounds() {
    for capacity in [4_096, 8_192, 16_384] {
        IndexConfig::new(768, Metric::L2)
            .unwrap()
            .with_internal_partition_entries(128, capacity)
            .unwrap()
            .validate()
            .unwrap();
    }
    assert_invalid(
        IndexConfig::new(128, Metric::L2)
            .unwrap()
            .with_internal_partition_entries(129, 16_384),
    );
    assert_invalid(
        IndexConfig::new(128, Metric::L2)
            .unwrap()
            .with_internal_partition_entries(128, 16_385),
    );
    // Leaf occupancy is independent of the internal fan-out ceiling.
    IndexConfig::new(128, Metric::L2)
        .unwrap()
        .with_leaf_partition_entries(1_024, 65_536)
        .unwrap();
}

#[test]
fn predicate_builders_match_the_explicit_ast() {
    use ktann::api::{CompareOp, FieldId, Predicate, Value};

    let (a, b) = (FieldId(0), FieldId(1));
    let compare = |field, op, value| Predicate::Compare { field, op, value };
    for (built, op) in [
        (Predicate::eq(a, Value::I64(1)), CompareOp::Eq),
        (Predicate::ne(a, Value::I64(1)), CompareOp::NotEq),
        (Predicate::lt(a, Value::I64(1)), CompareOp::Lt),
        (Predicate::le(a, Value::I64(1)), CompareOp::LessOrEqual),
        (Predicate::gt(a, Value::I64(1)), CompareOp::Gt),
        (Predicate::ge(a, Value::I64(1)), CompareOp::GreaterOrEqual),
    ] {
        assert_eq!(built, compare(a, op, Value::I64(1)));
    }
    // `and` / `or` flatten left-nested chains; `!` is SQL three-valued NOT.
    let built = Predicate::eq(a, Value::I64(1))
        .and(Predicate::is_in(b, [Value::I64(2), Value::I64(3)]))
        .and(!Predicate::is_null(b))
        .or(Predicate::is_not_null(a));
    let explicit = Predicate::Or(vec![
        Predicate::And(vec![
            compare(a, CompareOp::Eq, Value::I64(1)),
            Predicate::In {
                field: b,
                values: vec![Value::I64(2), Value::I64(3)],
            },
            Predicate::Not(Box::new(Predicate::IsNull(b))),
        ]),
        Predicate::IsNotNull(a),
    ]);
    assert_eq!(built, explicit);
}
