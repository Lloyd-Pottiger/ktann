//! Recursive predicate DSL parser for `kddt` `where=` arguments.
//!
//! Grammar (no spaces):
//! - `and(expr,expr,...)` (empty `and()` allowed)
//! - `or(expr,expr,...)`  (empty `or()` allowed)
//! - `not(expr)`
//! - `<field>:isnull`
//! - `<field>:notnull`
//! - `<field>:in:<v1>|<v2>|...` (empty `<field>:in:` for empty `In([])`)
//! - `<field>:eq|ne|lt|le|gt|ge:<val>`

use ktann::api::{CompareOp, DataType, FieldId, FieldSchema, Predicate, Value};

/// Parses one `where=` expression against `schema`.
pub fn parse_expr(raw: &str, schema: &[FieldSchema], line: usize) -> Predicate {
    let mut parser = Parser {
        input: raw.as_bytes(),
        pos: 0,
        schema,
        line,
    };
    let pred = parser.parse_predicate();
    assert_eq!(
        parser.pos,
        parser.input.len(),
        "line {line}: unexpected trailing text `{}` in predicate `{raw}`",
        &raw[parser.pos..]
    );
    pred
}

/// Parses a scalar value for `data_type` (`null` yields `Value::Null`).
pub fn parse_typed(data_type: DataType, raw: &str, line: usize) -> Value {
    if raw == "null" {
        return Value::Null;
    }
    match data_type {
        DataType::I64 => Value::I64(
            raw.parse()
                .unwrap_or_else(|_| panic!("line {line}: invalid i64 `{raw}`")),
        ),
        DataType::F64 => Value::f64(
            raw.parse()
                .unwrap_or_else(|_| panic!("line {line}: invalid f64 `{raw}`")),
        )
        .unwrap_or_else(|_| panic!("line {line}: non-finite f64 `{raw}`")),
        DataType::Bool => Value::Bool(match raw {
            "true" => true,
            "false" => false,
            _ => panic!("line {line}: invalid bool `{raw}`"),
        }),
        DataType::String => {
            Value::string(raw).unwrap_or_else(|_| panic!("line {line}: invalid string `{raw}`"))
        }
        _ => unreachable!("supported field types"),
    }
}

struct Parser<'a> {
    input: &'a [u8],
    pos: usize,
    schema: &'a [FieldSchema],
    line: usize,
}

impl<'a> Parser<'a> {
    fn rest(&self) -> &'a str {
        std::str::from_utf8(&self.input[self.pos..]).expect("utf-8 predicate")
    }

    fn eat(&mut self, prefix: &str) -> bool {
        if self.rest().starts_with(prefix) {
            self.pos += prefix.len();
            true
        } else {
            false
        }
    }

    fn parse_predicate(&mut self) -> Predicate {
        if self.eat("and(") {
            Predicate::And(self.parse_list())
        } else if self.eat("or(") {
            Predicate::Or(self.parse_list())
        } else if self.eat("not(") {
            let inner = self.parse_predicate();
            assert!(
                self.eat(")"),
                "line {}: expected `)` closing `not(` at `{}`",
                self.line,
                self.rest()
            );
            Predicate::Not(Box::new(inner))
        } else {
            self.parse_atom()
        }
    }

    fn parse_list(&mut self) -> Vec<Predicate> {
        let mut items = Vec::new();
        if self.eat(")") {
            return items;
        }
        loop {
            items.push(self.parse_predicate());
            if self.eat(",") {
                continue;
            }
            assert!(
                self.eat(")"),
                "line {}: expected `,` or `)` at `{}`",
                self.line,
                self.rest()
            );
            return items;
        }
    }

    fn parse_atom(&mut self) -> Predicate {
        let start = self.pos;
        while self.pos < self.input.len() && !matches!(self.input[self.pos], b',' | b')') {
            self.pos += 1;
        }
        let atom = std::str::from_utf8(&self.input[start..self.pos]).expect("utf-8 atom");
        let mut parts = atom.splitn(3, ':');
        let field_idx: u16 = parts
            .next()
            .expect("field index")
            .parse()
            .unwrap_or_else(|_| panic!("line {}: invalid field index in `{atom}`", self.line));
        let op = parts
            .next()
            .unwrap_or_else(|| panic!("line {}: missing operator in `{atom}`", self.line));
        let field = FieldId(field_idx);
        let data_type = self
            .schema
            .get(usize::from(field_idx))
            .unwrap_or_else(|| panic!("line {}: field {field_idx} out of range", self.line))
            .data_type();
        match op {
            "isnull" => {
                assert!(
                    parts.next().is_none(),
                    "line {}: `isnull` takes no value in `{atom}`",
                    self.line
                );
                Predicate::IsNull(field)
            }
            "notnull" => {
                assert!(
                    parts.next().is_none(),
                    "line {}: `notnull` takes no value in `{atom}`",
                    self.line
                );
                Predicate::IsNotNull(field)
            }
            "in" => {
                let raw_values = parts.next().unwrap_or_else(|| {
                    panic!("line {}: `in` requires value list in `{atom}`", self.line)
                });
                let values = if raw_values.is_empty() {
                    Vec::new()
                } else {
                    raw_values
                        .split('|')
                        .map(|v| parse_typed(data_type, v, self.line))
                        .collect()
                };
                Predicate::In { field, values }
            }
            _ => {
                let raw_value = parts.next().unwrap_or_else(|| {
                    panic!("line {}: `{op}` requires value in `{atom}`", self.line)
                });
                let compare_op = match op {
                    "eq" => CompareOp::Eq,
                    "ne" => CompareOp::NotEq,
                    "lt" => CompareOp::Lt,
                    "le" => CompareOp::LessOrEqual,
                    "gt" => CompareOp::Gt,
                    "ge" => CompareOp::GreaterOrEqual,
                    other => panic!("line {}: unknown operator `{other}` in `{atom}`", self.line),
                };
                Predicate::Compare {
                    field,
                    op: compare_op,
                    value: parse_typed(data_type, raw_value, self.line),
                }
            }
        }
    }
}
