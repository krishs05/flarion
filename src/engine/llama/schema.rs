//! Bounds JSON schemas before llama.cpp turns them into a grammar. Its
//! converter follows references recursively and without a limit, so a hostile
//! schema would overflow the stack and take the whole server down.

use std::collections::HashSet;

use serde_json::Value;

/// Limit for the nesting a schema reaches once its references are followed.
const MAX_DEPTH: usize = 2000;

pub(super) fn check(schema: &Value) -> Result<(), &'static str> {
    // The converter visits each distinct reference once, nested in the worst
    // case, so the sum of all depths bounds its recursion.
    let mut total = depth(schema);
    let mut seen = HashSet::new();
    let mut targets = Vec::new();
    let mut open = vec![schema];
    while let Some(value) = open.pop() {
        if let Some(reference) = reference(value)
            && seen.insert(reference)
            && let Some(target) = resolve(schema, reference)
        {
            targets.push(target);
            total += depth(target);
            if total > MAX_DEPTH {
                return Err("schema references are nested too deeply");
            }
        }
        match value {
            Value::Object(map) => open.extend(map.values()),
            Value::Array(items) => open.extend(items),
            _ => {}
        }
    }

    // A reference that leads only to references must end somewhere.
    for mut target in targets {
        let mut hops = 0;
        while let Some(next) = reference(target).and_then(|r| resolve(schema, r)) {
            target = next;
            hops += 1;
            if hops > MAX_DEPTH {
                return Err("a schema reference refers to itself");
            }
        }
    }
    Ok(())
}

fn reference(value: &Value) -> Option<&str> {
    value.get("$ref")?.as_str()
}

fn depth(value: &Value) -> usize {
    let deepest = match value {
        Value::Object(map) => map.values().map(depth).max(),
        Value::Array(items) => items.iter().map(depth).max(),
        _ => None,
    };
    1 + deepest.unwrap_or(0)
}

/// Resolve like llama.cpp does, including its lenient array indexes
/// (`std::stoull`). `None` where it reports an error itself.
fn resolve<'a>(root: &'a Value, reference: &str) -> Option<&'a Value> {
    reference
        .strip_prefix("#/")?
        .split('/')
        .try_fold(root, |at, key| match at {
            Value::Object(map) => map.get(key),
            Value::Array(items) => {
                let key = key.trim_start();
                let key = key.strip_prefix(['+', '-']).unwrap_or(key);
                let digits = key.bytes().take_while(u8::is_ascii_digit).count();
                items.get(key[..digits].parse::<usize>().ok()?)
            }
            _ => None,
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn accepts_ordinary_and_recursive_schemas() {
        for schema in [
            json!({"type": "object", "properties": {"a": {"type": "string"}}}),
            json!({"$ref": "#/$defs/a", "$defs": {"a": {"$ref": "#/$defs/b"}, "b": {"type": "string"}}}),
            // A tree: the cycle passes through a property.
            json!({"$ref": "#/$defs/n", "$defs": {"n": {"type": "object", "properties": {
                "next": {"anyOf": [{"$ref": "#/$defs/n"}, {"type": "null"}]}}}}}),
            json!({"enum": [{"$ref": "not a reference"}]}),
        ] {
            assert_eq!(check(&schema), Ok(()), "{schema}");
        }
    }

    #[test]
    fn refuses_references_that_only_lead_to_each_other() {
        for schema in [
            json!({"allOf": [{"$ref": "#/$defs/a"}], "$defs": {"a": {"$ref": "#/$defs/a"}}}),
            json!({"$defs": {"a": {"$ref": "#/$defs/b"}, "b": {"$ref": "#/$defs/a"}}}),
            json!({"allOf": [{"$ref": "#/allOf/0x"}]}),
        ] {
            assert!(check(&schema).is_err(), "{schema}");
        }
    }

    #[test]
    fn refuses_long_reference_chains() {
        let defs: serde_json::Map<_, _> = (0..5000)
            .map(|i| {
                (
                    format!("d{i}"),
                    json!({"$ref": format!("#/$defs/d{}", i + 1)}),
                )
            })
            .collect();
        assert!(check(&json!({"$ref": "#/$defs/d0", "$defs": defs})).is_err());
    }
}
