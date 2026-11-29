use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use anyhow::{Context as _, Result, ensure};
use cloud_api_client::SyncedSettingsPathProvenance;
use serde::de::{Deserialize, Deserializer, Error as _, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, Number, Value};
use settings_json::{infer_json_indent_size, parse_json_with_comments, replace_value_in_json_text};

use crate::classifier::DocumentClassifier;
use crate::sync_path::SyncPath;

pub(crate) const SETTINGS_SYNC_KEY: &str = "settings_sync";
pub(crate) const ENABLED_KEY: &str = "enabled";
pub(crate) const EXCLUDE_KEY: &str = "exclude";

pub(crate) const EXCLUDE_LIST_PATH: [&str; 2] = [SETTINGS_SYNC_KEY, EXCLUDE_KEY];

/// A pattern is a JSON pointer whose `*` segments match any one key.
/// It covers the node it names and everything below it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Exclusions {
    patterns: BTreeSet<Vec<Segment>>,
}

impl Exclusions {
    pub fn from_patterns<'a>(patterns: impl IntoIterator<Item = Vec<&'a str>>) -> Self {
        Self {
            patterns: patterns
                .into_iter()
                .map(|pattern| pattern.into_iter().map(Segment::new).collect())
                .collect(),
        }
    }

    pub fn with_list(mut self, list: Option<&Value>) -> Self {
        let pointers = list.and_then(Value::as_array).into_iter().flatten();
        self.patterns
            .extend(pointers.filter_map(Value::as_str).filter_map(parse_pattern));
        self
    }

    pub fn pointers(&self) -> Vec<String> {
        self.patterns
            .iter()
            .map(|pattern| {
                SyncPath::from_segments(pattern.iter().map(|segment| match segment {
                    Segment::Any => "*",
                    Segment::Key(key) => key.as_str(),
                }))
                .to_string()
            })
            .collect()
    }
}

pub struct Node<'a> {
    classifier: &'a DocumentClassifier,
    schema: Option<&'a Value>,
    patterns: Vec<&'a [Segment]>,
    /// How many keys of the exclude list's path lead here, while they all do.
    exclude_list_depth: Option<usize>,
    /// Whether the key that leads here is one that the user chose, as the name of a profile,
    /// a language or a language server is.
    is_map_entry: bool,
}

impl<'a> Node<'a> {
    pub fn root(classifier: &'a DocumentClassifier, exclusions: &'a Exclusions) -> Self {
        Self {
            classifier,
            schema: Some(classifier.root_schema()),
            patterns: exclusions.patterns.iter().map(Vec::as_slice).collect(),
            exclude_list_depth: Some(0),
            is_map_entry: false,
        }
    }

    fn child(&self, key: &str) -> Self {
        let view = self
            .schema
            .and_then(|schema| self.classifier.container_view(schema));
        Self {
            classifier: self.classifier,
            schema: view.as_ref().and_then(|view| view.child_schema(key)),
            patterns: self
                .patterns
                .iter()
                .filter_map(|pattern| {
                    let (first, rest) = pattern.split_first()?;
                    first.matches(key).then_some(rest)
                })
                .collect(),
            exclude_list_depth: self
                .exclude_list_depth
                .filter(|depth| EXCLUDE_LIST_PATH.get(*depth) == Some(&key))
                .map(|depth| depth + 1),
            is_map_entry: view.is_some_and(|view| !view.declares(key)),
        }
    }

    fn is_exclude_list(&self) -> bool {
        self.exclude_list_depth == Some(EXCLUDE_LIST_PATH.len())
    }

    fn is_excluded(&self) -> bool {
        self.patterns.iter().any(|pattern| pattern.is_empty())
    }

    fn has_exclusions_below(&self) -> bool {
        self.patterns.iter().any(|pattern| !pattern.is_empty())
    }

    /// Whether an object here is merged key by key.
    /// An exclusion below splits an otherwise atomic object, so that its other keys still sync.
    fn is_container(&self) -> bool {
        self.has_exclusions_below() || self.is_block()
    }

    /// Whether the schema has a group of settings here, and no value of its own.
    fn is_block(&self) -> bool {
        self.schema
            .is_some_and(|schema| self.classifier.container_view(schema).is_some())
    }

    fn expects_object(&self) -> bool {
        self.schema
            .is_some_and(|schema| self.classifier.expects_object(schema))
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Conflict {
    pub path: SyncPath,
    pub local: Option<Value>,
    pub remote: Option<Value>,
    /// What the settings file held at the path, with the settings in it that are not synced,
    /// when the file loses all of it to the cloud's removal: "Use Mine" writes that back.
    /// Never shown: excluded settings are in it.
    pub local_with_excluded: Option<Value>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Change {
    pub path: SyncPath,
    pub before: Option<Value>,
    pub after: Option<Value>,
    /// Whether settings that are not synced go with the removed value.
    pub drops_excluded: bool,
}

/// Parses a JSONC document into an object, refusing duplicate keys: which of two values a
/// reader takes is not something an edit of the text can respect.
pub fn parse_document(text: &str) -> Result<Value> {
    if text.trim().is_empty() {
        return Ok(Value::Object(Map::new()));
    }
    let StrictValue(document) = parse_json_with_comments(text)?;
    ensure!(document.is_object(), "the document is not a JSON object");
    Ok(document)
}

pub fn invalid_exclusion(document: &Value) -> Option<String> {
    let list = get_in(document, &EXCLUDE_LIST_PATH).filter(|list| !list.is_null())?;
    let Some(entries) = list.as_array() else {
        return Some(format!("{SETTINGS_SYNC_KEY}.{EXCLUDE_KEY} must be a list"));
    };
    entries
        .iter()
        .find(|entry| entry.as_str().and_then(parse_pattern).is_none())
        .map(|entry| {
            format!(
                "{SETTINGS_SYNC_KEY}.{EXCLUDE_KEY} holds {entry}, which is not a JSON pointer \
                 such as \"/proxy\", or covers the exclude list itself"
            )
        })
}

/// The path of a value that is no object where sync merges key by key and the schema takes
/// only objects, if there is one. Such a value is a mistake, or the shape of another version
/// of Zed: merged, it would replace the settings there on every device, and a list in that
/// place, which an exclusion below keeps local, would read as their removal.
pub fn misplaced_value(root: &Node, document: &Value) -> Option<SyncPath> {
    fn find(node: &Node, value: &Value, path: &mut Vec<String>) -> bool {
        if node.is_excluded() || !node.is_container() || !node.expects_object() {
            return false;
        }
        match value {
            Value::Null => false,
            Value::Object(object) => object.iter().any(|(key, member)| {
                path.push(key.clone());
                let is_found = find(&node.child(key), member, path);
                if !is_found {
                    path.pop();
                }
                is_found
            }),
            _ => true,
        }
    }
    let mut path = Vec::new();
    find(root, document, &mut path).then(|| SyncPath::from_segments(path))
}

pub fn merged_exclude_list(
    base: Option<&Value>,
    local: &Value,
    remote: Option<&Value>,
) -> Option<Value> {
    let list = |document: &'_ Value| get_in(document, &EXCLUDE_LIST_PATH).cloned();
    merge_exclude_lists(
        base.and_then(list).as_ref(),
        list(local).as_ref(),
        remote.and_then(list).as_ref(),
    )
}

/// What sync sees of a document: its values without the excluded ones, which leaves no empty
/// containers, whole numbers as integers, and the exclude list as a sorted set.
pub fn view(root: &Node, document: &Value) -> Value {
    view_node(root, document).unwrap_or_else(empty_object)
}

pub fn merge(
    root: &Node,
    base: Option<&Value>,
    local: &Value,
    remote: Option<&Value>,
) -> (Value, Vec<Conflict>) {
    let mut conflicts = Vec::new();
    let merged = merge_node(
        root,
        &mut Vec::new(),
        base,
        Some(local),
        remote,
        &mut conflicts,
    );
    (merged.unwrap_or_else(empty_object), conflicts)
}

/// One side replaces the other; the exclude lists are still united, so that no side loses an
/// exclusion it relies on.
pub fn replace(winner: &Value, loser: &Value) -> Value {
    let mut replaced = winner.clone();
    let list = |view: &'_ Value| get_in(view, &EXCLUDE_LIST_PATH).cloned();
    set_in(
        &mut replaced,
        &EXCLUDE_LIST_PATH,
        merge_exclude_lists(None, list(winner).as_ref(), list(loser).as_ref()),
    );
    replaced
}

pub fn diff(root: &Node, before: &Value, after: &Value) -> Vec<Change> {
    let mut changes = Vec::new();
    diff_node(
        root,
        &mut Vec::new(),
        Some(before),
        Some(after),
        false,
        &mut changes,
    );
    changes
}

/// The changes that turn the view of `document` into `after`, as a person reads them: an
/// object that the schema reads as a whole, and that one side does not have, is one change,
/// which says when the file loses settings that are not synced with it.
pub fn changes_to_show(root: &Node, document: &Value, after: &Value) -> Vec<Change> {
    let mut changes = Vec::new();
    diff_node(
        root,
        &mut Vec::new(),
        Some(&view(root, document)),
        Some(after),
        true,
        &mut changes,
    );
    for change in &mut changes {
        change.drops_excluded = change.after.is_none()
            && whole_object_with_excluded(root, document, &change.path).is_some();
    }
    changes
}

/// The value of `document` at `path`, if it is an object that the schema reads as a whole and
/// that holds excluded settings: removed, it goes with them.
pub fn whole_object_with_excluded<'a>(
    root: &Node,
    document: &'a Value,
    path: &SyncPath,
) -> Option<&'a Value> {
    let (first, rest) = path.segments().split_first()?;
    let mut value = document.as_object()?.get(first)?;
    let mut node = root.child(first);
    for key in rest {
        value = value.as_object()?.get(key)?;
        node = node.child(key);
    }
    (node.expects_object() && !node.is_block() && holds_excluded(&node, value)).then_some(value)
}

/// The document that keeps everything of `document` that sync does not see (excluded values,
/// empty objects, its spelling of whole numbers) and whose view otherwise is `desired`.
///
/// Where `desired` holds a value that is no object and `document` holds excluded values,
/// the value does not fit without deleting them: `document` keeps what it has there.
///
/// Where `desired` has removed an object that the schema reads as a whole, nothing of it
/// stays, its excluded values included: Zed would read the rest as the whole. An entry under
/// a key that the user chose goes too, unless it holds excluded values: an empty entry is
/// still an entry to Zed.
pub fn target(root: &Node, document: &Value, desired: &Value) -> Value {
    target_node(root, Some(document), Some(desired)).unwrap_or_else(empty_object)
}

/// The base of the next merge once the cloud holds `merged`, which this device uploaded from
/// the view `local`. Where the two agree, both sides hold this device's value. Elsewhere the
/// cloud's value has not reached the settings file yet, and only `base` can tell later whose
/// edit a difference is.
pub fn agreed(root: &Node, base: &Value, local: &Value, merged: &Value) -> Value {
    agreed_node(root, Some(base), Some(local), Some(merged)).unwrap_or_else(empty_object)
}

/// Edits `text`, which parses to `document`, so that it parses to `target`.
/// Only changed keys are touched; comments and formatting elsewhere survive.
/// The edit is read back: the editing function does not handle every key.
pub fn apply_to_text(text: &str, document: &Value, target: &Value) -> Result<String> {
    let mut new_text = text.to_owned();
    edit_text(
        &mut new_text,
        &mut Vec::new(),
        infer_json_indent_size(text),
        Some(document),
        Some(target),
    );
    let edited = parse_document(&new_text).context("the edited settings do not parse")?;
    ensure!(
        edited == *target,
        "the edited settings do not hold the expected values"
    );
    Ok(new_text)
}

pub fn with_value_at(text: &str, path: &[&str], value: Value) -> Result<String> {
    let document = parse_document(text)?;
    let mut target = document.clone();
    set_in(&mut target, path, Some(value));
    apply_to_text(text, &document, &target)
}

pub fn get_in<'a, K: AsRef<str>>(document: &'a Value, path: &[K]) -> Option<&'a Value> {
    path.iter()
        .try_fold(document, |value, key| value.as_object()?.get(key.as_ref()))
}

pub fn set_in<K: AsRef<str>>(view: &mut Value, path: &[K], value: Option<Value>) {
    let (Value::Object(object), Some((key, rest))) = (view, path.split_first()) else {
        return;
    };
    let key = key.as_ref();
    if rest.is_empty() {
        match value {
            Some(value) => {
                object.insert(key.to_owned(), value);
            }
            None => {
                object.remove(key);
            }
        }
        return;
    }
    let child = object.entry(key).or_insert_with(empty_object);
    if !child.is_object() {
        *child = empty_object();
    }
    set_in(child, rest, value);
    if child.as_object().is_some_and(Map::is_empty) {
        object.remove(key);
    }
}

pub fn changed_by<'a>(
    provenance: &'a BTreeMap<String, SyncedSettingsPathProvenance>,
    path: &SyncPath,
) -> Option<&'a str> {
    let pointer = path.to_string();
    let below = format!("{pointer}/");
    provenance
        .iter()
        .filter(|(changed, _)| **changed == pointer || changed.starts_with(&below))
        .max_by_key(|(_, entry)| entry.version)
        .map(|(_, entry)| entry.system_id.as_str())
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Segment {
    Any,
    Key(String),
}

impl Segment {
    fn new(segment: &str) -> Self {
        match segment {
            "*" => Self::Any,
            key => Self::Key(key.to_owned()),
        }
    }

    fn matches(&self, key: &str) -> bool {
        match self {
            Self::Any => true,
            Self::Key(expected) => expected == key,
        }
    }
}

struct StrictValue(Value);

impl<'de> Deserialize<'de> for StrictValue {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(StrictVisitor).map(Self)
    }
}

struct StrictVisitor;

impl<'de> Visitor<'de> for StrictVisitor {
    type Value = Value;

    fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
        formatter.write_str("a JSON value")
    }

    fn visit_bool<E>(self, value: bool) -> Result<Value, E> {
        Ok(Value::Bool(value))
    }

    fn visit_i64<E>(self, value: i64) -> Result<Value, E> {
        Ok(Value::Number(Number::from(value)))
    }

    fn visit_u64<E>(self, value: u64) -> Result<Value, E> {
        Ok(Value::Number(Number::from(value)))
    }

    fn visit_f64<E>(self, value: f64) -> Result<Value, E> {
        Ok(Number::from_f64(value).map_or(Value::Null, Value::Number))
    }

    fn visit_str<E>(self, value: &str) -> Result<Value, E> {
        Ok(Value::String(value.to_owned()))
    }

    fn visit_string<E>(self, value: String) -> Result<Value, E> {
        Ok(Value::String(value))
    }

    fn visit_unit<E>(self) -> Result<Value, E> {
        Ok(Value::Null)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut sequence: A) -> Result<Value, A::Error> {
        let mut items = Vec::new();
        while let Some(StrictValue(item)) = sequence.next_element()? {
            items.push(item);
        }
        Ok(Value::Array(items))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Value, A::Error> {
        let mut object = Map::new();
        while let Some(key) = map.next_key::<String>()? {
            let StrictValue(value) = map.next_value()?;
            if object.contains_key(&key) {
                return Err(A::Error::custom(format!("duplicate key {key:?}")));
            }
            object.insert(key, value);
        }
        Ok(Value::Object(object))
    }
}

/// Refuses two kinds of pointers that are valid JSON pointers:
/// one that ends in `/` names a key that is the empty text, which is a typo of the pointer
/// before the `/` far more often than it is meant;
/// one that covers the exclude list, or reaches into it, would keep the list itself off the
/// cloud, and the other devices would take that for the end of every exclusion.
fn parse_pattern(pointer: &str) -> Option<Vec<Segment>> {
    let path = SyncPath::parse(pointer)?;
    if path.segments().last().is_some_and(String::is_empty) {
        return None;
    }
    let pattern = path
        .segments()
        .iter()
        .map(|key| Segment::new(key))
        .collect::<Vec<_>>();
    let reaches_exclude_list = pattern
        .iter()
        .zip(EXCLUDE_LIST_PATH)
        .all(|(segment, key)| segment.matches(key));
    (!reaches_exclude_list).then_some(pattern)
}

fn empty_object() -> Value {
    Value::Object(Map::new())
}

fn exclude_set<'a>(entries: impl IntoIterator<Item = &'a Value>) -> Vec<Value> {
    let mut entries = entries.into_iter().cloned().collect::<Vec<_>>();
    entries.sort_by_cached_key(Value::to_string);
    entries.dedup();
    entries
}

/// Unlike the function that Zed's settings are written with, this one writes `null` values:
/// to a language server, a `null` option is not a missing one.
fn edit_text<'a>(
    text: &mut String,
    path: &mut Vec<&'a str>,
    tab_size: usize,
    old: Option<&'a Value>,
    new: Option<&'a Value>,
) {
    if old == new {
        return;
    }
    let (Some(Value::Object(old_object)), Some(Value::Object(new_object))) = (old, new) else {
        let (range, replacement) = replace_value_in_json_text(text, path, tab_size, new, None);
        text.replace_range(range, &replacement);
        return;
    };
    let added = new_object
        .iter()
        .filter(|(key, _)| !old_object.contains_key(*key))
        .map(|(key, member)| (key, None, Some(member)));
    let kept = old_object
        .iter()
        .map(|(key, member)| (key, Some(member), new_object.get(key)));
    for (key, old_member, new_member) in kept.chain(added) {
        path.push(key);
        edit_text(text, path, tab_size, old_member, new_member);
        path.pop();
    }
}

fn view_node(node: &Node, value: &Value) -> Option<Value> {
    if node.is_excluded() {
        return None;
    }
    match value {
        // No settings, as for Zed.
        Value::Null if node.is_block() => None,
        Value::Object(object) if node.is_container() => {
            let children = object
                .iter()
                .filter_map(|(key, child)| Some((key.clone(), view_node(&node.child(key), child)?)))
                .collect::<Map<_, _>>();
            (!children.is_empty()).then_some(Value::Object(children))
        }
        // A pointer into a list cannot name a stable element, so it keeps the whole list local.
        Value::Array(_) if node.has_exclusions_below() => None,
        // Anything but a list of entries is no exclude list, as for Zed.
        _ if node.is_exclude_list() => {
            let entries = exclude_set(value.as_array().into_iter().flatten());
            (!entries.is_empty()).then_some(Value::Array(entries))
        }
        leaf => Some(with_whole_numbers_as_integers(leaf)),
    }
}

/// A whole number is one value, however a file spells it: Zed's settings UI writes `15.0`
/// where a person writes `15`. Nothing is rounded: only a float that a 64-bit integer holds
/// exactly becomes that integer.
fn with_whole_numbers_as_integers(value: &Value) -> Value {
    match value {
        Value::Number(number) => Value::Number(whole_number(number)),
        Value::Array(items) => {
            Value::Array(items.iter().map(with_whole_numbers_as_integers).collect())
        }
        Value::Object(object) => Value::Object(
            object
                .iter()
                .map(|(key, member)| (key.clone(), with_whole_numbers_as_integers(member)))
                .collect(),
        ),
        other => other.clone(),
    }
}

fn whole_number(number: &Number) -> Number {
    const TWO_TO_THE_63RD: f64 = 9_223_372_036_854_775_808.0;
    match number.as_f64() {
        Some(float) if number.is_f64() && float.fract() == 0.0 => {
            if (0.0..2.0 * TWO_TO_THE_63RD).contains(&float) {
                Number::from(float as u64)
            } else if (-TWO_TO_THE_63RD..0.0).contains(&float) {
                Number::from(float as i64)
            } else {
                number.clone()
            }
        }
        _ => number.clone(),
    }
}

fn merge_node(
    node: &Node,
    path: &mut Vec<String>,
    base: Option<&Value>,
    local: Option<&Value>,
    remote: Option<&Value>,
    conflicts: &mut Vec<Conflict>,
) -> Option<Value> {
    if local == remote {
        return local.cloned();
    }
    if node.is_exclude_list() {
        return merge_exclude_lists(base, local, remote);
    }
    if let Some((local_object, remote_object)) = container_sides(node, base, local, remote) {
        let base_object = base.and_then(Value::as_object);
        let mut merged = Map::new();
        for key in union_keys(local_object, remote_object) {
            path.push(key.clone());
            let child = merge_node(
                &node.child(key),
                path,
                base_object.and_then(|object| object.get(key)),
                local_object.and_then(|object| object.get(key)),
                remote_object.and_then(|object| object.get(key)),
                conflicts,
            );
            path.pop();
            if let Some(child) = child {
                merged.insert(key.clone(), child);
            }
        }
        return (!merged.is_empty()).then_some(Value::Object(merged));
    }
    if local == base {
        return remote.cloned();
    }
    if remote != base {
        conflicts.push(Conflict {
            path: SyncPath::from_segments(path.iter().map(String::as_str)),
            local: local.cloned(),
            remote: remote.cloned(),
            local_with_excluded: None,
        });
        return remote.cloned();
    }
    local.cloned()
}

/// An exclusion that only one side adds must not be lost to the other side's edit of the list,
/// so the list merges as a set: additions of both sides stay, a removal by either side wins.
fn merge_exclude_lists<'a>(
    base: Option<&'a Value>,
    local: Option<&'a Value>,
    remote: Option<&'a Value>,
) -> Option<Value> {
    let entries = |list: Option<&'a Value>| {
        list.and_then(Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or_default()
    };
    let (base_entries, local_entries, remote_entries) =
        (entries(base), entries(local), entries(remote));
    let merged = exclude_set(local_entries.iter().chain(remote_entries).filter(|entry| {
        !base_entries.contains(entry)
            || (local_entries.contains(entry) && remote_entries.contains(entry))
    }));
    (!merged.is_empty()).then_some(Value::Array(merged))
}

fn agreed_node(
    node: &Node,
    base: Option<&Value>,
    local: Option<&Value>,
    merged: Option<&Value>,
) -> Option<Value> {
    if local == merged {
        return merged.cloned();
    }
    let Some((local_object, merged_object)) = container_sides(node, base, local, merged) else {
        return base.cloned();
    };
    let base_object = base.and_then(Value::as_object);
    let mut agreed = Map::new();
    for key in union_keys(local_object, merged_object) {
        let child = agreed_node(
            &node.child(key),
            base_object.and_then(|object| object.get(key)),
            local_object.and_then(|object| object.get(key)),
            merged_object.and_then(|object| object.get(key)),
        );
        if let Some(child) = child {
            agreed.insert(key.clone(), child);
        }
    }
    (!agreed.is_empty()).then_some(Value::Object(agreed))
}

fn diff_node(
    node: &Node,
    path: &mut Vec<String>,
    before: Option<&Value>,
    after: Option<&Value>,
    whole_objects_as_one: bool,
    changes: &mut Vec<Change>,
) {
    if before == after {
        return;
    }
    let is_whole_object_on_one_side = whole_objects_as_one
        && before.is_some() != after.is_some()
        && node.expects_object()
        && !node.is_block();
    let sides = container_sides(node, None, before, after).filter(|_| !is_whole_object_on_one_side);
    let Some((before_object, after_object)) = sides else {
        changes.push(Change {
            path: SyncPath::from_segments(path.iter().map(String::as_str)),
            before: before.cloned(),
            after: after.cloned(),
            drops_excluded: false,
        });
        return;
    };
    for key in union_keys(before_object, after_object) {
        path.push(key.clone());
        diff_node(
            &node.child(key),
            path,
            before_object.and_then(|object| object.get(key)),
            after_object.and_then(|object| object.get(key)),
            whole_objects_as_one,
            changes,
        );
        path.pop();
    }
}

/// The two sides as objects that are compared key by key, or `None` when they are compared
/// as one value each.
fn container_sides<'a>(
    node: &Node,
    base: Option<&Value>,
    left: Option<&'a Value>,
    right: Option<&'a Value>,
) -> Option<(
    Option<&'a Map<String, Value>>,
    Option<&'a Map<String, Value>>,
)> {
    let as_object = |side: Option<&'a Value>| match side {
        None => Some(None),
        Some(Value::Object(object)) => Some(Some(object)),
        Some(_) => None,
    };
    // A profile, a language or a server that one side removed or renamed is gone as a whole:
    // what the other side changed in it meanwhile must not stay behind as a rest of it.
    let is_entry_removed = node.is_map_entry && base.is_some() && left.is_some() != right.is_some();
    if is_entry_removed || !node.is_container() {
        return None;
    }
    Some((as_object(left)?, as_object(right)?))
}

fn union_keys<'a>(
    first: Option<&'a Map<String, Value>>,
    second: Option<&'a Map<String, Value>>,
) -> impl Iterator<Item = &'a String> {
    let first_keys = first.into_iter().flat_map(Map::keys);
    let second_keys = second
        .into_iter()
        .flat_map(Map::keys)
        .filter(move |key| first.is_none_or(|first| !first.contains_key(*key)));
    first_keys.chain(second_keys)
}

fn target_node(node: &Node, document: Option<&Value>, desired: Option<&Value>) -> Option<Value> {
    if node.is_excluded() {
        return document.cloned();
    }
    if document
        .and_then(|document| view_node(node, document))
        .as_ref()
        == desired
    {
        return document.cloned();
    }
    let Some(document) = document else {
        return desired.cloned();
    };
    match (document, desired) {
        (_, None) if node.expects_object() && !node.is_block() => None,
        (_, None) if node.is_map_entry && !holds_excluded(node, document) => None,
        (Value::Object(object), None | Some(Value::Object(_))) if node.is_container() => {
            Some(Value::Object(target_children(
                node,
                object,
                desired.and_then(Value::as_object),
            )))
        }
        (_, Some(_)) if holds_excluded(node, document) => Some(document.clone()),
        (_, desired) => desired.cloned(),
    }
}

fn target_children(
    node: &Node,
    object: &Map<String, Value>,
    desired: Option<&Map<String, Value>>,
) -> Map<String, Value> {
    let mut children = Map::new();
    for (key, child) in object {
        let desired_child = desired.and_then(|desired| desired.get(key));
        if let Some(child) = target_node(&node.child(key), Some(child), desired_child) {
            children.insert(key.clone(), child);
        }
    }
    for (key, desired_child) in desired.into_iter().flatten() {
        if !object.contains_key(key) {
            children.insert(key.clone(), desired_child.clone());
        }
    }
    children
}

fn holds_excluded(node: &Node, value: &Value) -> bool {
    if node.is_excluded() {
        return true;
    }
    if !node.has_exclusions_below() {
        return false;
    }
    match value {
        Value::Array(_) => true,
        Value::Object(object) => object
            .iter()
            .any(|(key, child)| holds_excluded(&node.child(key), child)),
        _ => false,
    }
}
