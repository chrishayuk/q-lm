//! The declared form: what an artifact's manifest says. Unknown fields and operations are refused by the parser.
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const FORMAT: &str = "qlm-portable-experiment/0";
pub const NOTICE: &str = "Experimental research artifact. Not a VINDEX3 container.";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DType { F64, F32, I64 }

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    pub format: String,
    pub notice: String,
    pub source: serde_json::Value,
    pub numerics: Numerics,
    pub vocabulary: Vocabulary,
    pub operands: BTreeMap<String, Operand>,
    /// Operands kept for identity that the program does not read, each with the reason.
    pub carried: BTreeMap<String, String>,
    pub program: Program,
    /// SHA-256 of the manifest's canonical JSON without this field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
}

/// The numerical contract. Storage, decoding, computation, accumulation, state and output are declared separately:
/// one does not imply another.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Numerics {
    pub storage: DType,
    pub decode: DType,
    pub compute: DType,
    pub accumulate: DType,
    /// Order of summation: `ascending` is what this interpreter does; another executor may differ within `tolerance`.
    pub order: String,
    pub state: DType,
    pub output: DType,
    /// Who is right when two executors differ.
    pub authority: String,
    /// Maximum absolute difference from the authority at any observed value (decimal string).
    pub tolerance: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Vocabulary { pub payload: String, pub size: usize, pub unit: String,
    /// Reserved ids, where the model has them (a transformer need not).
    #[serde(default, skip_serializing_if = "Option::is_none")] pub end: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")] pub start: Option<usize> }

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Operand { pub dtype: DType, pub shape: Vec<usize>, pub payload: String }

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Program {
    pub regions: BTreeMap<String, Region>,
    pub definitions: BTreeMap<String, Definition>,
    /// `begin` (optional: a prediction before any input) and `step` (one input token).
    pub entries: BTreeMap<String, Entry>,
    /// Stage names for inspection, each a path to a named value.
    pub observe: BTreeMap<String, String>,
}

/// State that survives a step.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Region { pub dtype: DType, pub shape: Vec<usize>, pub growth: Growth, pub init: Init, pub reset: String,
    /// The most rows an appended region may hold. Appending past it refuses the step.
    #[serde(default, skip_serializing_if = "Option::is_none")] pub limit: Option<usize> }

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Growth { Fixed, Append }

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Init { Zeros, Empty, Operand(String) }

/// A named, pure group of operations. The body is the meaning; the name is a label.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Definition { pub params: Vec<String>, pub body: Vec<Stmt>, pub returns: Vec<String> }

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Entry { pub input: Option<Input>, pub body: Vec<Stmt>, pub returns: Vec<String> }

/// An integer input below `below`, or exactly `only` (such an entry is run for that input instead of `step`).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Input { pub name: String, pub below: usize, #[serde(default, skip_serializing_if = "Option::is_none")] pub only: Option<usize> }

/// `let = op(in)`. Inputs: `@name` an operand, otherwise a value in scope. State operations name their region.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Stmt {
    #[serde(rename = "let", default, skip_serializing_if = "Vec::is_empty")]
    pub out: Vec<String>,
    #[serde(rename = "in", default, skip_serializing_if = "Vec::is_empty")]
    pub args: Vec<String>,
    #[serde(flatten)]
    pub op: Op,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Func { Neg, Exp, Log, Square, Sqrt, Tanh, /// `x` above 20, else `ln(1 + e^x)`: the form is part of the meaning, because the two differ in f64
    Softplus }
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Red { Sum, Max }
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Keep { Finite, Positive }
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Ties { LowestIndex, HighestIndex }

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "lowercase", deny_unknown_fields)]
pub enum Op {
    /// A literal scalar (decimal string).
    Const { dtype: DType, value: String },
    /// Index `axis` of a table by an integer tensor.
    Take { axis: usize },
    /// The half-open range `from..to` of `axis`.
    Slice { axis: usize, from: usize, to: usize },
    Reshape { shape: Vec<usize> },
    /// Sum of products named by index letters, e.g. `i,ij->j`. Summed indices run ascending.
    Contract { spec: String },
    Add {}, Sub {}, Mul {}, Div {}, Max {}, Min {},
    Map { func: Func },
    /// Over the last axis.
    Reduce { func: Red, #[serde(default, skip_serializing_if = "std::ops::Not::not")] keep: bool },
    /// The number of `edges` strictly below each integer.
    Bucket { edges: Vec<i64> },
    /// Indices of the kept scores, highest first. `count` absent keeps all.
    Select { #[serde(default, skip_serializing_if = "Option::is_none")] count: Option<usize>, keep: Keep, ties: Ties },
    Concat {},
    /// Values gathered by an integer key below `size`: their sum (0 for an absent key) or maximum (minus infinity).
    Group { func: Red, size: usize },
    /// Extent of the first axis.
    Length {},
    /// 0, 1, ..., n - 1.
    Range {},
    /// The only change of dtype. Narrowing must be written down.
    Cast { to: DType },
    Read { region: String },
    Write { region: String },
    Append { region: String },
    /// The region back to its declared initial value.
    Clear { region: String },
    Call { def: String, #[serde(rename = "as", default, skip_serializing_if = "Option::is_none")] label: Option<String> },
}

impl Op {
    pub fn name(&self) -> String {
        let v = serde_json::to_value(self).expect("an operation serialises");
        let mut n = v["op"].as_str().unwrap_or("?").to_string();
        if let Some(f) = v.get("func").and_then(|f| f.as_str()) { n = format!("{n}.{f}"); }
        n
    }
}

/// Canonical JSON: serde_json's map is sorted by key, and manifests hold no floats.
pub fn canonical<T: Serialize>(x: &T) -> String {
    serde_json::to_string(&serde_json::to_value(x).expect("plain data")).expect("plain data")
}
pub fn sha(b: &[u8]) -> String { use sha2::{Digest, Sha256}; format!("{:x}", Sha256::digest(b)) }

impl Definition {
    /// The identity of what it computes: parameters, body and results, not its name.
    pub fn id(&self) -> String { sha(canonical(self).as_bytes()) }
}
impl Manifest {
    pub fn compute_id(&self) -> String { let mut m = self.clone(); m.id = None; sha(canonical(&m).as_bytes()) }
    pub fn program_id(&self) -> String { sha(canonical(&self.program).as_bytes()) }
}
