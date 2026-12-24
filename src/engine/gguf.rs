//! Minimal GGUF header reader for memory planning.
//!
//! VRAM has to be reserved *before* llama.cpp loads a model, so the numbers
//! that decide the footprint (tensor sizes, layer count, attention shape) are
//! read straight from the file header. Tensor data is never touched.
//!
//! The file is untrusted input: every length is bounded before it is used to
//! allocate, and arrays that are not needed are skipped, not collected.

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

const MAGIC: &[u8; 4] = b"GGUF";
const MAX_KV: u64 = 1 << 16;
const MAX_TENSORS: u64 = 1 << 20;
const MAX_KEY_BYTES: u64 = 1 << 16;
const MAX_TEMPLATE_BYTES: u64 = 1 << 20;
const TEMPLATE_KEY: &str = "tokenizer.chat_template";
/// Per-layer arrays (`head_count_kv`, ...) are kept; vocab-sized ones are skipped.
const MAX_KEPT_ARRAY: u64 = 4096;
const MAX_SHARDS: u32 = 1024;

#[derive(Debug, thiserror::Error)]
pub enum GgufError {
    #[error("{0}")]
    Io(#[from] io::Error),
    #[error("not a readable GGUF header: {0}")]
    Invalid(&'static str),
}

/// Unsigned scalar, or one value per layer.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Meta {
    One(u64),
    PerLayer(Vec<u64>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct TensorSize {
    name: String,
    bytes: u64,
}

/// The parts of a GGUF header that determine its memory footprint.
#[derive(Debug, Clone)]
pub struct GgufSummary {
    arch: String,
    meta: HashMap<String, Meta>,
    vocab_size: u64,
    tensors: Vec<TensorSize>,
    /// Chat templates by key, the default one under `TEMPLATE_KEY`.
    templates: HashMap<String, String>,
}

/// Runtime settings that change how much device memory a model needs.
#[derive(Debug, Clone, Copy)]
pub struct MemoryPlan {
    /// `0` means "use the model's training context", as in llama.cpp.
    pub context_size: u32,
    pub gpu_layers: u32,
    pub ubatch: u32,
    /// `(bytes, elements)` per block of the K and V cache types.
    pub kv_k: (u64, u64),
    pub kv_v: (u64, u64),
    /// Expert tensors stay in system RAM.
    pub cpu_moe: bool,
}

/// Device memory by purpose, in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Footprint {
    pub weights: u64,
    pub kv: u64,
    pub compute: u64,
}

impl Footprint {
    pub fn total(&self) -> u64 {
        self.weights
            .saturating_add(self.kv)
            .saturating_add(self.compute)
    }
}

struct Reader<R> {
    inner: R,
}

impl<R: Read + Seek> Reader<R> {
    fn bytes<const N: usize>(&mut self) -> Result<[u8; N], GgufError> {
        let mut buf = [0u8; N];
        self.inner.read_exact(&mut buf)?;
        Ok(buf)
    }
    fn u32(&mut self) -> Result<u32, GgufError> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }
    fn u64(&mut self) -> Result<u64, GgufError> {
        Ok(u64::from_le_bytes(self.bytes()?))
    }
    fn string(&mut self) -> Result<String, GgufError> {
        self.string_up_to(MAX_KEY_BYTES)
    }
    fn string_up_to(&mut self, max: u64) -> Result<String, GgufError> {
        let len = self.u64()?;
        if len > max {
            return Err(GgufError::Invalid("string too long"));
        }
        let mut buf = vec![0u8; len as usize];
        self.inner.read_exact(&mut buf)?;
        Ok(String::from_utf8_lossy(&buf).into_owned())
    }
    fn skip(&mut self, n: u64) -> Result<(), GgufError> {
        let n = i64::try_from(n).map_err(|_| GgufError::Invalid("offset overflow"))?;
        self.inner.seek(SeekFrom::Current(n))?;
        Ok(())
    }
    fn skip_string(&mut self) -> Result<(), GgufError> {
        let len = self.u64()?;
        self.skip(len)
    }

    /// Integer value of a scalar, or `None` (skipped) for floats and bools.
    fn scalar(&mut self, ty: u32) -> Result<Option<u64>, GgufError> {
        Ok(match ty {
            0 => Some(u64::from(self.bytes::<1>()?[0])),
            1 => u64::try_from(i8::from_le_bytes(self.bytes()?)).ok(),
            2 => Some(u64::from(u16::from_le_bytes(self.bytes()?))),
            3 => u64::try_from(i16::from_le_bytes(self.bytes()?)).ok(),
            4 => Some(u64::from(self.u32()?)),
            5 => u64::try_from(i32::from_le_bytes(self.bytes()?)).ok(),
            10 => Some(self.u64()?),
            11 => u64::try_from(i64::from_le_bytes(self.bytes()?)).ok(),
            _ => {
                self.skip(scalar_width(ty)?)?;
                None
            }
        })
    }
}

fn scalar_width(ty: u32) -> Result<u64, GgufError> {
    match ty {
        0 | 1 | 7 => Ok(1),
        2 | 3 => Ok(2),
        4..=6 => Ok(4),
        10..=12 => Ok(8),
        _ => Err(GgufError::Invalid("unknown value type")),
    }
}

/// Every file of a (possibly sharded) model. `foo-00001-of-00003.gguf` expands
/// to all three shards; any other name is returned as is.
pub fn shard_paths(path: &Path) -> Vec<PathBuf> {
    let single = || vec![path.to_path_buf()];
    let Some(stem) = path
        .file_name()
        .and_then(|n| n.to_str())
        .and_then(|n| n.strip_suffix(".gguf"))
    else {
        return single();
    };
    let Some((head, total)) = stem.rsplit_once("-of-") else {
        return single();
    };
    let Some((prefix, index)) = head.rsplit_once('-') else {
        return single();
    };
    if index.len() != 5 || total.len() != 5 || index.parse::<u32>().is_err() {
        return single();
    }
    match total.parse::<u32>() {
        Ok(n) if (1..=MAX_SHARDS).contains(&n) => (1..=n)
            .map(|i| path.with_file_name(format!("{prefix}-{i:05}-of-{total}.gguf")))
            .collect(),
        _ => single(),
    }
}

impl GgufSummary {
    /// Read the header of `path`, plus its sibling shards if it is split.
    pub fn read(path: &Path) -> Result<Self, GgufError> {
        let mut merged: Option<Self> = None;
        for shard in shard_paths(path) {
            let file = File::open(&shard)?;
            let len = file.metadata()?.len();
            let part = Self::parse(BufReader::new(file), len)?;
            match &mut merged {
                None => merged = Some(part),
                Some(all) => all.tensors.extend(part.tensors),
            }
        }
        merged.ok_or(GgufError::Invalid("no shards"))
    }

    fn parse<R: Read + Seek>(inner: R, file_len: u64) -> Result<Self, GgufError> {
        let mut r = Reader { inner };
        if &r.bytes::<4>()? != MAGIC {
            return Err(GgufError::Invalid("bad magic"));
        }
        if !(2..=3).contains(&r.u32()?) {
            return Err(GgufError::Invalid("unsupported version"));
        }
        let n_tensors = r.u64()?;
        let n_kv = r.u64()?;
        if n_kv > MAX_KV || n_tensors > MAX_TENSORS {
            return Err(GgufError::Invalid("implausible header counts"));
        }

        let mut arch = String::new();
        let mut meta = HashMap::new();
        let mut vocab_size = 0u64;
        let mut templates = HashMap::new();
        let mut alignment = 32u64;
        for _ in 0..n_kv {
            let key = r.string()?;
            match r.u32()? {
                8 if key == "general.architecture" => arch = r.string()?,
                8 if key.starts_with(TEMPLATE_KEY) => {
                    let template = r.string_up_to(MAX_TEMPLATE_BYTES)?;
                    templates.insert(key, template);
                }
                8 => r.skip_string()?,
                9 => {
                    let ty = r.u32()?;
                    let n = r.u64()?;
                    if key == "tokenizer.ggml.tokens" {
                        vocab_size = n;
                    }
                    if ty == 8 {
                        for _ in 0..n {
                            r.skip_string()?;
                        }
                    } else if n <= MAX_KEPT_ARRAY {
                        let mut values = Vec::with_capacity(n as usize);
                        for _ in 0..n {
                            values.push(r.scalar(ty)?.unwrap_or(0));
                        }
                        meta.insert(key, Meta::PerLayer(values));
                    } else {
                        r.skip(
                            n.checked_mul(scalar_width(ty)?)
                                .ok_or(GgufError::Invalid("array too large"))?,
                        )?;
                    }
                }
                ty => {
                    if let Some(v) = r.scalar(ty)? {
                        if key == "general.alignment" {
                            alignment = v;
                        }
                        meta.insert(key, Meta::One(v));
                    }
                }
            }
        }
        if alignment == 0 || !alignment.is_power_of_two() {
            return Err(GgufError::Invalid("bad alignment"));
        }

        let mut offsets = Vec::new();
        for _ in 0..n_tensors {
            let name = r.string()?;
            let dims = r.u32()?;
            if dims > 8 {
                return Err(GgufError::Invalid("too many dimensions"));
            }
            r.skip(u64::from(dims) * 8 + 4)?;
            offsets.push((r.u64()?, name));
        }
        let header_end = r.inner.stream_position()?;
        let data_start = header_end.next_multiple_of(alignment);
        let data_len = file_len.saturating_sub(data_start);

        // Sizes come from the gaps between offsets, so new quantization types
        // need no table here.
        offsets.sort();
        let ends: Vec<u64> = offsets
            .iter()
            .skip(1)
            .map(|(o, _)| *o)
            .chain(std::iter::once(data_len))
            .collect();
        let tensors = offsets
            .into_iter()
            .zip(ends)
            .map(|((start, name), end)| TensorSize {
                name,
                bytes: end.saturating_sub(start),
            })
            .collect();

        Ok(Self {
            arch,
            meta,
            vocab_size,
            tensors,
            templates,
        })
    }

    /// The chat template for conversations with tools. Some models ship a
    /// separate one for them.
    pub fn tool_template(&self) -> Option<&str> {
        self.templates
            .get(&format!("{TEMPLATE_KEY}.tool_use"))
            .or_else(|| self.templates.get(TEMPLATE_KEY))
            .map(String::as_str)
    }

    fn get(&self, key: &str) -> Option<&Meta> {
        self.meta.get(&format!("{}.{key}", self.arch))
    }

    fn at_layer(&self, key: &str, layer: usize) -> Option<u64> {
        match self.get(key)? {
            Meta::One(v) => Some(*v),
            Meta::PerLayer(v) => v.get(layer).copied(),
        }
    }

    pub fn layer_count(&self) -> Option<u64> {
        // Real models have around a hundred. The bound keeps a broken file from
        // overflowing or looping in `footprint`.
        self.at_layer("block_count", 0).filter(|&n| n <= 10_000)
    }

    /// KV-cache bytes needed for one token in layer `layer`.
    fn kv_bytes_per_token(&self, layer: usize, plan: &MemoryPlan) -> Option<u64> {
        let heads = self.at_layer("attention.head_count", layer)?;
        let heads_kv = self
            .at_layer("attention.head_count_kv", layer)
            .unwrap_or(heads);
        let default_head = self.at_layer("embedding_length", layer)?.checked_div(heads);
        let k = self
            .at_layer("attention.key_length", layer)
            .or(default_head)
            .unwrap_or(0);
        let v = self
            .at_layer("attention.value_length", layer)
            .or(default_head)
            .unwrap_or(0);
        let size = |dim: u64, (bytes, elems): (u64, u64)| {
            dim.saturating_mul(heads_kv)
                .saturating_mul(bytes)
                .div_ceil(elems.max(1))
        };
        Some(size(k, plan.kv_k).saturating_add(size(v, plan.kv_v)))
    }

    /// Device memory for `plan`, or `None` when the header lacks the
    /// attention shape (non-transformer or unknown architectures).
    ///
    /// Sliding-window layers are counted at full context size, so the result
    /// is an over-estimate for models loaded with `swa_full = false`.
    pub fn footprint(&self, plan: &MemoryPlan) -> Option<Footprint> {
        let layers = self.layer_count()?;
        // llama.cpp offloads from the output end: the output head counts as
        // one layer, then the last blocks. The token embedding stays on CPU.
        let first_gpu = (layers + 1).saturating_sub(u64::from(plan.gpu_layers));
        let output_on_gpu = first_gpu <= layers && plan.gpu_layers > 0;
        let tied = !self.tensors.iter().any(|t| t.name == "output.weight");

        let mut weights = 0u64;
        for t in &self.tensors {
            let on_gpu = match block_index(&t.name) {
                Some(il) => il >= first_gpu && !(plan.cpu_moe && is_expert(&t.name)),
                None if t.name.starts_with("token_embd.") => output_on_gpu && tied,
                None => output_on_gpu,
            };
            if on_gpu {
                weights = weights.saturating_add(t.bytes);
            }
        }

        let ctx = match plan.context_size {
            0 => self.at_layer("context_length", 0)?,
            n => u64::from(n),
        };
        let mut kv = 0u64;
        for il in first_gpu..layers {
            let per_token = self.kv_bytes_per_token(il as usize, plan)?;
            kv = kv.saturating_add(per_token.saturating_mul(ctx));
        }

        // llama.cpp reserves its graph for a full micro-batch of logits, which
        // dominates, plus the attention mask and working activations.
        let compute = if plan.gpu_layers == 0 {
            0
        } else {
            let embd = self.at_layer("embedding_length", 0)?;
            let row = self
                .vocab_size
                .saturating_add(ctx)
                .saturating_add(embd.saturating_mul(8));
            u64::from(plan.ubatch).saturating_mul(row).saturating_mul(4)
        };
        Some(Footprint {
            weights,
            kv,
            compute,
        })
    }
}

fn block_index(name: &str) -> Option<u64> {
    name.strip_prefix("blk.")?.split('.').next()?.parse().ok()
}

fn is_expert(name: &str) -> bool {
    name.contains("_exps")
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::io::Cursor;

    /// Build a small but structurally real GGUF file.
    pub(crate) struct Builder {
        kv: Vec<u8>,
        n_kv: u64,
        tensors: Vec<(String, u64)>,
    }

    fn put_str(out: &mut Vec<u8>, s: &str) {
        out.extend((s.len() as u64).to_le_bytes());
        out.extend(s.as_bytes());
    }

    impl Builder {
        pub(crate) fn new() -> Self {
            let mut b = Self {
                kv: vec![],
                n_kv: 0,
                tensors: vec![],
            };
            put_str(&mut b.kv, "general.architecture");
            b.kv.extend(8u32.to_le_bytes());
            put_str(&mut b.kv, "llama");
            b.n_kv += 1;
            b
        }
        pub(crate) fn num(mut self, key: &str, v: u32) -> Self {
            put_str(&mut self.kv, &format!("llama.{key}"));
            self.kv.extend(4u32.to_le_bytes());
            self.kv.extend(v.to_le_bytes());
            self.n_kv += 1;
            self
        }
        fn nums(mut self, key: &str, v: &[i32]) -> Self {
            put_str(&mut self.kv, &format!("llama.{key}"));
            self.kv.extend(9u32.to_le_bytes());
            self.kv.extend(5u32.to_le_bytes());
            self.kv.extend((v.len() as u64).to_le_bytes());
            for x in v {
                self.kv.extend(x.to_le_bytes());
            }
            self.n_kv += 1;
            self
        }
        fn vocab(mut self, n: usize) -> Self {
            put_str(&mut self.kv, "tokenizer.ggml.tokens");
            self.kv.extend(9u32.to_le_bytes());
            self.kv.extend(8u32.to_le_bytes());
            self.kv.extend((n as u64).to_le_bytes());
            for _ in 0..n {
                put_str(&mut self.kv, "x");
            }
            self.n_kv += 1;
            self
        }
        pub(crate) fn text(mut self, key: &str, v: &str) -> Self {
            put_str(&mut self.kv, key);
            self.kv.extend(8u32.to_le_bytes());
            put_str(&mut self.kv, v);
            self.n_kv += 1;
            self
        }
        pub(crate) fn tensor(mut self, name: &str, bytes: u64) -> Self {
            assert_eq!(bytes % 32, 0);
            self.tensors.push((name.into(), bytes));
            self
        }
        /// Header bytes and the full (sparse) file length.
        pub(crate) fn build(self) -> (Vec<u8>, u64) {
            let mut out = b"GGUF".to_vec();
            out.extend(3u32.to_le_bytes());
            out.extend((self.tensors.len() as u64).to_le_bytes());
            out.extend(self.n_kv.to_le_bytes());
            out.extend(self.kv);
            let mut off = 0u64;
            for (name, bytes) in &self.tensors {
                put_str(&mut out, name);
                out.extend(1u32.to_le_bytes());
                out.extend((bytes / 4).to_le_bytes());
                out.extend(0u32.to_le_bytes());
                out.extend(off.to_le_bytes());
                off += bytes;
            }
            let len = (out.len() as u64).next_multiple_of(32) + off;
            (out, len)
        }
    }

    /// 2 layers, 4 heads (2 KV), head size 16: 2*16*2 = 64 elements per side.
    fn tiny() -> Builder {
        Builder::new()
            .num("block_count", 2)
            .num("embedding_length", 64)
            .num("context_length", 1000)
            .num("attention.head_count", 4)
            .num("attention.head_count_kv", 2)
            .vocab(10)
            .tensor("token_embd.weight", 320)
            .tensor("blk.0.attn_q.weight", 640)
            .tensor("blk.1.attn_q.weight", 1280)
            .tensor("blk.1.ffn_up_exps.weight", 3200)
            .tensor("output_norm.weight", 32)
            .tensor("output.weight", 960)
    }

    fn parse(b: Builder) -> GgufSummary {
        let (bytes, len) = b.build();
        GgufSummary::parse(Cursor::new(bytes), len).unwrap()
    }

    fn plan() -> MemoryPlan {
        MemoryPlan {
            context_size: 100,
            gpu_layers: 99,
            ubatch: 8,
            kv_k: (2, 1),
            kv_v: (2, 1),
            cpu_moe: false,
        }
    }

    #[test]
    fn full_offload_counts_everything_but_the_input_embedding() {
        let f = parse(tiny()).footprint(&plan()).unwrap();
        assert_eq!(f.weights, 640 + 1280 + 3200 + 32 + 960);
        // 2 layers * 100 tokens * (32 K + 32 V elements) * 2 bytes
        assert_eq!(f.kv, 2 * 100 * 64 * 2);
        assert_eq!(f.compute, 8 * (10 + 100 + 64 * 8) * 4);
    }

    #[test]
    fn kv_scales_with_context_and_cache_type() {
        let g = parse(tiny());
        let base = g.footprint(&plan()).unwrap().kv;
        let mut p = plan();
        p.context_size = 400;
        assert_eq!(g.footprint(&p).unwrap().kv, base * 4);
        p.context_size = 100;
        p.kv_k = (34, 32);
        p.kv_v = (34, 32);
        assert_eq!(g.footprint(&p).unwrap().kv, 2 * 100 * 68);
    }

    #[test]
    fn zero_context_uses_training_context() {
        let mut p = plan();
        p.context_size = 0;
        assert_eq!(parse(tiny()).footprint(&p).unwrap().kv, 2 * 1000 * 64 * 2);
    }

    #[test]
    fn partial_offload_takes_the_output_head_then_the_last_blocks() {
        let g = parse(tiny());
        let mut p = plan();
        p.gpu_layers = 1;
        let f = g.footprint(&p).unwrap();
        assert_eq!((f.weights, f.kv), (32 + 960, 0));
        p.gpu_layers = 2;
        let f = g.footprint(&p).unwrap();
        assert_eq!(f.weights, 32 + 960 + 1280 + 3200);
        assert_eq!(f.kv, 100 * 64 * 2);
        p.gpu_layers = 0;
        assert_eq!(g.footprint(&p).unwrap().total(), 0);
    }

    #[test]
    fn cpu_moe_keeps_experts_off_the_device() {
        let mut p = plan();
        p.cpu_moe = true;
        let f = parse(tiny()).footprint(&p).unwrap();
        assert_eq!(f.weights, 640 + 1280 + 32 + 960);
    }

    #[test]
    fn tied_embedding_is_copied_to_the_device_as_the_output_head() {
        let g = parse(
            Builder::new()
                .num("block_count", 1)
                .num("embedding_length", 64)
                .num("attention.head_count", 4)
                .tensor("token_embd.weight", 320)
                .tensor("blk.0.attn_q.weight", 640),
        );
        assert_eq!(g.footprint(&plan()).unwrap().weights, 960);
    }

    #[test]
    fn per_layer_head_counts_are_respected() {
        let g = parse(
            Builder::new()
                .num("block_count", 2)
                .num("embedding_length", 64)
                .num("attention.head_count", 4)
                .num("attention.key_length", 16)
                .num("attention.value_length", 16)
                .nums("attention.head_count_kv", &[2, 0]),
        );
        assert_eq!(g.footprint(&plan()).unwrap().kv, 100 * 64 * 2);
    }

    #[test]
    fn missing_attention_shape_yields_none() {
        assert!(parse(Builder::new()).footprint(&plan()).is_none());
    }

    #[test]
    fn hostile_headers_are_rejected_without_allocating() {
        let mut huge = b"GGUF".to_vec();
        huge.extend(3u32.to_le_bytes());
        huge.extend(u64::MAX.to_le_bytes());
        huge.extend(u64::MAX.to_le_bytes());
        assert!(GgufSummary::parse(Cursor::new(huge), 24).is_err());

        let mut long_key = b"GGUF".to_vec();
        long_key.extend(3u32.to_le_bytes());
        long_key.extend(0u64.to_le_bytes());
        long_key.extend(1u64.to_le_bytes());
        long_key.extend(u64::MAX.to_le_bytes());
        assert!(GgufSummary::parse(Cursor::new(long_key), 32).is_err());

        let (full, len) = tiny().build();
        for cut in 0..full.len() {
            assert!(GgufSummary::parse(Cursor::new(&full[..cut]), len).is_err());
        }
    }

    #[test]
    fn split_models_expand_to_every_shard() {
        let p = shard_paths(Path::new("/m/big-00002-of-00003.gguf"));
        assert_eq!(
            p,
            [1, 2, 3].map(|i| PathBuf::from(format!("/m/big-0000{i}-of-00003.gguf")))
        );
        for single in [
            "/m/big.gguf",
            "/m/a-1-of-2.gguf",
            "/m/x-00001-of-99999.gguf",
        ] {
            assert_eq!(shard_paths(Path::new(single)), [PathBuf::from(single)]);
        }
    }

    #[test]
    fn shards_are_summed() {
        let dir = tempfile::tempdir().unwrap();
        let shape = Builder::new()
            .num("block_count", 1)
            .num("embedding_length", 64)
            .num("attention.head_count", 4)
            .tensor("blk.0.a.weight", 64);
        for (i, b) in [shape, Builder::new().tensor("output.weight", 96)]
            .into_iter()
            .enumerate()
        {
            let (bytes, len) = b.build();
            let path = dir.path().join(format!("m-0000{}-of-00002.gguf", i + 1));
            std::fs::write(&path, bytes).unwrap();
            File::options()
                .write(true)
                .open(&path)
                .unwrap()
                .set_len(len)
                .unwrap();
        }
        let g = GgufSummary::read(&dir.path().join("m-00001-of-00002.gguf")).unwrap();
        assert_eq!(g.footprint(&plan()).unwrap().weights, 160);
    }

    /// Set `FLARION_TEST_GGUF` to a real model to print its plan next to the
    /// buffer sizes llama.cpp logs on load.
    #[test]
    fn real_model_when_provided() {
        let Ok(path) = std::env::var("FLARION_TEST_GGUF") else {
            return;
        };
        let g = GgufSummary::read(Path::new(&path)).unwrap();
        let mut p = plan();
        p.context_size = 8192;
        p.ubatch = 512;
        let f = g.footprint(&p).unwrap();
        let mb = |b: u64| b as f64 / (1 << 20) as f64;
        println!(
            "weights={:.2} kv={:.2} compute={:.2} layers={:?}",
            mb(f.weights),
            mb(f.kv),
            mb(f.compute),
            g.layer_count()
        );
    }

    #[test]
    fn keeps_chat_templates_and_prefers_the_one_for_tools() {
        let parse = |b: Builder| {
            let (bytes, len) = b.build();
            GgufSummary::parse(Cursor::new(bytes), len).unwrap()
        };
        assert_eq!(parse(Builder::new()).tool_template(), None);
        let long = "x".repeat(100_000);
        let one = Builder::new().text(TEMPLATE_KEY, &long);
        assert_eq!(parse(one).tool_template(), Some(long.as_str()));
        let two = Builder::new()
            .text("tokenizer.chat_template.tool_use", "tools")
            .text(TEMPLATE_KEY, "plain");
        assert_eq!(parse(two).tool_template(), Some("tools"));
    }
}
