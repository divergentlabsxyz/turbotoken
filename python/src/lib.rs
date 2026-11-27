//! Python bindings for turbotoken, exposed as `turbotoken._turbotoken`.
//!
//! The API mirrors `tiktoken.Encoding` (same method names, arguments and
//! special-token rules), plus `encode_docs` for corpora: one call encodes a
//! whole `<|endoftext|>`-separated dataset on all cores and returns numpy
//! arrays. Encodings: GPT-2 (`gpt2` = `r50k_base`) and DeepSeek-V3
//! (`deepseek_v3`).
//!
//! * `str`, `bytes` and any C-contiguous byte buffer (`mmap`, `bytearray`,
//!   `memoryview`, numpy `uint8`) are read in place, without a copy.
//! * The GIL is released while encoding (except for tiny inputs, where
//!   re-acquiring it would cost more than the work).
//! * numpy outputs take ownership of the Rust buffers, without a copy.

use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyKeyError, PyOverflowError, PyTypeError, PyValueError};
use pyo3::marker::Ungil;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyFrozenSet, PyString};
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::OnceLock;
use turbotoken::{DEEPSEEK_EOS, DEEPSEEK_EOS_ID, ENDOFTEXT, ENDOFTEXT_ID, Tokenizer};

/// Inputs shorter than this are encoded without releasing the GIL.
const DETACH_MIN: usize = 4096;
/// Inputs at least this long use the multi-threaded encoder (same output).
const PARALLEL_MIN: usize = 256 * 1024;
const NAMES: [&str; 3] = ["gpt2", "r50k_base", "deepseek_v3"];

/// One of the built-in encodings.
struct Info {
    name: &'static str,
    tok: &'static Tokenizer,
    /// End-of-text token: tiktoken's `eot_token`, and `encode_docs`'s default separator.
    eot: u32,
    eot_str: &'static str,
    n_vocab: u32,
    /// Special token string -> id.
    special: HashMap<String, u32>,
    /// All tokens (bytes -> id), for `encode_single_token`, built on first use.
    index: OnceLock<HashMap<Vec<u8>, u32>>,
}

fn info(name: &str) -> Option<&'static Info> {
    fn make(name: &'static str, tok: &'static Tokenizer, eot: u32, eot_str: &'static str) -> Info {
        let special = tok
            .special_tokens()
            .iter()
            .map(|(b, id)| (String::from_utf8(b.clone()).expect("special tokens are UTF-8"), *id))
            .collect();
        Info { name, tok, eot, eot_str, n_vocab: tok.vocab_size() as u32, special, index: OnceLock::new() }
    }
    static GPT2: OnceLock<Info> = OnceLock::new();
    static DS: OnceLock<Info> = OnceLock::new();
    match name {
        "gpt2" | "r50k_base" => Some(GPT2.get_or_init(|| make("gpt2", Tokenizer::gpt2(), ENDOFTEXT_ID, ENDOFTEXT))),
        "deepseek_v3" => {
            Some(DS.get_or_init(|| make("deepseek_v3", Tokenizer::deepseek_v3(), DEEPSEEK_EOS_ID, DEEPSEEK_EOS)))
        }
        _ => None,
    }
}

/// A set of special-token ids.
enum Sel {
    Nothing,
    All,
    Ids(Vec<u32>),
}

impl Sel {
    fn has(&self, id: u32) -> bool {
        match self {
            Sel::Nothing => false,
            Sel::All => true,
            Sel::Ids(v) => v.binary_search(&id).is_ok(),
        }
    }
    fn is_empty(&self) -> bool {
        matches!(self, Sel::Nothing) || matches!(self, Sel::Ids(v) if v.is_empty())
    }
}

/// Resolved `allowed_special` / `disallowed_special`.
struct Rules {
    /// Special tokens encoded as such.
    allow: Sel,
    /// Special tokens whose presence raises.
    forbid: Sel,
    /// Other strings whose presence raises (tiktoken accepts any string in
    /// `disallowed_special`).
    forbid_text: Vec<String>,
}

fn maybe_detach<T: Ungil, F: Ungil + FnOnce() -> T>(py: Python<'_>, len: usize, f: F) -> T {
    if len >= DETACH_MIN { py.detach(f) } else { f() }
}

/// A `str` argument as UTF-8. Like tiktoken, lone surrogates (which have no
/// UTF-8 form) are replaced with U+FFFD instead of raising.
fn utf8<'py>(s: &Bound<'py, PyString>) -> PyResult<Bound<'py, PyString>> {
    if s.to_str().is_ok() {
        return Ok(s.clone());
    }
    let fixed = s.call_method1("encode", ("utf-16", "surrogatepass"))?.call_method1("decode", ("utf-16", "replace"))?;
    Ok(fixed.cast_into::<PyString>()?)
}

/// Calls `f(bytes, is_str)` with a borrowed view of `data`, which may be a
/// `str`, `bytes` or any object exporting a C-contiguous byte buffer. The
/// buffer must not be mutated while `f` runs.
fn with_bytes<R>(data: &Bound<'_, PyAny>, f: impl FnOnce(&[u8], bool) -> PyResult<R>) -> PyResult<R> {
    if let Ok(s) = data.cast::<PyString>() {
        return f(utf8(s)?.to_str()?.as_bytes(), true);
    }
    if let Ok(b) = data.cast::<PyBytes>() {
        return f(b.as_bytes(), false);
    }
    let buf = PyBuffer::<u8>::get(data).map_err(|_| {
        PyTypeError::new_err(format!(
            "expected str, bytes or a buffer of bytes (e.g. mmap, bytearray), got {}",
            data.get_type().name().map(|n| n.to_string()).unwrap_or_default()
        ))
    })?;
    if !buf.is_c_contiguous() {
        return Err(PyValueError::new_err("buffer must be C-contiguous"));
    }
    let len = buf.len_bytes();
    let bytes: &[u8] = if len == 0 {
        &[]
    } else {
        // SAFETY: the buffer export stays alive (and pinned) until `buf` drops
        // at the end of this function; it is `len` readable bytes.
        unsafe { std::slice::from_raw_parts(buf.buf_ptr() as *const u8, len) }
    };
    f(bytes, false)
}

/// Token ids from a list/sequence of ints or a numpy array. `uint32` arrays
/// are read in place; other integer dtypes are converted in one pass.
fn with_tokens<R>(tokens: &Bound<'_, PyAny>, f: impl FnOnce(&[u32]) -> PyResult<R>) -> PyResult<R> {
    if let Ok(arr) = tokens.extract::<PyReadonlyArray1<'_, u32>>() {
        if let Ok(s) = arr.as_slice() {
            return f(s);
        }
    }
    fn convert<T: numpy::Element + Copy + TryInto<u32>>(tokens: &Bound<'_, PyAny>) -> Option<PyResult<Vec<u32>>> {
        let arr = tokens.extract::<PyReadonlyArray1<'_, T>>().ok()?;
        let s = arr.as_slice().ok()?;
        Some(
            s.iter()
                .map(|&t| t.try_into().map_err(|_| PyOverflowError::new_err("token id out of range for an unsigned 32-bit int")))
                .collect(),
        )
    }
    let v = match convert::<i64>(tokens)
        .or_else(|| convert::<i32>(tokens))
        .or_else(|| convert::<u16>(tokens))
        .or_else(|| convert::<u64>(tokens))
    {
        Some(v) => v?,
        None => tokens.extract()?,
    };
    f(&v)
}

fn check_tokens(info: &Info, tokens: &[u32]) -> PyResult<()> {
    match tokens.iter().find(|&&t| t >= info.n_vocab) {
        Some(t) => Err(PyKeyError::new_err(format!("Invalid token for decoding: {t}"))),
        None => Ok(()),
    }
}

/// Resolves tiktoken's `allowed_special` / `disallowed_special` arguments.
fn special_rules(info: &Info, allowed: Option<&Bound<'_, PyAny>>, disallowed: Option<&Bound<'_, PyAny>>) -> PyResult<Rules> {
    /// `None` for "all", else the strings of the collection.
    fn strings(arg: &Bound<'_, PyAny>, what: &str) -> PyResult<Option<Vec<String>>> {
        if let Ok(s) = arg.cast::<PyString>() {
            return match s.to_str()? {
                "all" => Ok(None),
                _ => Err(PyTypeError::new_err(format!("{what} must be \"all\" or a collection of strings"))),
            };
        }
        Ok(Some(arg.try_iter()?.map(|x| x?.extract::<String>()).collect::<PyResult<_>>()?))
    }
    let ids = |v: &[String]| {
        let mut ids: Vec<u32> = v.iter().filter_map(|s| info.special.get(s).copied()).collect();
        ids.sort_unstable();
        ids.dedup();
        ids
    };
    let allow = match allowed {
        None => Sel::Nothing,
        Some(a) => match strings(a, "allowed_special")? {
            None => Sel::All,
            Some(v) => Sel::Ids(ids(&v)),
        },
    };
    let mut forbid_text = Vec::new();
    // tiktoken: the default "all" means every special token not allowed.
    let forbid = match disallowed.map(|d| strings(d, "disallowed_special")).transpose()?.flatten() {
        None => match &allow {
            Sel::Nothing => Sel::All,
            Sel::All => Sel::Nothing,
            Sel::Ids(a) => Sel::Ids(info.special.values().copied().filter(|id| a.binary_search(id).is_err()).collect()),
        },
        Some(v) => {
            forbid_text = v.iter().filter(|s| !s.is_empty() && !info.special.contains_key(*s)).cloned().collect();
            Sel::Ids(ids(&v))
        }
    };
    let forbid = match forbid {
        Sel::Ids(mut v) => {
            v.sort_unstable();
            Sel::Ids(v)
        }
        f => f,
    };
    Ok(Rules { allow, forbid, forbid_text })
}

/// The first disallowed special token (or string) in `text`, if any.
fn find_disallowed(info: &Info, rules: &Rules, text: &str) -> Option<String> {
    if !rules.forbid.is_empty() {
        if let Some((i, len, _)) = info.tok.find_special(text, &|id| rules.forbid.has(id)) {
            return Some(text[i..i + len].to_string());
        }
    }
    rules.forbid_text.iter().find(|s| text.contains(s.as_str())).cloned()
}

fn disallowed_error(token: &str) -> PyErr {
    let t = format!("{token:?}").replace('"', "'");
    PyValueError::new_err(format!(
        "Encountered text corresponding to disallowed special token {t}.\n\
         If you want this text to be encoded as a special token, pass it to `allowed_special`, \
         e.g. `allowed_special={{{t}, ...}}`.\n\
         If you want this text to be encoded as normal text, disable the check for this token by \
         passing `disallowed_special=(enc.special_tokens_set - {{{t}}})`.\n\
         To disable this check for all special tokens, pass `disallowed_special=()`.\n"
    ))
}

fn ordinary(tok: &Tokenizer, text: &str) -> Vec<u32> {
    if text.len() >= PARALLEL_MIN { tok.encode_ordinary_parallel(text) } else { tok.encode_ordinary(text) }
}

/// Encode recognising the special tokens `allow` accepts. Text between
/// special tokens is independent, so large inputs are encoded in parallel:
/// as `separator`-joined documents when the only special token is the
/// separator (GPT-2), else segment by segment.
fn with_special(info: &Info, text: &str, allow: &Sel) -> Vec<u32> {
    let tok = info.tok;
    if text.len() < PARALLEL_MIN {
        return tok.encode_with_allowed_special(text, &|id| allow.has(id));
    }
    if info.special.len() == 1 && allow.has(info.eot) {
        let b = tok.encode_docs_parallel(text, info.eot_str);
        let mut out = Vec::with_capacity(b.tokens.len() + b.len());
        for i in 0..b.len() {
            if i > 0 {
                out.push(info.eot);
            }
            out.extend_from_slice(b.doc(i));
        }
        return out;
    }
    let mut segs = Vec::new();
    let mut from = 0;
    while let Some((i, len, id)) = tok.find_special(&text[from..], &|id| allow.has(id)) {
        segs.push((&text[from..from + i], Some(id)));
        from += i + len;
    }
    segs.push((&text[from..], None));
    let parts: Vec<Vec<u32>> = segs.par_iter().map(|(s, _)| ordinary(tok, s)).collect();
    let mut out = Vec::with_capacity(parts.iter().map(|p| p.len() + 1).sum());
    for (p, (_, id)) in parts.iter().zip(&segs) {
        out.extend_from_slice(p);
        out.extend(*id);
    }
    out
}

/// A byte-level BPE encoding: GPT-2 (`r50k_base`) or DeepSeek-V3. Drop-in
/// for `tiktoken.Encoding`.
#[pyclass(frozen, module = "turbotoken")]
struct Encoding {
    info: &'static Info,
}

#[pymethods]
impl Encoding {
    #[getter]
    fn name(&self) -> &'static str {
        self.info.name
    }

    /// Number of tokens, including special tokens (GPT-2: 50257, DeepSeek-V3: 128815).
    #[getter]
    fn n_vocab(&self) -> u32 {
        self.info.n_vocab
    }

    #[getter]
    fn max_token_value(&self) -> u32 {
        self.info.n_vocab - 1
    }

    /// End-of-text token: `<|endoftext|>` (50256) or DeepSeek's `<｜end▁of▁sentence｜>` (1).
    #[getter]
    fn eot_token(&self) -> u32 {
        self.info.eot
    }

    #[getter]
    fn special_tokens_set<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyFrozenSet>> {
        PyFrozenSet::new(py, self.info.special.keys())
    }

    /// Encode ignoring special tokens (`<|endoftext|>` is ordinary text).
    fn encode_ordinary(&self, py: Python<'_>, text: &Bound<'_, PyString>) -> PyResult<Vec<u32>> {
        let text = utf8(text)?;
        let text = text.to_str()?;
        let tok = self.info.tok;
        Ok(maybe_detach(py, text.len(), || ordinary(tok, text)))
    }

    /// Encode with tiktoken's special-token rules: by default the text may not
    /// contain `<|endoftext|>` (raises `ValueError`); pass
    /// `allowed_special="all"` (or `{"<|endoftext|>"}`) to encode it as the
    /// special token, or `disallowed_special=()` to encode it as text.
    #[pyo3(signature = (text, *, allowed_special = None, disallowed_special = None))]
    fn encode(
        &self,
        py: Python<'_>,
        text: &Bound<'_, PyString>,
        allowed_special: Option<&Bound<'_, PyAny>>,
        disallowed_special: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<u32>> {
        self.encode_impl(py, text, allowed_special, disallowed_special)
    }

    /// [`encode`] returning a numpy `uint32` array.
    #[pyo3(signature = (text, *, allowed_special = None, disallowed_special = None))]
    fn encode_to_numpy<'py>(
        &self,
        py: Python<'py>,
        text: &Bound<'_, PyString>,
        allowed_special: Option<&Bound<'_, PyAny>>,
        disallowed_special: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Bound<'py, PyArray1<u32>>> {
        Ok(PyArray1::from_vec(py, self.encode_impl(py, text, allowed_special, disallowed_special)?))
    }

    /// Encode many texts in parallel (ignoring special tokens). `num_threads`
    /// is accepted for tiktoken compatibility and ignored: turbotoken uses its
    /// global thread pool (size it with `RAYON_NUM_THREADS`).
    #[pyo3(signature = (text, *, num_threads = None))]
    fn encode_ordinary_batch(
        &self,
        py: Python<'_>,
        text: Vec<Bound<'_, PyString>>,
        num_threads: Option<usize>,
    ) -> PyResult<Vec<Vec<u32>>> {
        let _ = num_threads;
        let owned = text.iter().map(utf8).collect::<PyResult<Vec<_>>>()?;
        let texts = owned.iter().map(|s| s.to_str()).collect::<PyResult<Vec<&str>>>()?;
        let tok = self.info.tok;
        let total: usize = texts.iter().map(|s| s.len()).sum();
        Ok(maybe_detach(py, total, || texts.par_iter().map(|s| tok.encode_ordinary(s)).collect()))
    }

    /// [`encode`] over many texts in parallel. `num_threads` is ignored (see
    /// [`encode_ordinary_batch`]).
    #[pyo3(signature = (text, *, num_threads = None, allowed_special = None, disallowed_special = None))]
    fn encode_batch(
        &self,
        py: Python<'_>,
        text: Vec<Bound<'_, PyString>>,
        num_threads: Option<usize>,
        allowed_special: Option<&Bound<'_, PyAny>>,
        disallowed_special: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<Vec<u32>>> {
        let _ = num_threads;
        let info = self.info;
        let rules = special_rules(info, allowed_special, disallowed_special)?;
        let owned = text.iter().map(utf8).collect::<PyResult<Vec<_>>>()?;
        let texts = owned.iter().map(|s| s.to_str()).collect::<PyResult<Vec<&str>>>()?;
        if let Some(t) = texts.iter().find_map(|s| find_disallowed(info, &rules, s)) {
            return Err(disallowed_error(&t));
        }
        let tok = info.tok;
        let total: usize = texts.iter().map(|s| s.len()).sum();
        Ok(maybe_detach(py, total, || {
            texts
                .par_iter()
                .map(|s| {
                    if rules.allow.is_empty() {
                        tok.encode_ordinary(s)
                    } else {
                        tok.encode_with_allowed_special(s, &|id| rules.allow.has(id))
                    }
                })
                .collect()
        }))
    }

    /// Encode a corpus of documents joined by `separator`, on all cores.
    ///
    /// `data` is a `str`, `bytes`, or any byte buffer (`mmap.mmap`,
    /// `bytearray`, `memoryview`, numpy `uint8`), read in place. Documents are
    /// exactly `data.split(separator)`; the separator is not encoded. Returns
    /// `(tokens, offsets)`: a `uint32` array of all tokens back to back and a
    /// `uint64` array of `n_docs + 1` offsets, so document `i` is
    /// `tokens[offsets[i]:offsets[i + 1]]`. Raises `ValueError` if bytes are
    /// not valid UTF-8. `parallel=False` encodes on the calling thread. The
    /// default separator is the end-of-text token (`<|endoftext|>`, or
    /// `<｜end▁of▁sentence｜>` for DeepSeek). Other special tokens in the
    /// documents are encoded as ordinary text.
    #[pyo3(signature = (data, separator = None, *, parallel = true))]
    fn encode_docs<'py>(
        &self,
        py: Python<'py>,
        data: &Bound<'py, PyAny>,
        separator: Option<&str>,
        parallel: bool,
    ) -> PyResult<(Bound<'py, PyArray1<u32>>, Bound<'py, PyArray1<usize>>)> {
        let separator = separator.unwrap_or(self.info.eot_str);
        if separator.is_empty() {
            return Err(PyValueError::new_err("separator must not be empty"));
        }
        let tok = self.info.tok;
        let batch = with_bytes(data, |bytes, is_str| {
            maybe_detach(py, bytes.len(), || {
                if is_str {
                    // SAFETY: the bytes of a Python str's UTF-8 view.
                    let s = unsafe { std::str::from_utf8_unchecked(bytes) };
                    Ok(if parallel { tok.encode_docs_parallel(s, separator) } else { tok.encode_docs(s, separator) })
                } else if parallel {
                    tok.encode_docs_parallel_bytes(bytes, separator)
                } else {
                    tok.encode_docs_bytes(bytes, separator)
                }
            })
            .map_err(|e| PyValueError::new_err(format!("input is not valid UTF-8: {e}")))
        })?;
        Ok((PyArray1::from_vec(py, batch.tokens), PyArray1::from_vec(py, batch.offsets)))
    }

    /// Number of tokens `encode_ordinary(text)` returns, without building them.
    fn count(&self, py: Python<'_>, text: &Bound<'_, PyString>) -> PyResult<usize> {
        let text = utf8(text)?;
        let text = text.to_str()?;
        let tok = self.info.tok;
        Ok(maybe_detach(py, text.len(), || tok.count_parallel(text)))
    }

    /// Decode to `str`; `errors` is passed to `bytes.decode` for invalid UTF-8.
    #[pyo3(signature = (tokens, errors = "replace"))]
    fn decode<'py>(&self, py: Python<'py>, tokens: &Bound<'py, PyAny>, errors: &str) -> PyResult<Bound<'py, PyAny>> {
        let bytes = self.decode_vec(py, tokens)?;
        match std::str::from_utf8(&bytes) {
            Ok(s) => Ok(PyString::new(py, s).into_any()),
            Err(_) => PyBytes::new(py, &bytes).call_method1("decode", ("utf-8", errors)),
        }
    }

    fn decode_bytes<'py>(&self, py: Python<'py>, tokens: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyBytes>> {
        Ok(PyBytes::new(py, &self.decode_vec(py, tokens)?))
    }

    fn decode_single_token_bytes<'py>(&self, py: Python<'py>, token: u32) -> PyResult<Bound<'py, PyBytes>> {
        check_tokens(self.info, &[token])?;
        Ok(PyBytes::new(py, self.info.tok.token_bytes(token)))
    }

    fn decode_tokens_bytes<'py>(&self, py: Python<'py>, tokens: &Bound<'py, PyAny>) -> PyResult<Vec<Bound<'py, PyBytes>>> {
        with_tokens(tokens, |t| {
            check_tokens(self.info, t)?;
            Ok(t.iter().map(|&id| PyBytes::new(py, self.info.tok.token_bytes(id))).collect())
        })
    }

    /// The id of a single token given as `str` or `bytes` (`KeyError` if it is not one).
    fn encode_single_token(&self, text_or_bytes: &Bound<'_, PyAny>) -> PyResult<u32> {
        let info = self.info;
        let index =
            info.index.get_or_init(|| (0..info.n_vocab).map(|id| (info.tok.token_bytes(id).to_vec(), id)).collect());
        with_bytes(text_or_bytes, |b, _| {
            index.get(b).copied().ok_or_else(|| PyKeyError::new_err(PyBytes::new(text_or_bytes.py(), b).unbind()))
        })
    }

    fn __repr__(&self) -> String {
        format!("<Encoding '{}'>", self.info.name)
    }

    /// Pickles as a reference to the shared encoding (e.g. for DataLoader workers).
    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<(Bound<'py, PyAny>, (&'static str,))> {
        Ok((py.import("turbotoken")?.getattr("get_encoding")?, (self.info.name,)))
    }
}

impl Encoding {
    fn encode_impl(
        &self,
        py: Python<'_>,
        text: &Bound<'_, PyString>,
        allowed: Option<&Bound<'_, PyAny>>,
        disallowed: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<u32>> {
        let info = self.info;
        let rules = special_rules(info, allowed, disallowed)?;
        let text = utf8(text)?;
        let text = text.to_str()?;
        maybe_detach(py, text.len(), || {
            if let Some(t) = find_disallowed(info, &rules, text) {
                return Err(t);
            }
            Ok(if rules.allow.is_empty() { ordinary(info.tok, text) } else { with_special(info, text, &rules.allow) })
        })
        .map_err(|t| disallowed_error(&t))
    }

    fn decode_vec(&self, py: Python<'_>, tokens: &Bound<'_, PyAny>) -> PyResult<Vec<u8>> {
        let tok = self.info.tok;
        with_tokens(tokens, |t| {
            check_tokens(self.info, t)?;
            Ok(maybe_detach(py, t.len(), || tok.decode_bytes(t)))
        })
    }
}

/// The encoding named `encoding_name`: `"gpt2"` or `"r50k_base"` (the same
/// vocabulary), or `"deepseek_v3"`.
#[pyfunction]
fn get_encoding(py: Python<'_>, encoding_name: &str) -> PyResult<Encoding> {
    // The first use of an encoding builds its tables (~100 ms for DeepSeek).
    match py.detach(|| info(encoding_name)) {
        Some(info) => Ok(Encoding { info }),
        None => Err(PyValueError::new_err(format!("Unknown encoding {encoding_name:?}; turbotoken supports {NAMES:?}"))),
    }
}

#[pyfunction]
fn list_encoding_names() -> Vec<&'static str> {
    NAMES.to_vec()
}

#[pymodule(gil_used = false)]
fn _turbotoken(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Encoding>()?;
    m.add_function(wrap_pyfunction!(get_encoding, m)?)?;
    m.add_function(wrap_pyfunction!(list_encoding_names, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
