//! Python bindings for turbotoken, exposed as `turbotoken._turbotoken`.
//!
//! The API mirrors `tiktoken.Encoding` (same method names, arguments and
//! special-token rules), plus `encode_docs` for corpora: one call encodes a
//! whole `<|endoftext|>`-separated dataset on all cores and returns numpy
//! arrays.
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
use turbotoken::{ENDOFTEXT, ENDOFTEXT_ID, Tokenizer};

/// Inputs shorter than this are encoded without releasing the GIL.
const DETACH_MIN: usize = 4096;
/// Inputs at least this long use the multi-threaded encoder (same output).
const PARALLEL_MIN: usize = 256 * 1024;
const N_VOCAB: u32 = ENDOFTEXT_ID + 1;
const NAMES: [&str; 2] = ["gpt2", "r50k_base"];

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

fn check_tokens(tokens: &[u32]) -> PyResult<()> {
    match tokens.iter().find(|&&t| t >= N_VOCAB) {
        Some(t) => Err(PyKeyError::new_err(format!("Invalid token for decoding: {t}"))),
        None => Ok(()),
    }
}

/// Resolves tiktoken's `allowed_special` / `disallowed_special` arguments for
/// the one special token, into (encode `<|endoftext|>` as a special token,
/// raise if it appears in the text).
fn special_rules(allowed: Option<&Bound<'_, PyAny>>, disallowed: Option<&Bound<'_, PyAny>>) -> PyResult<(bool, bool)> {
    fn has_eot(arg: &Bound<'_, PyAny>, what: &str) -> PyResult<bool> {
        if let Ok(s) = arg.cast::<PyString>() {
            return match s.to_str()? {
                "all" => Ok(true),
                _ => Err(PyTypeError::new_err(format!("{what} must be \"all\" or a collection of strings"))),
            };
        }
        arg.contains(ENDOFTEXT)
    }
    let allow = match allowed {
        Some(a) => has_eot(a, "allowed_special")?,
        None => false,
    };
    // tiktoken: the default "all" means every special token not allowed.
    let forbid = match disallowed {
        Some(d) if d.cast::<PyString>().is_err() => has_eot(d, "disallowed_special")?,
        Some(d) => has_eot(d, "disallowed_special")? && !allow,
        None => !allow,
    };
    Ok((allow, forbid))
}

fn disallowed_error() -> PyErr {
    let t = format!("{ENDOFTEXT:?}").replace('"', "'");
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

/// `encode(text, allowed_special="all")`: documents between special tokens are
/// independent, so large inputs go through the parallel document encoder.
fn with_special(tok: &Tokenizer, text: &str) -> Vec<u32> {
    if text.len() < PARALLEL_MIN {
        return tok.encode_with_special(text);
    }
    let b = tok.encode_docs_parallel(text, ENDOFTEXT);
    let mut out = Vec::with_capacity(b.tokens.len() + b.len());
    for i in 0..b.len() {
        if i > 0 {
            out.push(ENDOFTEXT_ID);
        }
        out.extend_from_slice(b.doc(i));
    }
    out
}

fn vocab_index(tok: &Tokenizer) -> &'static HashMap<Vec<u8>, u32> {
    static INDEX: OnceLock<HashMap<Vec<u8>, u32>> = OnceLock::new();
    INDEX.get_or_init(|| (0..N_VOCAB).map(|id| (tok.token_bytes(id).to_vec(), id)).collect())
}

/// A GPT-2 (`r50k_base`) encoding. Drop-in for `tiktoken.get_encoding("gpt2")`.
#[pyclass(frozen, module = "turbotoken")]
struct Encoding {
    tok: &'static Tokenizer,
}

#[pymethods]
impl Encoding {
    #[getter]
    fn name(&self) -> &'static str {
        "gpt2"
    }

    /// Number of tokens, including `<|endoftext|>` (50257).
    #[getter]
    fn n_vocab(&self) -> u32 {
        N_VOCAB
    }

    #[getter]
    fn max_token_value(&self) -> u32 {
        ENDOFTEXT_ID
    }

    #[getter]
    fn eot_token(&self) -> u32 {
        ENDOFTEXT_ID
    }

    #[getter]
    fn special_tokens_set<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyFrozenSet>> {
        PyFrozenSet::new(py, [ENDOFTEXT])
    }

    /// Encode ignoring special tokens (`<|endoftext|>` is ordinary text).
    fn encode_ordinary(&self, py: Python<'_>, text: &Bound<'_, PyString>) -> PyResult<Vec<u32>> {
        let text = utf8(text)?;
        let text = text.to_str()?;
        let tok = self.tok;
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
        let tok = self.tok;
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
        let (allow, forbid) = special_rules(allowed_special, disallowed_special)?;
        let owned = text.iter().map(utf8).collect::<PyResult<Vec<_>>>()?;
        let texts = owned.iter().map(|s| s.to_str()).collect::<PyResult<Vec<&str>>>()?;
        if forbid && texts.iter().any(|s| s.contains(ENDOFTEXT)) {
            return Err(disallowed_error());
        }
        let tok = self.tok;
        let total: usize = texts.iter().map(|s| s.len()).sum();
        Ok(maybe_detach(py, total, || {
            texts
                .par_iter()
                .map(|s| if allow { tok.encode_with_special(s) } else { tok.encode_ordinary(s) })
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
    /// not valid UTF-8. `parallel=False` encodes on the calling thread.
    #[pyo3(signature = (data, separator = ENDOFTEXT, *, parallel = true))]
    fn encode_docs<'py>(
        &self,
        py: Python<'py>,
        data: &Bound<'py, PyAny>,
        separator: &str,
        parallel: bool,
    ) -> PyResult<(Bound<'py, PyArray1<u32>>, Bound<'py, PyArray1<usize>>)> {
        if separator.is_empty() {
            return Err(PyValueError::new_err("separator must not be empty"));
        }
        let tok = self.tok;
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
        let tok = self.tok;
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
        check_tokens(&[token])?;
        Ok(PyBytes::new(py, self.tok.token_bytes(token)))
    }

    fn decode_tokens_bytes<'py>(&self, py: Python<'py>, tokens: &Bound<'py, PyAny>) -> PyResult<Vec<Bound<'py, PyBytes>>> {
        with_tokens(tokens, |t| {
            check_tokens(t)?;
            Ok(t.iter().map(|&id| PyBytes::new(py, self.tok.token_bytes(id))).collect())
        })
    }

    /// The id of a single token given as `str` or `bytes` (`KeyError` if it is not one).
    fn encode_single_token(&self, text_or_bytes: &Bound<'_, PyAny>) -> PyResult<u32> {
        with_bytes(text_or_bytes, |b, _| {
            vocab_index(self.tok)
                .get(b)
                .copied()
                .ok_or_else(|| PyKeyError::new_err(PyBytes::new(text_or_bytes.py(), b).unbind()))
        })
    }

    fn __repr__(&self) -> &'static str {
        "<Encoding 'gpt2'>"
    }

    /// Pickles as a reference to the shared encoding (e.g. for DataLoader workers).
    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<(Bound<'py, PyAny>, (&'static str,))> {
        Ok((py.import("turbotoken")?.getattr("get_encoding")?, ("gpt2",)))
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
        let (allow, forbid) = special_rules(allowed, disallowed)?;
        let text = utf8(text)?;
        let text = text.to_str()?;
        let tok = self.tok;
        maybe_detach(py, text.len(), || {
            if forbid && text.contains(ENDOFTEXT) {
                return Err(());
            }
            Ok(if allow { with_special(tok, text) } else { ordinary(tok, text) })
        })
        .map_err(|()| disallowed_error())
    }

    fn decode_vec(&self, py: Python<'_>, tokens: &Bound<'_, PyAny>) -> PyResult<Vec<u8>> {
        let tok = self.tok;
        with_tokens(tokens, |t| {
            check_tokens(t)?;
            Ok(maybe_detach(py, t.len(), || tok.decode_bytes(t)))
        })
    }
}

/// The encoding named `encoding_name`: `"gpt2"` or `"r50k_base"` (the same vocabulary).
#[pyfunction]
fn get_encoding(encoding_name: &str) -> PyResult<Encoding> {
    if !NAMES.contains(&encoding_name) {
        return Err(PyValueError::new_err(format!(
            "Unknown encoding {encoding_name:?}; turbotoken supports {NAMES:?}"
        )));
    }
    Ok(Encoding { tok: Tokenizer::gpt2() })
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
