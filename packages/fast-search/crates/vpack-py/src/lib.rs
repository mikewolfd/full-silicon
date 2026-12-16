//! Single-crossing, bounded dense queries on immutable archive handles.
use pyo3::{exceptions::PyValueError, prelude::*, types::PyBytes};
use rayon::{ThreadPool, ThreadPoolBuilder, prelude::*};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use vpack_core::{VpackCodec, VpackError, VpackIndex, native, topk::AllowBitset};

fn invalid(e: &VpackError) -> PyErr {
    PyValueError::new_err(e.to_string())
}

// available_parallelism accounts for CPU affinity and Linux cgroup quotas.
fn worker_limit(request: usize) -> usize {
    let available = std::thread::available_parallelism().map_or(1, usize::from);
    ["OMP_NUM_THREADS", "RAYON_NUM_THREADS"]
        .iter()
        .filter_map(|key| {
            std::env::var(key)
                .ok()?
                .split(',')
                .next()?
                .trim()
                .parse::<usize>()
                .ok()
        })
        .filter(|&cap| cap > 0)
        .fold(request.min(4).min(available), usize::min)
}

#[derive(Debug)]
#[pyclass(frozen)]
struct Index {
    core: VpackIndex,
    scalar: bool,
    pool: Option<ThreadPool>,
    has_rerank: bool,
}

#[pymethods]
impl Index {
    #[new]
    fn new(
        py: Python<'_>,
        data: &[u8],
        sidecar: Option<&[u8]>,
        backend: &str,
        max_threads: usize,
    ) -> PyResult<Self> {
        let scalar = match backend {
            "auto" => false,
            "scalar" => true,
            "avx2" | "neon" => backend != native::backend(),
            _ => return Err(PyValueError::new_err("expected auto, scalar, neon or avx2")),
        };
        let mut index = py
            .detach(|| VpackIndex::from_vpack_bytes(data, sidecar))
            .map_err(|e| invalid(&e))?;
        index.use_python_shortlists();
        let header = index.header().expect("loaded from vpack");
        if header.multi_vector
            || !matches!(
                header.codec,
                VpackCodec::Osq2b | VpackCodec::Osq4b | VpackCodec::Pq4dC16
            )
        {
            return Err(PyValueError::new_err(
                "requires a dense OSQ or PQ4D archive",
            ));
        }
        if header.codec == VpackCodec::Pq4dC16 && !header.sections.contains_key("scale_bias_f16") {
            return Err(PyValueError::new_err("PQ4D requires scale_bias_f16"));
        }
        if let Some(tag) = header.vector_space.as_deref()
            && (tag != "emb2_q512_qr_v1" || index.input_dim() != 512)
        {
            return Err(PyValueError::new_err(
                "unsupported vector space or dimension",
            ));
        }
        let has_rerank = sidecar.is_some()
            || ["rerank_fp16", "rerank_f16", "rerank_p10", "rerank_g9"]
                .iter()
                .any(|k| header.sections.contains_key(*k));
        if max_threads == 0 {
            return Err(PyValueError::new_err("max_threads must be positive"));
        }
        let limit = worker_limit(max_threads);
        let pool = (limit > 1)
            .then(|| py.detach(|| ThreadPoolBuilder::new().num_threads(limit).build()))
            .transpose()
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        Ok(Self {
            core: index,
            scalar,
            pool,
            has_rerank,
        })
    }

    #[getter]
    fn backend(&self) -> &'static str {
        if self.scalar {
            "scalar"
        } else {
            native::backend()
        }
    }

    #[getter]
    fn dim(&self) -> usize {
        self.core.input_dim()
    }

    #[getter]
    fn size(&self) -> usize {
        self.core.num_vectors()
    }

    #[getter]
    fn max_threads(&self) -> usize {
        self.pool
            .as_ref()
            .map_or(1, ThreadPool::current_num_threads)
    }

    #[pyo3(signature = (queries, k, depth, words, query_vector_space=None))]
    fn search<'py>(
        &self,
        py: Python<'py>,
        queries: &[u8],
        k: usize,
        depth: usize,
        words: Option<&[u8]>,
        query_vector_space: Option<&str>,
    ) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>, usize)> {
        if self.core.header().and_then(|h| h.vector_space.as_deref()) != query_vector_space {
            return Err(PyValueError::new_err("Vector space mismatch"));
        }
        if k == 0 || k > self.size() || depth > self.size() {
            return Err(PyValueError::new_err(
                "require 1 <= k <= N and 0 <= rerank_top_r <= N",
            ));
        }
        if depth > 0 && !self.has_rerank {
            return Err(PyValueError::new_err("missing rerank payload"));
        }
        let q: &[f32] = bytemuck::try_cast_slice(queries)
            .map_err(|_err| PyValueError::new_err("expected aligned float32 queries"))?;
        if self.dim() == 0 || q.len() % self.dim() != 0 {
            return Err(PyValueError::new_err("invalid query width"));
        }
        let allow = words
            .map(|raw| {
                let w = bytemuck::try_cast_slice(raw)
                    .map_err(|_err| PyValueError::new_err("expected aligned uint64 bitset"))?;
                AllowBitset::new(w, self.size()).map_err(|e| invalid(&e))
            })
            .transpose()?;
        let count = (q.len() / self.dim())
            .checked_mul(k)
            .ok_or_else(|| PyValueError::new_err("output overflow"))?;
        let score = |row: &[f32], ii: &mut [i32], ss: &mut [f32]| {
            let mut run = || self.core.search(row, k, depth, allow.as_ref(), ii, ss);
            // Dispatch is thread-local. Apply the override on the executing worker.
            if self.scalar {
                native::with_scalar(run)
            } else {
                run()
            }
        };
        // Queries are immutable Python bytes kept alive for this entire call.
        let (ids, scores, peak) = py
            .detach(|| -> Result<_, VpackError> {
                let mut ids = vec![-1i32; count];
                let mut scores = vec![-1e30f32; count];
                let batch = count / k;
                let mut peak = batch.min(1);
                if let Some(pool) = self.pool.as_ref().filter(|_| batch > 1) {
                    let active = AtomicUsize::new(0);
                    let overlap = AtomicUsize::new(0);
                    pool.install(|| {
                        q.par_chunks_exact(self.dim())
                            .zip(ids.par_chunks_exact_mut(k))
                            .zip(scores.par_chunks_exact_mut(k))
                            .try_for_each(|((row, ii), ss)| {
                                overlap.fetch_max(active.fetch_add(1, Relaxed) + 1, Relaxed);
                                let result = score(row, ii, ss);
                                active.fetch_sub(1, Relaxed);
                                result.map(|_| ())
                            })
                    })?;
                    peak = overlap.into_inner();
                } else {
                    for ((row, ii), ss) in q
                        .chunks_exact(self.dim())
                        .zip(ids.chunks_exact_mut(k))
                        .zip(scores.chunks_exact_mut(k))
                    {
                        score(row, ii, ss)?;
                    }
                }
                Ok((ids, scores, peak))
            })
            .map_err(|e| invalid(&e))?;
        Ok((
            PyBytes::new(py, bytemuck::cast_slice(&ids)),
            PyBytes::new(py, bytemuck::cast_slice(&scores)),
            peak,
        ))
    }
}

#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Index>()
}
