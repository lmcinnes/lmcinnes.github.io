---
layout: post
title: "Python doesn't have to be slow"
---

# Python doesn't have to be slow

Dec 7, 2026 · @Leland McInnes

Most people will tell you that Python is slow, and that the only reason it is used for any performance tasks is because it is simply making use of C, C++, or Rust libraries for all of the heavy lifting. But Python doesn't have to be slow. PyNNDescent is an example of a Python library where all of the performance critical code is written in Python, using [Numba](https://numba.pydata.org) for acceleration. PyNNDescent is designed for approximate nearest neighbour search (i.e. vector search), a task where performance truly matters. But it is a pure Python library with all the heavy lifting -- graph construction, search loops, distance computation kernels -- written directly in Python.

Benchmarking PyNNDescent against other leading C++ based vector search libraries via the Vector Index Benchmark for Embeddings (VIBE) suite, PyNNDescent provides faster search on most datasets, and faster index building on all the datasets. I think this provides a good demonstration that, with a little care, Python really can be competitive at some performance critical tasks. The rest of this post is about what "a little care" actually means in practice: what PyNNDescent does, how it compares, and the specific things that let code written in Python run this fast.

## What PyNNDescent does

As a quick introduction, the core task is this: given millions of very high dimensional vectors, find the closest ones to a query vector as fast and as accurately as possible. This is the backbone of semantic search, retrieval for RAG, and various recommender systems. PyNNDescent implements one solution to that problem, based on the venerable "Nearest Neighbour Descent" algorithm. PyNNDescent has always performed reasonably well, but the latest release, version 0.8, brings in a huge amount of further optimization work, particularly around quantization, and dealing with out-of-distribution queries. These changes are enough to put PyNNDescent at the forefront of performance for vector search.

The approach itself is fairly simple to describe. To build an index we start with a rough guess at the nearest neighbours of every point, using random projection trees, and then repeatedly improve that guess using the observation that a neighbour of a neighbour is likely to be a neighbour. After a few rounds of this we have a good approximate k-nearest neighbour graph, which is then pruned down to make it efficient to search. To answer a query we use a tree to find a few good starting points, and then walk the graph, always moving toward points closer to the query, until we can't find anything closer. Every step of that -- the trees, the descent, the pruning, the graph walk -- is code that has to run very fast, millions or billions of times over.

## What "written in Python" means

Given that we are talking about machine-learning and numerical work here, it is worth being clear about what I mean when I say that PyNNDescent is written in Python. A lot of Python libraries in machine learning are either thin wrappers around C++ code, or simply make use of vectorized numpy and PyTorch operations (which are in C, C++ and Fortran) for all the heavy numerical work. That's not the case with PyNNDescent. It uses numpy for holding the data, but it is code written directly in Python that does all the numerical work, and handles the core computations, including the distance kernels. Yes, it uses Numba to compile that, but the code is all directly in Python. There is no C, C++, Cython or Rust anywhere in the package.

## How it compares

The comparison is against libraries in the [VIBE benchmark](https://arxiv.org/abs/2505.17810), which found SymphonyQG and glass to be the top performing implementations, with NGT-QG also among the best graph based methods. All three are heavily optimized C++ with SIMD kernels and quantized distance computations. PAG is a more recent graph index, also in optimized C++, and hnswlib is the most widely used HNSW implementation. These are not easy libraries to beat.

These are my own runs of the VIBE benchmark harness (11 embedding datasets, k=100, single-threaded, on an Intel Xeon Platinum 8370C, an Ice Lake server CPU with AVX-512 VNNI). Since approximate search trades accuracy for speed, the fair way to compare is to fix the accuracy and measure the speed: here that means queries per second at 95% recall, for each library's fastest configuration that reaches that recall. The chart below shows the average over all 11 datasets, relative to the fastest method on each.

![Search speed at 95% recall across 11 VIBE datasets, by library and implementation language](/assets/images/score-0.95-language.png)

The table puts PyNNDescent directly against each of the C++ libraries, with figures averaged (geometric mean) over the datasets:

| vs | Language | PyNNDescent search speed | Datasets where PyNNDescent is faster | Their build time |
| --- | --- | --- | --- | --- |
| glass | C++ | 1.27x faster | 10 / 11 | 2.7x longer |
| PAG | C++ | 1.41x faster | 11 / 11 | 5.4x longer |
| SymphonyQG | C++ | 1.49x faster | 11 / 11 | 4.9x longer |
| NGT-QG | C++ | 3.4x faster | 11 / 11 | 14.8x longer |
| hnswlib | C++ | 3.4x faster | 11 / 11 | 7.7x longer |

The one dataset where PyNNDescent isn't faster is imagenet-clip, where glass is 4% faster. Index building is faster on every dataset, against every library; on the largest dataset, msmarco (8.8 million 1024-dimensional vectors), PyNNDescent builds in 50 minutes, while the others take between 3 and 15 hours. The C++ libraries were built from source, most of them with -march=native, and Numba also compiles for the host CPU, so the comparison should be a fair one.

Build times are where the difference is starkest. The chart below shows the single-threaded build time on each dataset (on a log scale), for each library's fastest configuration at 95% recall, with the datasets ordered by total size.

![Index build time per dataset for each library, log scale](/assets/images/build-time-bars-0.95.png)

The same build times as multiples of the fastest build on each dataset, with the actual times underneath:

![Index build time per dataset as a multiple of the fastest build](/assets/images/build-time-0.95.png)

## How does Python get this fast?

Most of it comes down to the same sort of care you would take writing this in C. Some of what follows arrived with the latest release, but much of it has been part of PyNNDescent for a long time -- even version 0.6 compared well enough with the C++ libraries to surprise some people working in vector search. None of the techniques below are especially exotic, but together they make a big difference, and it is perhaps surprising how much of what you would do in C can be done directly from Python. The code snippets are taken (lightly trimmed) from the PyNNDescent source.

### Profile first, and keep profiling

The single most important habit is measuring where the time actually goes. It is easy to spend days carefully optimizing code that turns out to account for a few percent of the run time, and there is no point in wasting effort Numba compiling, or hand tuning, code that doesn't matter from a performance perspective. Plenty of PyNNDescent is ordinary, uncompiled Python -- checking arguments, setting up parameters, assembling results -- because it runs once per call and costs essentially nothing. The effort goes into the small number of loops that run millions or billions of times.

Just as important, profiling isn't a one-off. Which parts of the code are worth investing time in changes as other parts get polished and run faster: the relative timings shift. A good example in PyNNDescent is the search function itself. For a long time the search was compiled as a closure over each index's data, graph and tree, so that the compiled code could treat those arrays as constants. That made the search loop about as fast as it could be, at the cost of compiling a fresh search function every time an index was prepared. Once the search loop itself was fast, that compile time became one of the most expensive parts of using an index, and for single queries even the microsecond or two that Numba's dispatcher spends working out argument types started to show up. So the search was restructured into functions that are compiled once and cached on disk, using some of the tricks described below to keep them as fast as the closure. None of that would have been worth doing, or even noticed, until everything else was fast.

### Once you've found the hot paths, compile and cache them

All the hot paths are compiled with Numba, using fastmath, and cached to disk so compilation only happens once:

```python
@numba.njit(fastmath=True, cache=True)
def search_dense_sqeuclidean(...):
    ...
```

Smaller helper functions are marked `inline="always"` so that Numba (and LLVM) can see the whole search loop at once and optimize across what would otherwise be function call boundaries.

### Keep Python objects out of the inner loops

It is tempting to use Python's standard tools, like `heapq` with tuples, inside Numba code, and Numba will happily compile it, but you pay for the generality. Instead PyNNDescent re-implements the data structures it needs specifically for Numba. The search frontier, for example, is a min-heap held in a pair of NumPy arrays (one for distances, one for indices), ordered exactly as `heapq` would order the tuples:

```python
@numba.njit(inline="always")
def _seed_push(seed_d, seed_i, n_seeds, d, candidate):
    j = n_seeds
    while j > 0:
        parent = (j - 1) >> 1
        parent_d = seed_d[parent]
        if parent_d < d or (parent_d == d and seed_i[parent] < candidate):
            break
        seed_d[j] = parent_d
        seed_i[j] = seed_i[parent]
        j = parent
    seed_d[j] = d
    seed_i[j] = candidate
    return n_seeds + 1
```

Similarly, the set of vertices already visited during a search is not a Python set, but a bitset packed into a `uint8` array, checked and marked in a single operation:

```python
@numba.njit(inline="always")
def check_and_mark_visited(table, candidate):
    loc = candidate >> 3
    mask = numba.uint8(1 << (candidate & 7))
    was_visited = table[loc] & mask
    table[loc] |= mask
    return was_visited
```

### Careful typing

Numba infers types, which is convenient, but it is easy to end up with values silently promoted to 64-bit integers or floats where 32 bits would do. Explicit type declarations for the hot loop's local variables keep everything at the width you actually want:

```python
@numba.njit(
    inline="always",
    fastmath=True,
    locals={
        "candidate": types.int32,
        "vertex": types.int32,
        "d": types.float32,
        "d_vertex": types.float32,
        "distance_bound": types.float32,
    },
)
def _search_one(...):
    ...
```

### Compute something cheaper, and correct at the end

A search only needs to know which points are closer than others, not exactly how far away they are. So for many metrics PyNNDescent searches using a different, cheaper or better suited quantity that puts points in the same order, and only converts the few final results back to the true distance. Euclidean distance is the simplest case: the search uses squared euclidean distance, saving a square root on every one of the many distance computations, and takes the square root only of the k distances it returns. Cosine and dot distances similarly use transformed versions that suit the search better, corrected at the end. This has been in PyNNDescent for a long time:

```python
fast_distance_alternatives = {
    "euclidean": {"dist": squared_euclidean, "correction": np.sqrt},
    "l2": {"dist": squared_euclidean, "correction": np.sqrt},
    "cosine": {"dist": alternative_cosine, "correction": correct_alternative_cosine},
    "dot": {"dist": alternative_dot, "correction": correct_alternative_cosine},
    ...
}
```

### Tell the compiler what can't change

The more the compiler knows, the better the code it can produce. The closure approach described above worked because the compiled search could treat the index's arrays and its distance function as constants. When the search moved to cached functions, the same information had to be supplied in other ways. The index's arrays are passed as read-only, which lets LLVM assume that writing to the result heaps and the visited bitset can never change them:

```python
def _readonly(array, dtype):
    view = np.ascontiguousarray(array, dtype=dtype).view()
    view.flags.writeable = False
    return view
```

A separate search function is compiled for each distance kernel, so the distance computation is fixed at compile time and can be inlined into the search loop rather than called through a function pointer. And since the argument types are known when the index is prepared, a query calls the compiled entry point for that exact signature directly, skipping the per-call type checking in Numba's dispatcher, which matters when you are answering one small query at a time.

### Lay out memory with the cache in mind

A graph search spends a lot of its time waiting on memory: each step jumps to an essentially random vertex, then reads its list of neighbours, then reads the vectors for each of those neighbours. The search graph is stored as fixed width rows, padded with -1 and aligned so each row starts on a 64-byte cache line. That means the neighbours of a vertex are at a fixed, computable offset, without first having to look up where its row starts. It also means we know exactly what to ask the CPU to prefetch: the search prefetches the data for upcoming candidates before it needs them, so the memory access overlaps with useful work.

The same thinking applies to where the data itself lives. Graph neighbours are close together in the data, but nothing says they will be stored close together in memory: point 17 might have neighbours at rows 400,000 and 2,000,000. So once the graph is built, PyNNDescent renumbers the vertices so that graph neighbours get nearby indices, and reorders the data and graph to match. Older versions used the leaf order of a random projection tree to do this; the current version uses a reverse Cuthill-McKee ordering of the search graph. Either way, the rows a search touches when it expands a vertex tend to sit close together in memory, and more of each cache line fetched is actually useful.

### Parallelism without locks

Building the index is where parallelism pays off, and Numba's `prange` makes parallel loops easy to write. The difficulty is that nearest neighbour descent is all about updating a shared graph: every distance computed might improve the neighbour list of either of the two points involved. Having threads lock neighbour lists to update them would be slow, and letting them update freely would give wrong answers. Instead the work is split into two phases. First, each thread works through its own share of the vertices, computing distances between candidate pairs and writing any promising updates into its own section of a pre-allocated array -- no locks, and no memory allocation inside the parallel loop. Second, the updates are bucketed by the vertex they apply to, and each thread applies only the updates for the vertices it owns. In simplified form, the first phase looks like this:

```python
for t in numba.prange(n_threads):
    idx = 0
    for r in range(rows_per_thread):
        i = t * rows_per_thread + r
        # ... compare pairs of candidate neighbours of vertex i, and for any
        # pair whose distance would improve either point's neighbour list,
        # write (p, q, d) into this thread's slice: update_array[t, idx]
        ...
    n_updates_per_thread[t] = idx
```

This kind of parallelism is very easy to express in Numba, and better still Numba is very good at handling the compilation to optimize these kinds of parallel loops. This means that we can actually have very efficient multi-threaded parallel code directly in Python. The compiled loops also run without holding the GIL, so the threads really do run in parallel.

### Reduce call overhead

For a single query the overhead of calling into compiled code starts to matter. Every array passed to a Numba function gets converted on each call, and a search index involves quite a few arrays. Bundling them into a Numba `structref` means a single query passes one pointer rather than converting each array on every call:

```python
@structref.register
class SearchIndexType(types.StructRef):
    def preprocess_fields(self, fields):
        return tuple((name, types.unliteral(typ)) for name, typ in fields)

class SearchIndex(structref.StructRefProxy):
    pass

structref.define_proxy(SearchIndex, SearchIndexType, ["data", "adjacency", "tree_hyperplanes", ...])
```

### Give the compiler scope to work its magic

Rather than computing distances from the query to candidates one at a time, the search computes them four at a time. Each element of the query is loaded once and used four times, and the four independent sums give LLVM more to work with when vectorizing and scheduling:

```python
@numba.njit(fastmath=True, inline="always", boundscheck=False)
def _four_sqeuclidean(x, data, q0, q1, q2, q3):
    s0 = s1 = s2 = s3 = np.float32(0.0)
    y0, y1, y2, y3 = data[q0], data[q1], data[q2], data[q3]
    for t in range(x.shape[0]):
        xv = x[t]
        e = xv - y0[t]
        s0 += e * e
        e = xv - y1[t]
        s1 += e * e
        e = xv - y2[t]
        s2 += e * e
        e = xv - y3[t]
        s3 += e * e
    return s0, s1, s2, s3
```

The key here is that while Numba is actually an extremely effective optimizing compiler, it only has as much information as you give it -- as we saw above, when telling it what can't change -- and in general it works function by function (which is why the small helper functions are marked for inlining). Ensuring your functions have work blocked into chunks that can be effectively optimized at the compiler stage really matters.

### Emit LLVM instructions directly, still from Python

Sometimes you need something Numba doesn't provide. Numba's `@intrinsic` lets you write a function that generates LLVM IR directly, and it is still just Python. PyNNDescent uses this in a couple of the most critical places. Prefetching is one:

```python
def _emit_prefetch(context, builder, pointer):
    byte_pointer = ir.IntType(8).as_pointer()
    int32 = ir.IntType(32)
    function_type = ir.FunctionType(ir.VoidType(), [byte_pointer, int32, int32, int32])
    prefetch = cgutils.get_or_insert_function(builder.module, function_type, "llvm.prefetch.p0")
    # read access, high temporal locality, data cache
    builder.call(prefetch, [builder.bitcast(pointer, byte_pointer), int32(0), int32(3), int32(1)])
```

The other is the integer dot products used in quantized search, which emit the AVX-512 VNNI `vpdpbusd` instruction (64 byte-sized multiply-adds in a single instruction) on CPUs that have it, and portable vector code that LLVM lowers to the best available instructions elsewhere.

## Doing less work

The techniques above are what let Python code run as fast as it can. The biggest gains, however, came from doing less work in the first place, and that has nothing to do with what language you write in.

The main example is quantization. For high dimensional data most of the time spent computing distances isn't the arithmetic, it's waiting for each candidate's vector to arrive from memory. So PyNNDescent can store a compact code for every point, using 8 or even 4 bits per feature instead of the 32 bits of a float, and search using distances computed from the codes. The query itself isn't quantized; it is scored directly against the codes using the integer dot products described above. The distances from codes are only approximate, so once the search has found its best candidates it reranks them, recomputing their distances with the full precision data. The neighbours and distances you get back are exact for the points returned; the approximation only affects which points the search manages to find.

The same idea speeds up building the index. For high dimensional data, the early rounds of nearest neighbour descent, where the graph is still a rough guess anyway, run on 8-bit codes, and only the later rounds refine with exact distances.

The other big change is in where searches start. Graph search works well when queries look like the indexed data, but queries often don't: text queries against image embeddings, for example, tend to land in quite different regions of the space. A search for such a query starts far from its neighbours and has to wander a long way to find them. You can now give `prepare()` a sample of the queries you expect, and the index adapts: it adds edges among each sample query's nearest data points, and starts searches from a tree built over the sample rather than the data. Similar queries then start much closer to their answers.

```python
index = NNDescent(data, quantization="sq8")
index.prepare(query_sample=sample_queries)
indices, distances = index.query(queries, k=10)
```

Many of these ideas were tried out first in a Rust port of PyNNDescent, and then brought back to Python; which brings us to the comparison that I think is the most interesting.

## Python versus Rust

[RINND](https://github.com/lmcinnes/rinnd) is a Rust port of PyNNDescent. It started as an experiment in AI-assisted porting, and has turned into a useful testbed for optimization ideas; the ones that worked were then brought back to PyNNDescent. It uses the same algorithms as PyNNDescent, but with hand-written SIMD distance kernels, dispatched at runtime for the CPU it finds itself on. That makes it about as direct a comparison between Python and a compiled language as you are likely to get: same algorithms, same author, same benchmark.

RINND does search faster, about 12% faster on average, with PyNNDescent reaching between 76% and 93% of RINND's throughput depending on the dataset. Perhaps more surprisingly, PyNNDescent actually builds its index faster than RINND on 7 of the 11 datasets, ties on one, and is slower on the other three.

So writing it in Rust does buy you something, but not very much. Most of the performance comes from the algorithms and from the care taken in the implementation, and both of those can be expressed in Python.

## What it costs

None of this is free, and it is worth being honest about the trade-offs.

The first call in a new environment pays Numba's compile time, which for a library this size is noticeable. After that, compiled code comes from the on-disk cache (the build times above assume a warm cache). Numba also only compiles a subset of Python: you work with NumPy arrays, numbers and simple structures rather than arbitrary Python objects, and you end up re-implementing things, like heaps, that you would otherwise take from the standard library. And when you need something Numba doesn't offer, such as prefetching or a specific SIMD instruction, you end up writing LLVM IR through `@intrinsic`. That is still Python, but it is not exactly everyday Python.

On the other hand, what you get in return is a library that installs with `pip` or `conda` anywhere Numba runs, with no compiler toolchain, no platform specific builds, and no C++ to maintain, and that is still competitive with the best compiled libraries available. For me that has been a very good trade.

It is also worth being clear that this approach works because the workload is largely numerical, which is exactly what Numba is good at. If, for example, you are doing a lot of string handling or parsing, then Numba won't help much, and a compiled language will win that one. So it does depend on what you are doing. But then a lot of high performance work is ultimately numerical, so this covers a fairly wide swathe of it.

A note on the benchmark: the [VIBE website](https://vector-index-bench.github.io/) currently shows results for an older version of PyNNDescent (0.6), so the published numbers there predate these.

If you want to try it out, the code is at [github.com/lmcinnes/pynndescent](https://github.com/lmcinnes/pynndescent), and you can install it with `pip install pynndescent` (it is also on conda-forge). There is a [guide to the new quantization and query adaptation options](https://pynndescent.readthedocs.io/en/latest/quantization_and_query_adaptation.html) in the documentation. Hopefully this is of interest to some people, and I'm happy to answer any questions about the Numba side of things.
