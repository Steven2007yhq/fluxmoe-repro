// Independent FMBF reference decoder. CPU builds validated prefix-tree and
// chunk bit offsets; baseline and optimized paths retain bit-exact
// reconstruction and async stream semantics. This is not the author's kernel.
#include <cuda_runtime.h>
#include <cub/block/block_scan.cuh>
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <limits.h>
#include <algorithm>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {
#ifndef FLUXMOE_PACKED_GLOBAL_FALLBACK
#define FLUXMOE_PACKED_GLOBAL_FALLBACK 0
#endif
static_assert(FLUXMOE_PACKED_GLOBAL_FALLBACK == 0 || FLUXMOE_PACKED_GLOBAL_FALLBACK == 1);
constexpr unsigned BLOCK_THREADS = 128;
constexpr unsigned WARP_THREADS = 32;
constexpr unsigned BLOCK_WARPS = BLOCK_THREADS / WARP_THREADS;
static_assert(BLOCK_THREADS % WARP_THREADS == 0 && BLOCK_THREADS <= 1024);
template <class T> struct DeviceBuffer {
    T* pointer = nullptr;
    ~DeviceBuffer() { if (pointer) cudaFree(pointer); }
    cudaError_t allocate(size_t count) {
        return cudaMalloc(reinterpret_cast<void**>(&pointer), count * sizeof(T));
    }
};
struct Event {
    cudaEvent_t handle = nullptr;
    ~Event() { if (handle) cudaEventDestroy(handle); }
};
void message(char* error, size_t size, const char* where, cudaError_t status) {
    if (error && size) snprintf(error, size, "%s: %s (%d)", where,
                               cudaGetErrorString(status), static_cast<int>(status));
}
__global__ __launch_bounds__(BLOCK_THREADS) void decode_chunks(
    const uint8_t* sign_mantissa, const uint8_t* stream,
    uint64_t count, uint64_t bit_count, const uint64_t* offsets,
    uint64_t chunks, uint32_t chunk_size, const int32_t* left,
    const int32_t* right, const int32_t* symbols, uint32_t nodes,
    uint16_t* output, int* failed) {
    const uint64_t chunk = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (chunk >= chunks) return;
    const uint64_t first = chunk * chunk_size;
    const uint64_t end = first + chunk_size < count ? first + chunk_size : count;
    uint64_t cursor = offsets[chunk];
    const uint64_t chunk_end = offsets[chunk + 1];
    if (cursor > chunk_end || chunk_end > bit_count) {
        atomicExch(failed, 1); return;
    }
    for (uint64_t index = first; index < end; ++index) {
        int32_t node = 0;
        uint32_t depth = 0;
        while (symbols[node] < 0) {
            if (cursor >= chunk_end || ++depth > 255) {
                atomicExch(failed, 2); return;
            }
            const uint8_t bit = (stream[cursor >> 3] >> (7 - (cursor & 7))) & 1;
            ++cursor;
            node = bit ? right[node] : left[node];
            if (node < 0 || static_cast<uint32_t>(node) >= nodes) {
                atomicExch(failed, 3); return;
            }
        }
        const int32_t exponent = symbols[node];
        if (exponent > 255) { atomicExch(failed, 4); return; }
        const uint8_t sm = sign_mantissa[index];
        output[index] = static_cast<uint16_t>(((sm & 0x80) << 8) |
                                             (exponent << 7) | (sm & 0x7f));
    }
    if (cursor != chunk_end) atomicExch(failed, 5);
}

// Immutable 10-bit prefix table: low byte is code length, high bits are either
// the exponent or (length=0) a continuation trie node. Long codes retain exact
// tree fallback. The final zero padding permits two aligned u32 lookahead loads.
constexpr unsigned LOOK_BITS = 10;
constexpr unsigned LOOK_SIZE = 1u << LOOK_BITS;
// Two MSB-first words in registers. Normal refills consume only one new word
// per 32 bits; a long-code fallback may jump several words and reload both.
// This keeps the on-disk FMBF format and all chunk offsets unchanged.
struct BitWindow {
    uint64_t word = UINT64_MAX;
    uint32_t high = 0, low = 0;
    __device__ __forceinline__ unsigned prefix(const uint8_t* bytes, uint64_t cursor) {
        const auto* words = reinterpret_cast<const uint32_t*>(bytes);
        const uint64_t next = cursor >> 5;
        if (next != word) {
            high = word != UINT64_MAX && next == word + 1
                ? low : __byte_perm(words[next], 0, 0x0123);
            low = __byte_perm(words[next + 1], 0, 0x0123);
            word = next;
        }
        return __funnelshift_l(low, high, cursor & 31) >> (32 - LOOK_BITS);
    }
};
__device__ __forceinline__ unsigned next_exponent(
    const uint8_t* bytes, uint64_t& cursor, uint64_t end,
    const uint32_t* table, const int32_t* left, const int32_t* right,
    const int32_t* symbols, uint32_t nodes, bool& valid) {
    const auto* words = reinterpret_cast<const uint32_t*>(bytes);
    const uint64_t word = cursor >> 5;
    const uint32_t a = __byte_perm(words[word], 0, 0x0123);
    const uint32_t b = __byte_perm(words[word + 1], 0, 0x0123);
    const unsigned prefix = __funnelshift_l(b, a, cursor & 31) >> (32 - LOOK_BITS);
    const uint32_t entry = table[prefix];
    const unsigned width = entry & 255;
    if (entry == UINT32_MAX || cursor >= end) { valid = false; return 0; }
    if (width) {
        cursor += width;
        valid = cursor <= end;
        return entry >> 8;
    }
    cursor += LOOK_BITS;
    int32_t node = entry >> 8;
    unsigned depth = LOOK_BITS;
    while (node >= 0 && static_cast<uint32_t>(node) < nodes && symbols[node] < 0) {
        if (cursor >= end || ++depth > 255) { valid = false; return 0; }
        const unsigned bit = (bytes[cursor >> 3] >> (7 - (cursor & 7))) & 1;
        ++cursor; node = bit ? right[node] : left[node];
    }
    if (cursor > end || node < 0 || static_cast<uint32_t>(node) >= nodes ||
        symbols[node] < 0 || symbols[node] > 255) { valid = false; return 0; }
    return symbols[node];
}

// Lookup-only ablation keeps the original strided IO; tiled=true additionally
// transposes each warp's 32x32 output tile through padded shared memory. The
// stores then cover consecutive BF16 words instead of 512-byte lane strides.
template <bool Tiled, bool Bulk = false, bool Buffered = false, bool VectorIO = false,
          bool GlobalFallback = false>
__global__ __launch_bounds__(BLOCK_THREADS) void decode_prefix_chunks(
    const uint8_t* sign_mantissa, const uint8_t* bytes, uint64_t count,
    uint64_t bit_count, const uint64_t* offsets, uint64_t chunks,
    uint32_t chunk_size, const int32_t* left, const int32_t* right,
    const int32_t* symbols, uint32_t nodes, const uint32_t* global_table, const uint64_t* global_bulk,
    uint16_t* output, int* failed) {
    static_assert(!Bulk || Tiled);
    static_assert(!Buffered || Bulk);
    static_assert(!VectorIO || Bulk);
    static_assert(!GlobalFallback || (Tiled && Bulk && VectorIO && !Buffered));
    __shared__ uint32_t table[GlobalFallback ? 1 : LOOK_SIZE];
    __shared__ uint64_t bulk_table[Bulk ? LOOK_SIZE : 1];
    // 34 uint16 elements = 17 banks per row; packed uint32 accesses are aligned.
    // Retain the previous 33-column layout in the old ablations.
    __shared__ __align__(4) uint16_t tile[Tiled ? BLOCK_WARPS : 1][32][Tiled ? (VectorIO ? 34 : 33) : 1];
    if constexpr (!GlobalFallback)
        for (unsigned i = threadIdx.x; i < LOOK_SIZE; i += blockDim.x) table[i] = global_table[i];
    if constexpr (Bulk) for (unsigned i = threadIdx.x; i < LOOK_SIZE; i += blockDim.x) bulk_table[i] = global_bulk[i];
    __syncthreads();
    const uint64_t chunk = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const unsigned lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const uint64_t first = chunk * chunk_size;
    uint64_t cursor = chunk < chunks ? offsets[chunk] : 0;
    const uint64_t end = chunk < chunks ? offsets[chunk + 1] : 0;
    bool valid = chunk < chunks && cursor <= end && end <= bit_count;
    uint32_t pending = 0, widths = 0;
    BitWindow window;
    if (chunk < chunks && !valid) atomicExch(failed, 1);
    if constexpr (!Tiled) {
        if (chunk >= chunks || !valid) return;
        for (uint32_t i = 0; i < chunk_size && first + i < count; ++i) {
            const unsigned e = next_exponent(bytes, cursor, end, table, left, right, symbols, nodes, valid);
            if (!valid) { atomicExch(failed, 6); return; }
            const uint8_t sm = sign_mantissa[first + i];
            output[first + i] = ((sm & 128u) << 8) | (e << 7) | (sm & 127u);
        }
    } else {
        // Every lane participates in both warp barriers, including tail chunks
        // and failed chunks. No early exit can strand another lane at syncwarp.
        for (uint32_t base = 0; base < chunk_size; base += 32) {
            const uint64_t warp_first = chunk - lane;
            const bool full_tile = warp_first + 32 <= chunks && base + 32 <= chunk_size &&
                (warp_first + 31) * chunk_size + base + 32 <= count;
            const bool vector_io = VectorIO && full_tile && chunk_size % 4 == 0 &&
                reinterpret_cast<uintptr_t>(output) % 4 == 0;
            if constexpr (Bulk) {
              if (vector_io) {
                #pragma unroll 1
                for (unsigned group = 0; group < 8; ++group) {
                    const unsigned row = group * 4 + lane / 8, col = (lane % 8) * 4;
                    const uint64_t target = (warp_first + row) * chunk_size + base + col;
                    const uint32_t sm = *reinterpret_cast<const uint32_t*>(sign_mantissa + target);
                    auto* pair = reinterpret_cast<uint32_t*>(&tile[warp][row][col]);
                    pair[0] = (sm & 255) | ((sm & 0xff00) << 8);
                    pair[1] = ((sm >> 16) & 255) | ((sm >> 8) & 0xff0000);
                }
              } else {
                #pragma unroll 1
                for (unsigned row = 0; row < 32; ++row) {
                    const uint64_t target = (warp_first + row) * chunk_size + base + lane;
                    tile[warp][row][lane] = (warp_first + row < chunks && base + lane < chunk_size && target < count)
                        ? sign_mantissa[target] : 0;
                }
              }
                __syncwarp();
                // Compute the tail limit once; full tiles drain 32 symbols.
                // The old bulk ablation retains its original per-symbol tests.
                const unsigned emit_limit = first + base < count
                    ? static_cast<unsigned>(min(uint64_t(32), min(uint64_t(chunk_size - base), count - first - base))) : 0;
                unsigned i = 0;
                while (valid && (VectorIO ? i < emit_limit :
                        (i < 32 && base + i < chunk_size && first + base + i < count))) {
                    if (!widths) {
                        unsigned prefix;
                        if constexpr (Buffered) prefix = window.prefix(bytes, cursor);
                        else {
                        const auto* words = reinterpret_cast<const uint32_t*>(bytes);
                        const uint64_t word = cursor >> 5;
                        const uint32_t a = __byte_perm(words[word], 0, 0x0123);
                        const uint32_t b = __byte_perm(words[word + 1], 0, 0x0123);
                        prefix = __funnelshift_l(b,a,cursor & 31) >> (32 - LOOK_BITS);
                        }
                        const uint64_t entry = bulk_table[prefix];
                        pending = static_cast<uint32_t>(entry); widths = entry >> 32;
                        if (!widths) {
                            const unsigned e = next_exponent(bytes,cursor,end,
                                GlobalFallback ? global_table : table,left,right,symbols,nodes,valid);
                            if (valid) {
                                const uint8_t sm = tile[warp][lane][i];
                                tile[warp][lane][i] = ((sm & 128u) << 8) | (e << 7) | (sm & 127u);
                                ++i;
                            } else atomicExch(failed,6);
                            continue;
                        }
                    }
                    // Drain a whole lookup result before refilling. Refilling
                    // per output causes divergent lanes to execute a lookup
                    // on almost every warp instruction even with a queue.
                    #pragma unroll 1
                    for (unsigned j = 0; j < 4; ++j) {
                        if (widths && valid && (VectorIO ? i < emit_limit :
                                (i < 32 && base + i < chunk_size && first + base + i < count))) {
                            cursor += widths & 255;
                            const unsigned e = pending & 255;
                            widths >>= 8; pending >>= 8;
                            if (cursor <= end) {
                                const uint8_t sm = tile[warp][lane][i];
                                tile[warp][lane][i] = ((sm & 128u) << 8) | (e << 7) | (sm & 127u);
                                ++i;
                            } else { valid = false; atomicExch(failed,6); }
                        }
                    }
                }
            } else {
              #pragma unroll 1
              for (unsigned i = 0; i < 32; ++i) {
                uint16_t value = 0;
                if (valid && base + i < chunk_size && first + base + i < count) {
                    const unsigned e = next_exponent(bytes, cursor, end, table, left, right, symbols, nodes, valid);
                    if (valid) {
                        const uint8_t sm = sign_mantissa[first + base + i];
                        value = ((sm & 128u) << 8) | (e << 7) | (sm & 127u);
                    } else atomicExch(failed, 6);
                }
                tile[warp][lane][i] = value;
              }
            }
            __syncwarp();
          if (vector_io) {
            #pragma unroll 1
            for (unsigned group = 0; group < 16; ++group) {
                const unsigned row = group * 2 + lane / 16, col = (lane % 16) * 2;
                const uint64_t target = (warp_first + row) * chunk_size + base + col;
                *reinterpret_cast<uint32_t*>(output + target) =
                    *reinterpret_cast<const uint32_t*>(&tile[warp][row][col]);
            }
          } else {
            #pragma unroll 1
            for (unsigned row = 0; row < 32; ++row) {
                const uint64_t target = (warp_first + row) * chunk_size + base + lane;
                if (warp_first + row < chunks && base + lane < chunk_size && target < count)
                    output[target] = tile[warp][row][lane];
            }
          }
            __syncwarp();
        }
    }
    if (chunk < chunks && valid && cursor != end) atomicExch(failed, 5);
}

// 以下解码路径按 DFloat11 的两遍解码算法改写：
//   Copyright 2025 Tianyi Zhang. Licensed under the Apache License, Version 2.0
//   (http://www.apache.org/licenses/LICENSE-2.0)；原实现见
//   https://github.com/LeanModels/DFloat11 的 dfloat11/decode.cu。
// 改动：读现有 FMBF 码流（码字按 32 bit 读入），gap 与 block 起点由创建 source 时的
// 索引 kernel 生成，块内前缀和用 CUB，增加块内计数核对与非法前缀检测。
// 每线程负责码流中一个 8 字节段，解出起点落在该段内的所有码；第一遍计数，块内前缀和
// 得到输出位置，第二遍解码写入 shared memory，再整块合并写回。要求码长不超过 32、
// 指数小于 240（查找表中 240–255 表示跳到下一级表）。
constexpr unsigned D11_THREADS = 512;
constexpr unsigned D11_SEGMENT_BITS = 64;

// 每个 chunk 一个线程，用 10 bit 前缀表逐个解出码字区间 [start, end)。
// 段边界 64s 落在 (start, end] 内时，段 s 的第一个码从 end 开始：gap = end − 64s；
// 段 s 是 block 的首段时，该 block 的第一个元素是下一个元素。
__global__ void build_dfloat11_index(
    const uint8_t* bytes, uint64_t count, uint64_t bit_count, const uint64_t* offsets,
    uint64_t chunks, uint32_t chunk_size, const uint32_t* table, const int32_t* left,
    const int32_t* right, const int32_t* symbols, uint32_t nodes, uint64_t segments,
    uint8_t* gaps, uint32_t* positions, int* failed) {
    const uint64_t chunk = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (chunk >= chunks) return;
    uint64_t cursor = offsets[chunk];
    const uint64_t end = offsets[chunk + 1];
    bool valid = cursor <= end && end <= bit_count;
    const uint64_t first = chunk * chunk_size, stop = min(first + chunk_size, count);
    for (uint64_t i = first; valid && i < stop; ++i) {
        const uint64_t start = cursor;
        next_exponent(bytes, cursor, end, table, left, right, symbols, nodes, valid);
        if (!valid || cursor - start > 32) { valid = false; break; }
        for (uint64_t s = start / D11_SEGMENT_BITS + 1; s <= cursor / D11_SEGMENT_BITS && s < segments; ++s) {
            gaps[s] = static_cast<uint8_t>(cursor - s * D11_SEGMENT_BITS);
            if (s % D11_THREADS == 0) positions[s / D11_THREADS] = static_cast<uint32_t>(i + 1);
        }
    }
    if (!valid || cursor != end) atomicExch(failed, 8);
}

// 线程 g 把 gaps[32g, 32g+32) 打包进 words[5g, 5g+5)：段 s 的 5 bit 位于小端位序的第 5s 位起。
__global__ void pack_dfloat11_gaps(const uint8_t* gaps, uint64_t groups, uint32_t* words) {
    const uint64_t group = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (group >= groups) return;
    uint32_t packed[5] = {0, 0, 0, 0, 0};
    for (unsigned j = 0; j < 32; ++j) {
        const unsigned bit = 5 * j, shift = bit % 32;
        const uint32_t value = gaps[32 * group + j] & 31u;
        packed[bit / 32] |= value << shift;
        if (shift > 27) packed[bit / 32 + 1] |= value >> (32 - shift);
    }
    for (unsigned k = 0; k < 5; ++k) words[5 * group + k] = packed[k];
}

__device__ __forceinline__ unsigned dfloat11_symbol(const uint8_t* __restrict__ luts, uint64_t window) {
    unsigned d = __ldg(luts + (window >> 56));
    if (d >= 240) {
        d = __ldg(luts + 256 * (256 - d) + ((window >> 48) & 255));
        if (d >= 240) {
            d = __ldg(luts + 256 * (256 - d) + ((window >> 40) & 255));
            if (d >= 240) d = __ldg(luts + 256 * (256 - d) + ((window >> 32) & 255));
        }
    }
    return d;
}

__global__ __launch_bounds__(D11_THREADS) void decode_dfloat11(
    const uint8_t* __restrict__ luts, uint32_t tables, const uint32_t* __restrict__ words,
    uint64_t available_words, const uint8_t* __restrict__ sign_mantissa,
    const uint32_t* __restrict__ positions, const uint32_t* __restrict__ gaps, uint32_t blocks,
    uint32_t bad_symbol, uint16_t* __restrict__ output, int* failed) {
    using Scan = cub::BlockScan<uint32_t, D11_THREADS>;
    __shared__ typename Scan::TempStorage scan;
    extern __shared__ uint16_t buffer[];
    const uint64_t thread = static_cast<uint64_t>(blockIdx.x) * D11_THREADS + threadIdx.x;
    auto word = [&](uint64_t w) { return w < available_words ? __byte_perm(words[w], 0, 0x0123) : 0u; };
    const uint64_t head = (static_cast<uint64_t>(word(2 * thread)) << 32) | word(2 * thread + 1);
    const uint32_t tail = word(2 * thread + 2);
    const uint64_t gap_bit = 5 * thread;
    const unsigned gap = static_cast<unsigned>(((static_cast<uint64_t>(gaps[gap_bit / 32 + 1]) << 32 |
                                                 gaps[gap_bit / 32]) >> (gap_bit % 32)) & 31u);
    const uint8_t* lengths = luts + 256 * (tables - 1);

    // 第一遍：数出起点落在本段内的码
    uint64_t window = head << gap;
    unsigned used = gap;
    uint32_t n = 0;
    bool bad = false;
    while (used < 32) {
        const unsigned d = dfloat11_symbol(luts, window), width = __ldg(lengths + d);
        bad |= d == bad_symbol; window <<= width; used += width; ++n;
    }
    window |= static_cast<uint64_t>(tail) << (used - 32);
    used -= 32;
    while (used < 32) {
        const unsigned d = dfloat11_symbol(luts, window), width = __ldg(lengths + d);
        bad |= d == bad_symbol; window <<= width; used += width; ++n;
    }
    if (bad) atomicExch(failed, 9);

    uint32_t index, total;
    Scan(scan).ExclusiveSum(n, index, total);
    const uint32_t first = positions[blockIdx.x], size = positions[blockIdx.x + 1] - first;
    // 非末块的计数必须与索引一致；末块含码流结尾之后的零填充，计数只会多
    if (threadIdx.x == 0 && (blockIdx.x + 1 < blocks ? total != size : total < size)) atomicExch(failed, 7);
    const uint32_t stop = min(index + n, size);

    // 第二遍：解码并写入 shared memory
    window = head << gap;
    used = gap;
    while (used < 32 && index < stop) {
        const unsigned d = dfloat11_symbol(luts, window), sm = sign_mantissa[first + index];
        buffer[index++] = static_cast<uint16_t>(((sm & 128u) << 8) | (d << 7) | (sm & 127u));
        const unsigned width = __ldg(lengths + d);
        window <<= width; used += width;
    }
    if (index < stop) window |= static_cast<uint64_t>(tail) << (used - 32);
    while (index < stop) {
        const unsigned d = dfloat11_symbol(luts, window), sm = sign_mantissa[first + index];
        buffer[index++] = static_cast<uint16_t>(((sm & 128u) << 8) | (d << 7) | (sm & 127u));
        window <<= __ldg(lengths + d);
    }
    __syncthreads();
    for (uint32_t i = threadIdx.x; i < size; i += D11_THREADS) output[first + i] = buffer[i];
}
} // namespace

extern "C" int fluxmoe_cuda_device_info(char* output, size_t size) {
    int count = 0;
    cudaError_t status = cudaGetDeviceCount(&count);
    if (status != cudaSuccess) { message(output, size, "cudaGetDeviceCount", status); return -1; }
    if (count == 0) { if (output && size) snprintf(output, size, "No CUDA devices"); return 0; }
    int current = 0, runtime = 0, driver = 0;
    status = cudaGetDevice(&current);
    if (status != cudaSuccess) { message(output, size, "cudaGetDevice", status); return -1; }
    cudaDeviceProp prop{};
    status = cudaGetDeviceProperties(&prop, current);
    if (status != cudaSuccess) { message(output, size, "cudaGetDeviceProperties", status); return -1; }
    cudaRuntimeGetVersion(&runtime);
    cudaDriverGetVersion(&driver);
    if (output && size) snprintf(output, size,
        "%s; device=%d; SM=%d.%d; memory=%llu; runtime=%d; driver=%d",
        prop.name, current, prop.major, prop.minor,
        static_cast<unsigned long long>(prop.totalGlobalMem), runtime, driver);
    return 1;
}

// All pointers supplied here refer to HOST memory. The output is constructed
// in cudaMalloc device storage by decode_chunks, then copied to host_output.
extern "C" int fluxmoe_cuda_decode(
    const uint8_t* host_sm, const uint8_t* host_stream,
    uint64_t count, uint64_t bit_count, const uint64_t* host_offsets,
    uint64_t chunks, uint32_t chunk_size, const int32_t* host_left,
    const int32_t* host_right, const int32_t* host_symbols, uint32_t nodes,
    uint16_t* host_output, float* kernel_ms, char* error, size_t error_size) {
    if (kernel_ms) *kernel_ms = 0.0f;
    if (error && error_size) error[0] = 0;
    if (count == 0) return 0;
    if (!chunk_size || !nodes || nodes > 512 ||
        chunks != count / chunk_size + (count % chunk_size != 0) ||
        count > SIZE_MAX / sizeof(uint16_t) || bit_count > UINT64_MAX - 7 ||
        chunks > static_cast<uint64_t>(INT_MAX) * BLOCK_THREADS ||
        !host_sm || !host_stream || !host_offsets || !host_left ||
        !host_right || !host_symbols || !host_output) {
        if (error && error_size) snprintf(error, error_size, "invalid native decoder arguments");
        return -1;
    }
    DeviceBuffer<uint8_t> sm, stream;
    DeviceBuffer<uint64_t> offsets;
    DeviceBuffer<int32_t> left, right, symbols;
    DeviceBuffer<uint16_t> output;
    DeviceBuffer<int> failed;
    Event start, stop;
#define CHECK(call) do { cudaError_t status = (call); if (status != cudaSuccess) { \
    message(error, error_size, #call, status); return -1; } } while (0)
    CHECK(sm.allocate(count));
    CHECK(stream.allocate((bit_count + 7) / 8));
    CHECK(offsets.allocate(chunks + 1));
    CHECK(left.allocate(nodes)); CHECK(right.allocate(nodes)); CHECK(symbols.allocate(nodes));
    CHECK(output.allocate(count)); CHECK(failed.allocate(1));
    CHECK(cudaMemcpy(sm.pointer, host_sm, count, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(stream.pointer, host_stream, (bit_count + 7) / 8, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(offsets.pointer, host_offsets, (chunks + 1) * sizeof(uint64_t), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(left.pointer, host_left, nodes * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(right.pointer, host_right, nodes * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(symbols.pointer, host_symbols, nodes * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK(cudaMemset(failed.pointer, 0, sizeof(int)));
    CHECK(cudaEventCreate(&start.handle)); CHECK(cudaEventCreate(&stop.handle));
    CHECK(cudaEventRecord(start.handle));
    decode_chunks<<<static_cast<unsigned>((chunks + BLOCK_THREADS - 1) / BLOCK_THREADS), BLOCK_THREADS>>>(
        sm.pointer, stream.pointer, count, bit_count, offsets.pointer, chunks,
        chunk_size, left.pointer, right.pointer, symbols.pointer, nodes,
        output.pointer, failed.pointer);
    CHECK(cudaPeekAtLastError());
    CHECK(cudaEventRecord(stop.handle));
    CHECK(cudaEventSynchronize(stop.handle));
    if (kernel_ms) CHECK(cudaEventElapsedTime(kernel_ms, start.handle, stop.handle));
    int failure = 0;
    CHECK(cudaMemcpy(&failure, failed.pointer, sizeof(int), cudaMemcpyDeviceToHost));
    if (failure) {
        if (error && error_size) snprintf(error, error_size, "GPU Huffman validation failed: code %d", failure);
        return -1;
    }
    CHECK(cudaMemcpy(host_output, output.pointer, count * sizeof(uint16_t), cudaMemcpyDeviceToHost));
#undef CHECK
    return 0;
}

// Persistent compressed backing for asynchronous decode into a caller-owned
// device address (including CUDA VMM). Preparation/upload is outside the hot
// path. Stream ordering and destination WAR/RAW protection belong to the caller.
// Runtime stream/event rules:
// https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__STREAM.html
// https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__EVENT.html
namespace {
void require_cuda(cudaError_t status, const char* where) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(where) + ": " + cudaGetErrorString(status));
}
struct DeviceScope {
    int previous = -1;
    explicit DeviceScope(int requested) {
        require_cuda(cudaGetDevice(&previous), "cudaGetDevice");
        if (previous != requested) require_cuda(cudaSetDevice(requested), "cudaSetDevice");
    }
    ~DeviceScope() { if (previous >= 0) cudaSetDevice(previous); }
};
template <typename Function>
int guarded_source(char* error, size_t capacity, Function&& fn) noexcept {
    if (error && capacity) error[0] = 0;
    try { fn(); return 0; }
    catch (const std::exception& exception) {
        if (error && capacity) snprintf(error, capacity, "%s", exception.what());
    } catch (...) {
        if (error && capacity) snprintf(error, capacity, "unknown persistent decoder error");
    }
    return -1;
}
struct CompressedSource {
    int device;
    uint64_t count, bit_count, chunks;
    uint32_t chunk_size, nodes;
    size_t bytes = 0;
    uint8_t *sm = nullptr, *stream = nullptr;
    uint64_t* offsets = nullptr;
    int32_t *left = nullptr, *right = nullptr, *symbols = nullptr;
    int* failed = nullptr;
    uint32_t* lookup = nullptr;
    uint64_t* bulk_lookup = nullptr;
    // DFloat11 路径的查找表与索引，首次选用该解码器时构建
    uint8_t* d11_luts = nullptr;
    uint32_t *d11_gaps = nullptr, *d11_positions = nullptr;
    uint32_t d11_tables = 0, d11_blocks = 0, d11_bad = 0;
    size_t d11_shared = 0;
    int decoder = 6;
    bool poisoned = false; // Set after an explicit check observes a GPU failure.
    std::unordered_map<uintptr_t, cudaEvent_t> last_reads;
    std::mutex mutex;
    CompressedSource(int d, uint64_t c, uint64_t b, uint64_t k, uint32_t s, uint32_t n)
        : device(d), count(c), bit_count(b), chunks(k), chunk_size(s), nodes(n) {}
    template <typename T> void upload(T*& destination, const T* host, size_t length) {
        require_cuda(cudaMalloc(reinterpret_cast<void**>(&destination), length * sizeof(T)), "allocate compressed source");
        bytes += length * sizeof(T);
        require_cuda(cudaMemcpy(destination, host, length * sizeof(T), cudaMemcpyHostToDevice), "upload compressed source");
    }
    void wait() {
        for (const auto& entry : last_reads)
            require_cuda(cudaEventSynchronize(entry.second), "wait for source's final GPU reader");
    }
    // Cleanup is a lifecycle boundary. It waits only for this source's readers,
    // then frees allocations; ordinary decode_into never waits or allocates.
    ~CompressedSource() noexcept {
        int previous = -1;
        cudaGetDevice(&previous);
        if (cudaSetDevice(device) == cudaSuccess) {
            for (const auto& entry : last_reads) cudaEventSynchronize(entry.second);
            for (const auto& entry : last_reads) cudaEventDestroy(entry.second);
            for (void* pointer : {static_cast<void*>(sm), static_cast<void*>(stream),
                                 static_cast<void*>(offsets), static_cast<void*>(left),
                                 static_cast<void*>(right), static_cast<void*>(symbols),
                                 static_cast<void*>(failed), static_cast<void*>(lookup), static_cast<void*>(bulk_lookup),
                                 static_cast<void*>(d11_luts), static_cast<void*>(d11_gaps), static_cast<void*>(d11_positions)})
                if (pointer) cudaFree(pointer);
        }
        if (previous >= 0) cudaSetDevice(previous);
    }
};
CompressedSource& source_from(void* handle) {
    if (!handle) throw std::invalid_argument("compressed source is closed");
    return *static_cast<CompressedSource*>(handle);
}

// 查找表最多 18 张：表 0 与至多 16 张下级表，加最后一张码长表
constexpr unsigned D11_MAX_TABLES = 18;

// 从解码树建 DFloat11 的分级查找表：表 0 按码流前 8 bit 索引，值小于 240 为指数，
// 240–255 表示接着用下一字节查表 256 − 值；最后一张表按指数给出码长。
// 完全前缀码的每个前缀都能解出码字；只有单符号码表会有无对应码字的前缀，
// 这些前缀指向一个未使用的指数 bad，码长记 32，解码时据此报错。没有这类前缀时 bad 为 256。
std::vector<uint8_t> dfloat11_tables(const std::vector<int32_t>& left, const std::vector<int32_t>& right,
                                     const std::vector<int32_t>& symbols, uint32_t& bad) {
    std::vector<uint8_t> lengths(256, 0);
    std::vector<std::pair<int32_t, unsigned>> pending{{0, 0}};
    while (!pending.empty()) {
        const auto [node, depth] = pending.back(); pending.pop_back();
        if (node < 0) continue;
        if (symbols[node] >= 0) {
            if (symbols[node] >= 240 || depth > 32)
                throw std::invalid_argument("DFloat11 decoder requires exponents < 240 and code lengths <= 32");
            lengths[symbols[node]] = static_cast<uint8_t>(depth);
        } else {
            pending.push_back({left[node], depth + 1});
            pending.push_back({right[node], depth + 1});
        }
    }
    uint32_t unused = 0;
    while (unused < 240 && lengths[unused]) ++unused;
    bad = 256;
    std::vector<int32_t> roots{0};
    std::vector<uint8_t> luts;
    for (size_t table = 0; table < roots.size(); ++table) {
        for (unsigned value = 0; value < 256; ++value) {
            int32_t node = roots[table];
            for (unsigned d = 0; d < 8 && node >= 0 && symbols[node] < 0; ++d)
                node = (value >> (7 - d)) & 1 ? right[node] : left[node];
            if (node < 0) {
                if (unused == 240) throw std::invalid_argument("incomplete prefix code without an unused exponent below 240");
                bad = unused; lengths[bad] = 32;
                luts.push_back(static_cast<uint8_t>(bad)); continue;
            }
            if (symbols[node] >= 0) { luts.push_back(static_cast<uint8_t>(symbols[node])); continue; }
            size_t next = 0;
            while (next < roots.size() && roots[next] != node) ++next;
            if (next == roots.size()) {
                if (roots.size() > 16) throw std::invalid_argument("DFloat11 decoder supports at most 16 continuation tables");
                roots.push_back(node);
            }
            luts.push_back(static_cast<uint8_t>(256 - next));
        }
    }
    luts.insert(luts.end(), lengths.begin(), lengths.end());
    return luts;
}

// 每个 block 先把解出的元素写进 shared memory，大小按最大的 block 元素数定
void set_dfloat11_shared(CompressedSource& s, uint32_t largest) {
    s.d11_shared = largest * sizeof(uint16_t);
    int optin = 0;
    require_cuda(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, s.device), "query shared memory limit");
    if (s.d11_shared + sizeof(cub::BlockScan<uint32_t, D11_THREADS>::TempStorage) > static_cast<size_t>(optin))
        throw std::invalid_argument("DFloat11 block output exceeds shared memory");
    if (s.d11_shared > 48 * 1024)
        require_cuda(cudaFuncSetAttribute(decode_dfloat11, cudaFuncAttributeMaxDynamicSharedMemorySize,
            optin - static_cast<int>(sizeof(cub::BlockScan<uint32_t, D11_THREADS>::TempStorage))), "raise DFloat11 shared memory limit");
}

// 首次选用 DFloat11 路径时在 GPU 上建索引：每段 5 bit 的 gap 与每 block 第一个元素的序号。
// 这是生命周期边界，同步等待完成并核对错误状态。
void build_dfloat11(CompressedSource& s) {
    if (s.d11_blocks) return;
    if (s.d11_luts) throw std::runtime_error("an earlier DFloat11 index build failed; recreate the source");
    if (s.count >= UINT32_MAX) throw std::invalid_argument("DFloat11 decoder uses 32-bit element positions");
    std::vector<int32_t> left(s.nodes), right(s.nodes), symbols(s.nodes);
    for (auto [host, device] : {std::pair{&left, s.left}, std::pair{&right, s.right}, std::pair{&symbols, s.symbols}})
        require_cuda(cudaMemcpy(host->data(), device, s.nodes * sizeof(int32_t), cudaMemcpyDeviceToHost), "read decode tree");
    const std::vector<uint8_t> luts = dfloat11_tables(left, right, symbols, s.d11_bad);
    const uint64_t segments = ((s.bit_count + 7) / 8 + 7) / 8;
    const uint64_t blocks = (segments + D11_THREADS - 1) / D11_THREADS, groups = blocks * D11_THREADS / 32;
    if (blocks >= INT_MAX) throw std::invalid_argument("DFloat11 grid too large");
    DeviceBuffer<uint8_t> gaps;
    require_cuda(gaps.allocate(blocks * D11_THREADS), "allocate DFloat11 gap staging");
    require_cuda(cudaMemset(gaps.pointer, 0, blocks * D11_THREADS), "clear DFloat11 gaps");
    require_cuda(cudaMalloc(reinterpret_cast<void**>(&s.d11_luts), luts.size()), "allocate DFloat11 tables");
    require_cuda(cudaMalloc(reinterpret_cast<void**>(&s.d11_gaps), (5 * groups + 1) * sizeof(uint32_t)), "allocate DFloat11 gaps");
    require_cuda(cudaMalloc(reinterpret_cast<void**>(&s.d11_positions), (blocks + 1) * sizeof(uint32_t)), "allocate DFloat11 positions");
    require_cuda(cudaMemcpy(s.d11_luts, luts.data(), luts.size(), cudaMemcpyHostToDevice), "upload DFloat11 tables");
    require_cuda(cudaMemset(s.d11_gaps + 5 * groups, 0, sizeof(uint32_t)), "pad DFloat11 gaps");
    const uint32_t ends[2] = {0, static_cast<uint32_t>(s.count)};
    require_cuda(cudaMemcpy(s.d11_positions, ends, sizeof(uint32_t), cudaMemcpyHostToDevice), "write first position");
    require_cuda(cudaMemcpy(s.d11_positions + blocks, ends + 1, sizeof(uint32_t), cudaMemcpyHostToDevice), "write last position");
    build_dfloat11_index<<<static_cast<unsigned>((s.chunks + 127) / 128), 128>>>(s.stream, s.count, s.bit_count, s.offsets,
        s.chunks, s.chunk_size, s.lookup, s.left, s.right, s.symbols, s.nodes, segments, gaps.pointer, s.d11_positions, s.failed);
    require_cuda(cudaPeekAtLastError(), "launch DFloat11 index");
    pack_dfloat11_gaps<<<static_cast<unsigned>((groups + 127) / 128), 128>>>(gaps.pointer, groups, s.d11_gaps);
    require_cuda(cudaPeekAtLastError(), "launch DFloat11 gap packing");
    require_cuda(cudaStreamSynchronize(0), "build DFloat11 index");
    int failure = 0;
    require_cuda(cudaMemcpy(&failure, s.failed, sizeof(int), cudaMemcpyDeviceToHost), "read index error flag");
    if (failure) {
        s.poisoned = true;
        throw std::runtime_error("GPU Huffman validation failed while building DFloat11 index: code " + std::to_string(failure));
    }
    std::vector<uint32_t> positions(blocks + 1);
    require_cuda(cudaMemcpy(positions.data(), s.d11_positions, positions.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost), "read positions");
    uint32_t largest = 0;
    for (uint64_t b = 0; b < blocks; ++b) {
        if (positions[b + 1] < positions[b]) throw std::runtime_error("DFloat11 positions are not monotonic");
        largest = std::max(largest, positions[b + 1] - positions[b]);
    }
    set_dfloat11_shared(s, largest);
    s.d11_tables = static_cast<uint32_t>(luts.size() / 256);
    s.d11_blocks = static_cast<uint32_t>(blocks);
    s.bytes += luts.size() + (5 * groups + 1) * sizeof(uint32_t) + (blocks + 1) * sizeof(uint32_t);
}
}  // namespace

extern "C" int fluxmoe_cuda_packed_global_fallback() noexcept {
    return FLUXMOE_PACKED_GLOBAL_FALLBACK;
}

extern "C" int fluxmoe_cuda_packed_attributes(size_t* shared, int* registers,
    int* max_threads, char* error, size_t error_size) {
    return guarded_source(error, error_size, [&] {
        if (!shared || !registers || !max_threads) throw std::invalid_argument("null packed attribute output");
        cudaFuncAttributes attributes{};
        require_cuda(cudaFuncGetAttributes(&attributes,
            decode_prefix_chunks<true,true,false,true,(FLUXMOE_PACKED_GLOBAL_FALLBACK != 0)>),
            "query packed kernel attributes");
        *shared = attributes.sharedSizeBytes;
        *registers = attributes.numRegs;
        *max_threads = attributes.maxThreadsPerBlock;
    });
}

extern "C" int fluxmoe_cuda_source_create(
    int device, const uint8_t* host_sm, const uint8_t* host_stream,
    uint64_t count, uint64_t bit_count, const uint64_t* host_offsets,
    uint64_t chunks, uint32_t chunk_size, const int32_t* host_left,
    const int32_t* host_right, const int32_t* host_symbols, uint32_t nodes,
    void** output, size_t* device_bytes, char* error, size_t error_size) {
    if (output) *output = nullptr;
    return guarded_source(error, error_size, [&] {
        if (!output || !device_bytes || device < 0 || !count || !chunk_size || !nodes || nodes > 512 ||
            chunks != count / chunk_size + (count % chunk_size != 0) ||
            count > SIZE_MAX / 2 || bit_count > UINT64_MAX - 7 ||
            chunks > static_cast<uint64_t>(INT_MAX) * BLOCK_THREADS ||
            !host_sm || !host_stream || !host_offsets || !host_left || !host_right || !host_symbols)
            throw std::invalid_argument("invalid persistent compressed source arguments");
        // The FMBF encoder assigns even a single symbol a nonzero code length.
        // Reject a zero-bit root leaf at the C ABI boundary instead of building
        // an ambiguous (width=0) prefix table.
        if (host_symbols[0] >= 0)
            throw std::invalid_argument("FMBF requires a non-leaf root and nonzero code lengths");
        for (uint32_t node = 0; node < nodes; ++node) {
            if (host_symbols[node] > 255 || host_symbols[node] < -1 ||
                host_left[node] < -1 || host_right[node] < -1 ||
                host_left[node] >= static_cast<int32_t>(nodes) || host_right[node] >= static_cast<int32_t>(nodes))
                throw std::invalid_argument("invalid FMBF prefix tree");
        }
        DeviceScope scope(device);
        auto source = std::make_unique<CompressedSource>(device, count, bit_count, chunks, chunk_size, nodes);
        source->upload(source->sm, host_sm, count);
        const size_t payload_bytes = (bit_count + 7) / 8;
        require_cuda(cudaMalloc(reinterpret_cast<void**>(&source->stream), payload_bytes + 8), "allocate padded bitstream");
        source->bytes += payload_bytes + 8;
        require_cuda(cudaMemcpy(source->stream, host_stream, payload_bytes, cudaMemcpyHostToDevice), "upload bitstream");
        require_cuda(cudaMemset(source->stream + payload_bytes, 0, 8), "pad bitstream");
        source->upload(source->offsets, host_offsets, chunks + 1);
        source->upload(source->left, host_left, nodes);
        source->upload(source->right, host_right, nodes);
        source->upload(source->symbols, host_symbols, nodes);
        std::vector<uint32_t> table(LOOK_SIZE, UINT32_MAX);
        for (unsigned prefix = 0; prefix < LOOK_SIZE; ++prefix) {
            int node = 0; unsigned depth = 0;
            while (node >= 0 && static_cast<unsigned>(node) < nodes && host_symbols[node] < 0 && depth < LOOK_BITS) {
                node = ((prefix >> (LOOK_BITS - 1 - depth)) & 1) ? host_right[node] : host_left[node];
                ++depth;
            }
            if (node >= 0 && static_cast<unsigned>(node) < nodes)
                table[prefix] = host_symbols[node] >= 0 ? (host_symbols[node] << 8) | depth : node << 8;
        }
        source->upload(source->lookup, table.data(), table.size());
        std::vector<uint64_t> bulk(LOOK_SIZE,0);
        for (unsigned prefix = 0; prefix < LOOK_SIZE; ++prefix) {
            unsigned position = 0;
            for (unsigned item = 0; item < 4; ++item) {
                int node = 0; unsigned depth = 0;
                while (node >= 0 && static_cast<unsigned>(node) < nodes && host_symbols[node] < 0 && position + depth < LOOK_BITS) {
                    node = ((prefix >> (LOOK_BITS - 1 - position - depth)) & 1) ? host_right[node] : host_left[node];
                    ++depth;
                }
                if (node < 0 || static_cast<unsigned>(node) >= nodes || host_symbols[node] < 0) break;
                bulk[prefix] |= static_cast<uint64_t>(host_symbols[node]) << (8 * item);
                bulk[prefix] |= static_cast<uint64_t>(depth) << (32 + 8 * item);
                position += depth;
            }
        }
        source->upload(source->bulk_lookup, bulk.data(), bulk.size());
        const int zero = 0;
        source->upload(source->failed, &zero, 1);
        *device_bytes = source->bytes;
        *output = source.release();
    });
}

extern "C" int fluxmoe_cuda_source_set_decoder(void* handle, int decoder, char* error, size_t error_size) {
    return guarded_source(error, error_size, [&] {
        auto& source = source_from(handle);
        std::lock_guard<std::mutex> lock(source.mutex);
        if (decoder < 0 || decoder > 7) throw std::invalid_argument("unknown CUDA decoder");
        DeviceScope scope(source.device); source.wait();
        if (decoder == 7) build_dfloat11(source);
        source.decoder = decoder;
    });
}

extern "C" int fluxmoe_cuda_source_decode(
    void* handle, uintptr_t destination, uintptr_t stream_handle, size_t output_bytes,
    char* error, size_t error_size) {
    return guarded_source(error, error_size, [&] {
        auto& source = source_from(handle);
        std::lock_guard<std::mutex> lock(source.mutex);
        if (!destination || destination % alignof(uint16_t) || output_bytes < source.count * sizeof(uint16_t))
            throw std::invalid_argument("invalid/undersized BF16 device destination");
        if (source.poisoned)
            throw std::runtime_error("compressed source failed validation; recreate it before decoding");
        DeviceScope scope(source.device);
        auto stream = reinterpret_cast<cudaStream_t>(stream_handle);
        int stream_device = -1;
        require_cuda(cudaStreamGetDevice(stream, &stream_device), "query destination stream device");
        if (stream_device != source.device)
            throw std::invalid_argument("stream belongs to a different CUDA device");
        cudaPointerAttributes attributes{};
        require_cuda(cudaPointerGetAttributes(&attributes, reinterpret_cast<void*>(destination)), "query destination pointer");
        if (attributes.type != cudaMemoryTypeDevice || attributes.device != source.device)
            throw std::invalid_argument("destination is not device memory on the compressed source's device");
        cudaStreamCaptureStatus capture;
        require_cuda(cudaStreamIsCapturing(stream, &capture), "query capture status");
        if (capture != cudaStreamCaptureStatusNone)
            throw std::invalid_argument("persistent decoder CUDA Graph capture is not supported yet");
        // One completion event per stream is reused. First use creates an event,
        // subsequent calls allocate no CUDA storage or events.
        auto found = source.last_reads.find(stream_handle);
        if (found == source.last_reads.end()) {
            cudaEvent_t event = nullptr;
            require_cuda(cudaEventCreateWithFlags(&event, cudaEventDisableTiming), "create source read event");
            try { found = source.last_reads.emplace(stream_handle, event).first; }
            catch (...) { cudaEventDestroy(event); throw; }
        }
        const unsigned grid = static_cast<unsigned>((source.chunks + BLOCK_THREADS - 1) / BLOCK_THREADS);
        if (source.decoder == 0) {
            decode_chunks<<<grid, BLOCK_THREADS, 0, stream>>>(source.sm, source.stream, source.count, source.bit_count,
                source.offsets, source.chunks, source.chunk_size, source.left, source.right, source.symbols,
                source.nodes, reinterpret_cast<uint16_t*>(destination), source.failed);
        } else if (source.decoder == 1) {
            decode_prefix_chunks<false><<<grid, BLOCK_THREADS, 0, stream>>>(source.sm, source.stream, source.count, source.bit_count,
                source.offsets, source.chunks, source.chunk_size, source.left, source.right, source.symbols,
                source.nodes, source.lookup, source.bulk_lookup, reinterpret_cast<uint16_t*>(destination), source.failed);
        } else if (source.decoder == 2) {
            decode_prefix_chunks<true><<<grid, BLOCK_THREADS, 0, stream>>>(source.sm, source.stream, source.count, source.bit_count,
                source.offsets, source.chunks, source.chunk_size, source.left, source.right, source.symbols,
                source.nodes, source.lookup, source.bulk_lookup, reinterpret_cast<uint16_t*>(destination), source.failed);
        } else if (source.decoder == 3) {
            decode_prefix_chunks<true,true><<<grid, BLOCK_THREADS, 0, stream>>>(source.sm, source.stream, source.count, source.bit_count,
                source.offsets, source.chunks, source.chunk_size, source.left, source.right, source.symbols,
                source.nodes, source.lookup, source.bulk_lookup, reinterpret_cast<uint16_t*>(destination), source.failed);
        } else if (source.decoder == 4) {
            decode_prefix_chunks<true,true,true><<<grid, BLOCK_THREADS, 0, stream>>>(source.sm, source.stream, source.count, source.bit_count,
                source.offsets, source.chunks, source.chunk_size, source.left, source.right, source.symbols,
                source.nodes, source.lookup, source.bulk_lookup, reinterpret_cast<uint16_t*>(destination), source.failed);
        } else if (source.decoder == 5) {
            decode_prefix_chunks<true,true,true,true><<<grid, BLOCK_THREADS, 0, stream>>>(source.sm, source.stream, source.count, source.bit_count,
                source.offsets, source.chunks, source.chunk_size, source.left, source.right, source.symbols,
                source.nodes, source.lookup, source.bulk_lookup, reinterpret_cast<uint16_t*>(destination), source.failed);
        } else if (source.decoder == 7) {
            decode_dfloat11<<<source.d11_blocks, D11_THREADS, source.d11_shared, stream>>>(source.d11_luts, source.d11_tables,
                reinterpret_cast<const uint32_t*>(source.stream), ((source.bit_count + 7) / 8 + 8) / 4, source.sm,
                source.d11_positions, source.d11_gaps, source.d11_blocks, source.d11_bad,
                reinterpret_cast<uint16_t*>(destination), source.failed);
        } else {
            decode_prefix_chunks<true,true,false,true,(FLUXMOE_PACKED_GLOBAL_FALLBACK != 0)><<<grid, BLOCK_THREADS, 0, stream>>>(source.sm, source.stream, source.count, source.bit_count,
                source.offsets, source.chunks, source.chunk_size, source.left, source.right, source.symbols,
                source.nodes, source.lookup, source.bulk_lookup, reinterpret_cast<uint16_t*>(destination), source.failed);
        }
        cudaError_t launched = cudaPeekAtLastError();
        cudaError_t recorded = cudaEventRecord(found->second, stream);
        if (recorded != cudaSuccess) {
            // Error recovery must not free source storage while this launch uses it.
            cudaStreamSynchronize(stream);
            require_cuda(recorded, "record final source reader");
        }
        // Record a lifetime barrier even when last-error reports an earlier
        // asynchronous failure: this launch may still have been queued.
        require_cuda(launched, "launch persistent BF16 decoder");
    });
}

extern "C" int fluxmoe_cuda_source_device_bytes(void* handle, size_t* bytes, char* error, size_t error_size) {
    return guarded_source(error, error_size, [&] {
        if (!bytes) throw std::invalid_argument("null device byte output");
        auto& source = source_from(handle);
        std::lock_guard<std::mutex> lock(source.mutex);
        *bytes = source.bytes;
    });
}

extern "C" int fluxmoe_cuda_source_check(void* handle, char* error, size_t error_size) {
    return guarded_source(error, error_size, [&] {
        auto& source = source_from(handle);
        std::lock_guard<std::mutex> lock(source.mutex);
        DeviceScope scope(source.device);
        source.wait();
        int failed = 0;
        require_cuda(cudaMemcpy(&failed, source.failed, sizeof(int), cudaMemcpyDeviceToHost), "read source error flag");
        if (failed) {
            source.poisoned = true;
            throw std::runtime_error("GPU Huffman validation failed: code " + std::to_string(failed) +
                                     "; source is poisoned, recreate it before decoding");
        }
    });
}

extern "C" int fluxmoe_cuda_source_destroy(void* handle, char* error, size_t error_size) {
    return guarded_source(error, error_size, [&] {
        if (!handle) return;
        std::unique_ptr<CompressedSource> source(static_cast<CompressedSource*>(handle));
        DeviceScope scope(source->device);
        source->wait();
    });
}
