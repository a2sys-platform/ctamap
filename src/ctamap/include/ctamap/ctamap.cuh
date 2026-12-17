// ctamap.cuh - per-CTA / per-warp phase stamps for the ctamap profiler (CUDA C++).
//
// License: pending approval (Apache-2.0 proposed), see LICENSE
//
// Off by default: unless the translation unit is compiled with -DCTAMAP=1, every macro below expands to nothing
// (or to ((void)0)) and kernel parameter lists are unchanged, so the normal build is the uninstrumented kernel.
// `ctamap check-kernel --sass` verifies that on a real compiler.
//
// Levels (docs/instrumenting-kernels.md):
//   L1  CTAMAP_START() / CTAMAP_WAITED() / CTAMAP_END()          work vs wait per CTA
//   L2  + CTAMAP_ROLE(name) with CTAMAP_ROLES(...)               loader (thin) vs compute (thick) lanes
//   L3  + CTAMAP_PHASE*(name) with CTAMAP_PHASES(...)            3-5 named coarse phases, loop modes
//
// One CTAMAP_PHASES / CTAMAP_ROLES list per translation unit: every kernel of the file numbers its phases by that list,
// so the host Slot of each kernel gives the whole list in the same order. CTAMAP_MAIN is read from the header warp.
//
// Cost model (stamped build only). Each recorded warp keeps its whole record in ONE 64-bit register per thread:
// lane L of the warp holds word L of the warp's 32-word record. A mark reads %clock64 (or %globaltimer) in every lane
// and keeps it in the one lane that owns the slot (a compare and a select; no memory access, no fence, no atomic).
// CTAMAP_END() writes the record with one coalesced 256-byte store per warp, and the header warp writes the 16-word CTA
// header with one more coalesced store. No barrier is added: warps that exit early just call CTAMAP_END() first.
// Extra registers: 2 (the record) + 2 if CTAMAP_ACC_* is used; `ctamap check-kernel --ptxas` reports the real delta.
//
// Record per CTA, at buf + cta * (16 + CTAMAP_WARPS * 32) int64 words (cta = linear block id):
//   header  0..3  %globaltimer at start / waited / main (0: not taken) / end of the header warp
//           4..7  %clock64 at the same points          8 %smid   9 cta id   10 CTAMAP_WARPS   11 32 (words per warp)
//           12 magic CTAMAP_MAGIC   13..15 0 (reserved)
//   warp w  (w < CTAMAP_WARPS; warp = linear thread id / 32), 32 words:
//           0      role id + 1 (0: no role set)
//           1..28  %clock64 when the warp passed phase k at word 1 + k: k = 0 start, 1 waited, 2 main, 3 end,
//                  4.. the CTAMAP_PHASES names in order (at most 24). Bit 63 set: an accumulated phase
//                  (CTAMAP_ACC_*): bits 0..47 = cycles summed over its intervals, bits 48..62 = count mod 2^15.
//           29,30,31  %globaltimer at start / waited / end of this warp
// The host parser is ctamap/record.py; tests/test_record.py checks these constants against it.
//
// Rules (enforced by `ctamap check-kernel`):
//   - CTAMAP_PARAM ends the kernel's parameter list; host launchers pass CTAMAP_ARG(ptr) (or append the pointer).
//   - CTAMAP_START() is the first statement; every path that leaves the kernel passes CTAMAP_END(), called by all
//     threads of the warp together (it uses one warp shuffle and one warp-wide store).
//   - CTAMAP_WAITED() right after the dependency wait (griddepcontrol.wait / cudaGridDependencySynchronize / a flag
//     spin); omit it if the kernel has no dependency wait (the host then uses start).
//   - Marks are warp-collective: place them where the whole warp is converged (outside `if (elect_one)` blocks).
//   - Inside loops state the loop mode: CTAMAP_PHASE_LAST (last pass), CTAMAP_PHASE_FIRST (first pass) or
//     CTAMAP_ACC_BEGIN/END (summed time + count). Plain CTAMAP_PHASE outside loops. CTAMAP_PHASE_AT(name0, i) marks
//     phase name<i> of consecutively declared names (e.g. arrive0..arrive7) for a runtime index i.
#pragma once

#define CTAMAP_MAGIC 0x43544D4150310000LL  // "CTMAP1\0\0"
#define CTAMAP_HDR_WORDS 16
#define CTAMAP_WARP_WORDS 32
#define CTAMAP_MAX_NAMED 24
#define CTAMAP_LANE_GT_START 29
#define CTAMAP_LANE_GT_WAITED 30
#define CTAMAP_LANE_GT_END 31

#ifndef CTAMAP_WARPS  // warps per CTA that keep a record (warps >= CTAMAP_WARPS record nothing); host must agree
#define CTAMAP_WARPS 4
#endif
#ifndef CTAMAP_HEADER_WARP  // the warp that writes the CTA header in CTAMAP_END(): one that always reaches the end
#define CTAMAP_HEADER_WARP 0
#endif
#ifndef CTAMAP_LEVEL  // 1: START/WAITED/MAIN/END only; 2: + ROLE; 3: + PHASE*/ACC* (the same source at any level)
#define CTAMAP_LEVEL 3
#endif
#ifndef CTAMAP_DIRECT  // 1: also store every mark to global memory at once (lane 0; the older design). For overhead
#define CTAMAP_DIRECT 0  // comparisons only (tests/gpu/overhead.py): FIRST / ACC keep register semantics.
#endif

// ------------------------------------------------------------------ name lists (FOR_EACH up to 24 names)
#define CTAMAP_CAT_(a, b) a##b
#define CTAMAP_CAT(a, b) CTAMAP_CAT_(a, b)
#define CTAMAP_NARG_(_1, _2, _3, _4, _5, _6, _7, _8, _9, _10, _11, _12, _13, _14, _15, _16, _17, _18, _19, _20, _21, \
                     _22, _23, _24, N, ...) N
#define CTAMAP_NARG(...) CTAMAP_NARG_(__VA_ARGS__, 24, 23, 22, 21, 20, 19, 18, 17, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, \
                                      6, 5, 4, 3, 2, 1)
#define CTAMAP_FE_1(m, x) m(x)
#define CTAMAP_FE_2(m, x, ...) m(x) CTAMAP_FE_1(m, __VA_ARGS__)
#define CTAMAP_FE_3(m, x, ...) m(x) CTAMAP_FE_2(m, __VA_ARGS__)
#define CTAMAP_FE_4(m, x, ...) m(x) CTAMAP_FE_3(m, __VA_ARGS__)
#define CTAMAP_FE_5(m, x, ...) m(x) CTAMAP_FE_4(m, __VA_ARGS__)
#define CTAMAP_FE_6(m, x, ...) m(x) CTAMAP_FE_5(m, __VA_ARGS__)
#define CTAMAP_FE_7(m, x, ...) m(x) CTAMAP_FE_6(m, __VA_ARGS__)
#define CTAMAP_FE_8(m, x, ...) m(x) CTAMAP_FE_7(m, __VA_ARGS__)
#define CTAMAP_FE_9(m, x, ...) m(x) CTAMAP_FE_8(m, __VA_ARGS__)
#define CTAMAP_FE_10(m, x, ...) m(x) CTAMAP_FE_9(m, __VA_ARGS__)
#define CTAMAP_FE_11(m, x, ...) m(x) CTAMAP_FE_10(m, __VA_ARGS__)
#define CTAMAP_FE_12(m, x, ...) m(x) CTAMAP_FE_11(m, __VA_ARGS__)
#define CTAMAP_FE_13(m, x, ...) m(x) CTAMAP_FE_12(m, __VA_ARGS__)
#define CTAMAP_FE_14(m, x, ...) m(x) CTAMAP_FE_13(m, __VA_ARGS__)
#define CTAMAP_FE_15(m, x, ...) m(x) CTAMAP_FE_14(m, __VA_ARGS__)
#define CTAMAP_FE_16(m, x, ...) m(x) CTAMAP_FE_15(m, __VA_ARGS__)
#define CTAMAP_FE_17(m, x, ...) m(x) CTAMAP_FE_16(m, __VA_ARGS__)
#define CTAMAP_FE_18(m, x, ...) m(x) CTAMAP_FE_17(m, __VA_ARGS__)
#define CTAMAP_FE_19(m, x, ...) m(x) CTAMAP_FE_18(m, __VA_ARGS__)
#define CTAMAP_FE_20(m, x, ...) m(x) CTAMAP_FE_19(m, __VA_ARGS__)
#define CTAMAP_FE_21(m, x, ...) m(x) CTAMAP_FE_20(m, __VA_ARGS__)
#define CTAMAP_FE_22(m, x, ...) m(x) CTAMAP_FE_21(m, __VA_ARGS__)
#define CTAMAP_FE_23(m, x, ...) m(x) CTAMAP_FE_22(m, __VA_ARGS__)
#define CTAMAP_FE_24(m, x, ...) m(x) CTAMAP_FE_23(m, __VA_ARGS__)
#define CTAMAP_FOR_EACH(m, ...) CTAMAP_CAT(CTAMAP_FE_, CTAMAP_NARG(__VA_ARGS__))(m, __VA_ARGS__)
#define CTAMAP_PH_ENUM_(x) ctamap_ph_##x,
#define CTAMAP_ROLE_ENUM_(x) ctamap_role_##x,

#if defined(CTAMAP) && CTAMAP

namespace ctamap {
__device__ __forceinline__ long long now() {
  long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
__device__ __forceinline__ long long clk() {
  long long t;
  asm volatile("mov.u64 %0, %%clock64;" : "=l"(t));
  return t;
}
// %clock64 read that the compiler cannot hoist above the computation of dep (predicated on dep's bits; 0 if dep is
// one particular NaN pattern, which the host then treats as "not taken")
__device__ __forceinline__ long long clk_after(float dep) {
  long long t;
  asm volatile("{ .reg .pred p; setp.ne.b32 p, %1, 2143289345; @p mov.u64 %0, %%clock64; @!p mov.u64 %0, 0; }"
               : "=l"(t) : "r"(__float_as_int(dep)));
  return t;
}
__device__ __forceinline__ unsigned lane() {
  unsigned l;
  asm("mov.u32 %0, %%laneid;" : "=r"(l));
  return l;
}
__device__ __forceinline__ unsigned warp() {
  return (threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * blockDim.x * blockDim.y) >> 5;
}
__device__ __forceinline__ long long cta() {
  return blockIdx.x + (long long)blockIdx.y * gridDim.x + (long long)blockIdx.z * gridDim.x * gridDim.y;
}
__device__ __forceinline__ unsigned smid() {
  unsigned s;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
  return s;
}
__device__ __forceinline__ void direct(long long* buf, unsigned ln, unsigned L, long long v) {
#if CTAMAP_DIRECT
  const unsigned w = warp();
  if (ln == 0 && w < (unsigned)CTAMAP_WARPS)
    buf[cta() * (CTAMAP_HDR_WORDS + CTAMAP_WARPS * CTAMAP_WARP_WORDS) + CTAMAP_HDR_WORDS + w * CTAMAP_WARP_WORDS + L] = v;
#endif
}
// keep v in lane L of the warp record register r
__device__ __forceinline__ void keep(long long* buf, long long& r, unsigned ln, unsigned L, long long v) {
  if (ln == L) r = v;
  direct(buf, ln, L, v);
}
__device__ __forceinline__ void keep_first(long long* buf, long long& r, unsigned ln, unsigned L, long long v) {
  if (ln == L && r == 0) r = v;
  direct(buf, ln, L, v);
}
__device__ __forceinline__ void acc_begin(long long& a, unsigned ln, unsigned L, long long v) {
  if (ln == L) a = v;
}
__device__ __forceinline__ void acc_end(long long* buf, long long& r, long long a, unsigned ln, unsigned L,
                                        long long v) {
  if (ln == L) {
    r += (v - a) + (1LL << 48);
    r |= (long long)(1ULL << 63);
  }
  direct(buf, ln, L, v);
}
// header word i for lane i of the header warp, gathered from the warp record with one shuffle
__device__ __forceinline__ void write_record(long long* buf, long long r, unsigned ln) {
  const unsigned w = warp();
  if (w >= (unsigned)CTAMAP_WARPS) return;
  const unsigned m = __activemask();
  long long* rec = buf + cta() * (CTAMAP_HDR_WORDS + CTAMAP_WARPS * CTAMAP_WARP_WORDS);
  // header source lane per header word: 0 <- 29, 1 <- 30, 3 <- 31, 4..7 <- 1..4 (start, waited, main, end clocks)
  const int src = ln == 0 ? 29 : ln == 1 ? 30 : ln == 3 ? 31 : (ln >= 4 && ln <= 7) ? (int)ln - 3 : (int)ln;
  const long long h = __shfl_sync(m, r, src);
  if (r != 0 || ln == 0)  // lane 0 always: marks the record as written
    rec[CTAMAP_HDR_WORDS + w * CTAMAP_WARP_WORDS + ln] = r;
  if (w == (unsigned)CTAMAP_HEADER_WARP && ln < CTAMAP_HDR_WORDS) {
    long long v = h;
    if (ln == 2) v = 0;
    else if (ln == 8) v = smid();
    else if (ln == 9) v = cta();
    else if (ln == 10) v = CTAMAP_WARPS;
    else if (ln == 11) v = CTAMAP_WARP_WORDS;
    else if (ln == 12) v = CTAMAP_MAGIC;
    else if (ln >= 13) v = 0;
    rec[ln] = v;
  }
}
}  // namespace ctamap

// file scope: names of the named phases / roles of the kernels in this translation unit
#define CTAMAP_PHASES(...)                                                                          \
  enum ctamap_phase_ids_ : int { ctamap_ph__base_ = 3, CTAMAP_FOR_EACH(CTAMAP_PH_ENUM_, __VA_ARGS__) \
                                 ctamap_ph__end_ };                                                  \
  static_assert(ctamap_ph__end_ - 4 <= CTAMAP_MAX_NAMED, "ctamap: at most 24 named phases");         \
  __device__ const char ctamap_phase_names[] = #__VA_ARGS__
#define CTAMAP_ROLES(...)                                                                    \
  enum ctamap_role_ids_ : int { CTAMAP_FOR_EACH(CTAMAP_ROLE_ENUM_, __VA_ARGS__) ctamap_role__end_ }; \
  __device__ const char ctamap_role_names[] = #__VA_ARGS__

#define CTAMAP_PARAM , long long* __restrict__ ctamap_buf
#define CTAMAP_ARG(p) , (p)
#define CTAMAP_FWD_PARAM , long long* __restrict__ ctamap_buf, long long& ctamap_r, long long& ctamap_a, \
                           unsigned ctamap_ln
#define CTAMAP_FWD , ctamap_buf, ctamap_r, ctamap_a, ctamap_ln

#define CTAMAP_START()                                                               \
  unsigned ctamap_ln = ctamap::lane();                                               \
  long long ctamap_r = 0, ctamap_a = 0;                                              \
  (void)ctamap_a;                                                                    \
  {                                                                                  \
    const long long ctamap_c_ = ctamap::clk();                                       \
    const long long ctamap_g_ = ctamap::now();                                       \
    ctamap::keep(ctamap_buf, ctamap_r, ctamap_ln, 1, ctamap_c_);                     \
    ctamap::keep(ctamap_buf, ctamap_r, ctamap_ln, CTAMAP_LANE_GT_START, ctamap_g_);  \
  }                                                                                  \
  ((void)0)
#define CTAMAP_GT_(lane_)                                                        \
  do {                                                                           \
    const long long ctamap_g_ = ctamap::now();                                   \
    ctamap::keep(ctamap_buf, ctamap_r, ctamap_ln, lane_, ctamap_g_);             \
  } while (0)
#define CTAMAP_WAITED()                                                  \
  do {                                                                   \
    ctamap::keep(ctamap_buf, ctamap_r, ctamap_ln, 2, ctamap::clk());     \
    CTAMAP_GT_(CTAMAP_LANE_GT_WAITED);                                   \
  } while (0)
#define CTAMAP_MAIN(dep) ctamap::keep(ctamap_buf, ctamap_r, ctamap_ln, 3, ctamap::clk_after(dep))
#define CTAMAP_ROLE(name) ctamap::keep(ctamap_buf, ctamap_r, ctamap_ln, 0, (long long)(ctamap_role_##name) + 1)
#define CTAMAP_PHASE(name) ctamap::keep(ctamap_buf, ctamap_r, ctamap_ln, 1 + (ctamap_ph_##name), ctamap::clk())
#define CTAMAP_PHASE_LAST(name) CTAMAP_PHASE(name)
#define CTAMAP_PHASE_FIRST(name) ctamap::keep_first(ctamap_buf, ctamap_r, ctamap_ln, 1 + (ctamap_ph_##name), ctamap::clk())
#define CTAMAP_PHASE_AFTER(name, dep) ctamap::keep(ctamap_buf, ctamap_r, ctamap_ln, 1 + (ctamap_ph_##name), ctamap::clk_after(dep))
// phase number (ctamap_ph_<name0> + i) for a runtime i: names declared consecutively (arrive0, arrive1, ...)
#define CTAMAP_PHASE_AT(name0, i)                                                                       \
  do {                                                                                                  \
    const unsigned ctamap_l_ = 1u + (unsigned)(ctamap_ph_##name0) + (unsigned)(i);                      \
    if (ctamap_l_ < (unsigned)CTAMAP_LANE_GT_START) ctamap::keep(ctamap_buf, ctamap_r, ctamap_ln, ctamap_l_, ctamap::clk()); \
  } while (0)
// guarded forms for loops: the mark (and its clock read) runs only where cond is true; cond must be warp-uniform.
// FIRST once: CTAMAP_PHASE_IF(x, i == 0); LAST once: CTAMAP_PHASE_IF(x, i == n - 1); sampled ACC every 4th pass:
// CTAMAP_ACC_BEGIN_IF(x, (i & 3) == 0) ... CTAMAP_ACC_END_IF(x, (i & 3) == 0) (the record's count says how many).
#define CTAMAP_PHASE_IF(name, cond) \
  do {                              \
    if (cond) CTAMAP_PHASE(name);   \
  } while (0)
#define CTAMAP_ACC_BEGIN_IF(name, cond) \
  do {                                  \
    if (cond) CTAMAP_ACC_BEGIN(name);   \
  } while (0)
#define CTAMAP_ACC_END_IF(name, cond) \
  do {                                \
    if (cond) CTAMAP_ACC_END(name);   \
  } while (0)
#define CTAMAP_ACC_BEGIN(name) ctamap::acc_begin(ctamap_a, ctamap_ln, 1 + (ctamap_ph_##name), ctamap::clk())
#define CTAMAP_ACC_END(name) ctamap::acc_end(ctamap_buf, ctamap_r, ctamap_a, ctamap_ln, 1 + (ctamap_ph_##name), ctamap::clk())
#define CTAMAP_END()                                                     \
  do {                                                                   \
    ctamap::keep(ctamap_buf, ctamap_r, ctamap_ln, 4, ctamap::clk());     \
    CTAMAP_GT_(CTAMAP_LANE_GT_END);                                      \
    ctamap::write_record(ctamap_buf, ctamap_r, ctamap_ln);               \
  } while (0)

#if CTAMAP_LEVEL < 2
#undef CTAMAP_ROLE
#define CTAMAP_ROLE(name) ((void)0)
#endif
#if CTAMAP_LEVEL < 3
#undef CTAMAP_PHASE
#undef CTAMAP_PHASE_FIRST
#undef CTAMAP_PHASE_AFTER
#undef CTAMAP_PHASE_AT
#undef CTAMAP_ACC_BEGIN
#undef CTAMAP_ACC_END
#define CTAMAP_PHASE(name) ((void)0)
#define CTAMAP_PHASE_FIRST(name) ((void)0)
#define CTAMAP_PHASE_AFTER(name, dep) ((void)0)
#define CTAMAP_PHASE_AT(name0, i) ((void)0)
#define CTAMAP_ACC_BEGIN(name) ((void)0)
#define CTAMAP_ACC_END(name) ((void)0)
#endif

#else  // ------------------------------------------------------------- off: compiles to nothing

#define CTAMAP_PHASES(...) static_assert(true, "")
#define CTAMAP_ROLES(...) static_assert(true, "")
#define CTAMAP_PARAM
#define CTAMAP_ARG(p)
#define CTAMAP_FWD_PARAM
#define CTAMAP_FWD
#define CTAMAP_START() ((void)0)
#define CTAMAP_WAITED() ((void)0)
#define CTAMAP_MAIN(dep) ((void)0)
#define CTAMAP_ROLE(name) ((void)0)
#define CTAMAP_PHASE(name) ((void)0)
#define CTAMAP_PHASE_LAST(name) ((void)0)
#define CTAMAP_PHASE_FIRST(name) ((void)0)
#define CTAMAP_PHASE_AFTER(name, dep) ((void)0)
#define CTAMAP_PHASE_AT(name0, i) ((void)0)
#define CTAMAP_PHASE_IF(name, cond) ((void)0)
#define CTAMAP_ACC_BEGIN(name) ((void)0)
#define CTAMAP_ACC_END(name) ((void)0)
#define CTAMAP_ACC_BEGIN_IF(name, cond) ((void)0)
#define CTAMAP_ACC_END_IF(name, cond) ((void)0)
#define CTAMAP_END() ((void)0)

#endif
