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
// so the host Slot of each kernel gives the whole list in the same order. A CTA's main is the lowest recorded warp's.
//
// Cost model (stamped build only). Each warp's 32-word record is held as one 64-bit register per lane.
// Each mark uses an ordered load from each CTA's reserved zero header word followed by a dependent %globaltimer read,
// then a compare/select into the owning lane. The load prevents a timer from issuing ahead of a deferred barrier;
// it adds latency and can change scheduling. No new CTA barrier or atomic is added. END stores 256 bytes per warp
// with one coalesced write. CTAMAP_EARLY=1 computes the address and identity at START. Compiler register allocation
// and occupancy must be measured with `ctamap check-kernel --build`; compare stamped and unstamped execution.
// Keep the CTA headers zero (Session.zero() does this). Historical overhead tables do not describe this ordered timer.
// Who writes. Default (µSmith App. H): one warp per CTA, CTAMAP_WRITERS=0; every other warp skips every mark. The CTA's
// start / waited / end are then that warp's: choose one that ends last. Warps with different roles need one writer each:
// CTAMAP_WRITERS=0,8 (nvcc splits -D at a comma: write -DCTAMAP_WRITERS=0\,8) records warps 0 and 8, and the host slot says writers=(0, 8).
// -DCTAMAP_WARPS=<n> instead records warps 0..n-1, for the one kernel under study.
//
// Record per CTA, at buf + cta * (16 + CTAMAP_WARPS * 32) int64 words (cta = linear block id; with CTAMAP_WRITERS,
// CTAMAP_WARPS is their number and record w is the w-th writer's):
//   header  0..15  not written by this header (zero after Session.zero()); older versions wrote a CTA header here
//           (start / waited / main / end timers and clocks, %smid, cta id, warps, magic CTAMAP_MAGIC) and the host
//           still reads such records.
//   warp w  (w < CTAMAP_WARPS; warp = linear thread id / 32), 32 words:
//           0      bits 0..7 role id + 1 (0: no role set), 8..15 warp + 1 (0: older writer), 16..31 %smid, 32..47 cta id mod 2^16,
//                  48..63 CTAMAP_WARP_MAGIC (the record was written by this version)
//           1,2,4 %clock64 at start / waited / end (frequency diagnostics only).
//           3,5..28 %globaltimer at main / named phases (at most 24); no average-frequency conversion.
//                  Bit 63 set: accumulated phase (CTAMAP_ACC_*), bits 0..46 = summed ns, bit 47 = by the plain timer,
//                  bits 48..62 = count mod 2^15. Legacy magic 0xC7A2 used clock cycles here.
//                  Builds with CTAMAP_ISSUE=1 write the next magics (CTAMAP_ISSUE_MAGIC_STEP) and may hold ISSUE stamps:
//                  bits 32..63 == CTAMAP_ISSUE_TAG, bits 0..31 = the timer's low half. In a packed half bit 31 is set
//                  for an ordered stamp and clear (half not 0) for an ISSUE stamp; bits 0..30 are the timer.
//           29,30,31  %globaltimer at start / waited / end of this warp
// The host parser is ctamap/record.py; tests/test_record.py checks these constants against it.
//
// Rules (enforced by `ctamap check-kernel`):
//   - CTAMAP_PARAM ends the kernel's parameter list; host launchers pass CTAMAP_ARG(ptr) (or append the pointer).
//   - CTAMAP_START() is the first statement; every path that leaves the kernel passes CTAMAP_END(), called by all
//     threads of the warp (each lane stores its own word: a lane that skips it loses that word).
//   - CTAMAP_WAITED() right after the dependency wait (griddepcontrol.wait / cudaGridDependencySynchronize / a flag
//     spin); omit it if the kernel has no dependency wait (the host then uses start).
//   - Marks are warp-collective: place them where the whole warp is converged (outside `if (elect_one)` blocks).
//   - Inside loops state the loop mode: CTAMAP_PHASE_LAST (last pass), CTAMAP_PHASE_FIRST (first pass) or
//     CTAMAP_ACC_BEGIN/END (summed time + count). Plain CTAMAP_PHASE outside loops. CTAMAP_PHASE_AT(name0, i) marks
//     phase name<i> of consecutively declared names (e.g. arrive0..arrive7) for a runtime index i.
//   - Communication kernels (docs/instrumenting-kernels.md "Communication kernels"): CTAMAP_SENT() after the warp's
//     last store to its peers, CTAMAP_WAIT() before its first poll (optional), CTAMAP_RECEIVED() after its poll loop
//     exits for every peer; NEVER a mark inside a spin / poll loop. Declare the phases sent, wait, received in
//     CTAMAP_PHASES. The _IF forms take a warp-uniform condition (e.g. "this warp moves data").
#pragma once

#define CTAMAP_MAGIC 0x43544D4150310000LL  // "CTMAP1\0\0": the CTA header magic of older versions (read by the host)
#define CTAMAP_WARP_MAGIC 0xC7A4  // bits 48..63 of warp word 0
#define CTAMAP_ISSUE_TAG 0x40000000  // high half of an unpacked ISSUE stamp; %globaltimer reaches it in 2116
#define CTAMAP_ISSUE_MAGIC_STEP 3  // 0xC7A4 / A5 / A6 -> 0xC7A7 / A8 / A9: the record may hold ISSUE stamps
#define CTAMAP_HDR_WORDS 16
#define CTAMAP_WARP_WORDS 32
#define CTAMAP_MAX_NAMED 24
#ifndef CTAMAP_PACKED
#define CTAMAP_PACKED 0
#endif
#ifndef CTAMAP_ISSUE  // 1: allow CTAMAP_PHASE_ISSUE / CTAMAP_ITER_ISSUE in this translation unit; changes the magic only
#define CTAMAP_ISSUE 0
#endif
#define CTAMAP_LANE_GT_START 29
#define CTAMAP_LANE_GT_WAITED 30
#define CTAMAP_LANE_GT_END 31

#if defined(CTAMAP_WRITERS) && defined(CTAMAP_WARPS)
#error "ctamap: give CTAMAP_WRITERS (these warps record) or CTAMAP_WARPS (warps 0..n-1 record), not both"
#endif
#ifndef CTAMAP_WARPS
#ifndef CTAMAP_WRITERS  // the warps of each CTA that record, e.g. 0 or 0,8; the host slot must agree
#define CTAMAP_WRITERS 0
#endif
#define CTAMAP_WARPS CTAMAP_NARG(CTAMAP_WRITERS)
#ifndef CTAMAP_GUARD
#define CTAMAP_GUARD 1
#endif
#endif
#ifndef CTAMAP_LOCAL_HEADER  // narrow the ordering read of the CTA-private global header, never user data
#define CTAMAP_LOCAL_HEADER 0
#endif
#ifndef CTAMAP_EARLY  // 1: START computes the record address and identity word, so the end of the warp only reads two
#define CTAMAP_EARLY 1  // clocks and stores (best when the end is on the critical path: PDL consumers, reductions);
#endif              // 0: END computes them (one register less, a longer end; best for short kernels without PDL)
#ifndef CTAMAP_GUARD  // 1: warps >= CTAMAP_WARPS skip every mark (one branch per mark); with CTAMAP_WARPS=1 the CTA
#define CTAMAP_GUARD 0  // is recorded by its warp 0 alone (CTA mode)
#endif
#ifndef CTAMAP_LEVEL  // 1: START/WAITED/MAIN/END only; 2: + ROLE; 3: + PHASE*/ACC* (the same source at any level)
#define CTAMAP_LEVEL 3
#endif
#if defined(CTAMAP_LOOP_TAG) && CTAMAP_LEVEL >= 3
#define CTAMAP_PACKED_MAGIC 0xC7A6
#else
#define CTAMAP_PACKED_MAGIC 0xC7A5
#endif
#if CTAMAP_ISSUE && CTAMAP_LEVEL >= 3
#define CTAMAP_REC_MAGIC_ ((CTAMAP_PACKED ? CTAMAP_PACKED_MAGIC : CTAMAP_WARP_MAGIC) + CTAMAP_ISSUE_MAGIC_STEP)
#else
#define CTAMAP_REC_MAGIC_ (CTAMAP_PACKED ? CTAMAP_PACKED_MAGIC : CTAMAP_WARP_MAGIC)
#endif
#ifndef CTAMAP_LOOPS  // ACC marks in loops: 0 none; 1 every one with the ordered timer; 2 those of waits (wait_*) with the plain timer
#define CTAMAP_LOOPS 2
#endif
#ifndef CTAMAP_ENDS_ONLY  // 1: no START and no WAITED timer, for measuring what those two cost; the records are not maps
#define CTAMAP_ENDS_ONLY 0
#endif
#ifndef CTAMAP_DIRECT  // 1: also store every mark to global memory at once (lane 0; the older design). For overhead
#define CTAMAP_DIRECT 0  // comparisons only (tests/gpu/overhead.py): FIRST / ACC keep register semantics.
#endif

// ------------------------------------------------------------------ name lists (FOR_EACH up to 48 names)
#define CTAMAP_CAT_(a, b) a##b
#define CTAMAP_CAT(a, b) CTAMAP_CAT_(a, b)
#define CTAMAP_NARG_(_1, _2, _3, _4, _5, _6, _7, _8, _9, _10, _11, _12, _13, _14, _15, _16, _17, _18, _19, _20, _21, \
                     _22, _23, _24, _25, _26, _27, _28, _29, _30, _31, _32, _33, _34, _35, _36, _37, _38, _39, _40, _41, _42, _43, _44, _45, _46, _47, _48, N, ...) N
#define CTAMAP_NARG(...) CTAMAP_NARG_(__VA_ARGS__, 48, 47, 46, 45, 44, 43, 42, 41, 40, 39, 38, 37, 36, 35, 34, 33, 32, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, \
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
#define CTAMAP_FE_25(m, x, ...) m(x) CTAMAP_FE_24(m, __VA_ARGS__)
#define CTAMAP_FE_26(m, x, ...) m(x) CTAMAP_FE_25(m, __VA_ARGS__)
#define CTAMAP_FE_27(m, x, ...) m(x) CTAMAP_FE_26(m, __VA_ARGS__)
#define CTAMAP_FE_28(m, x, ...) m(x) CTAMAP_FE_27(m, __VA_ARGS__)
#define CTAMAP_FE_29(m, x, ...) m(x) CTAMAP_FE_28(m, __VA_ARGS__)
#define CTAMAP_FE_30(m, x, ...) m(x) CTAMAP_FE_29(m, __VA_ARGS__)
#define CTAMAP_FE_31(m, x, ...) m(x) CTAMAP_FE_30(m, __VA_ARGS__)
#define CTAMAP_FE_32(m, x, ...) m(x) CTAMAP_FE_31(m, __VA_ARGS__)
#define CTAMAP_FE_33(m, x, ...) m(x) CTAMAP_FE_32(m, __VA_ARGS__)
#define CTAMAP_FE_34(m, x, ...) m(x) CTAMAP_FE_33(m, __VA_ARGS__)
#define CTAMAP_FE_35(m, x, ...) m(x) CTAMAP_FE_34(m, __VA_ARGS__)
#define CTAMAP_FE_36(m, x, ...) m(x) CTAMAP_FE_35(m, __VA_ARGS__)
#define CTAMAP_FE_37(m, x, ...) m(x) CTAMAP_FE_36(m, __VA_ARGS__)
#define CTAMAP_FE_38(m, x, ...) m(x) CTAMAP_FE_37(m, __VA_ARGS__)
#define CTAMAP_FE_39(m, x, ...) m(x) CTAMAP_FE_38(m, __VA_ARGS__)
#define CTAMAP_FE_40(m, x, ...) m(x) CTAMAP_FE_39(m, __VA_ARGS__)
#define CTAMAP_FE_41(m, x, ...) m(x) CTAMAP_FE_40(m, __VA_ARGS__)
#define CTAMAP_FE_42(m, x, ...) m(x) CTAMAP_FE_41(m, __VA_ARGS__)
#define CTAMAP_FE_43(m, x, ...) m(x) CTAMAP_FE_42(m, __VA_ARGS__)
#define CTAMAP_FE_44(m, x, ...) m(x) CTAMAP_FE_43(m, __VA_ARGS__)
#define CTAMAP_FE_45(m, x, ...) m(x) CTAMAP_FE_44(m, __VA_ARGS__)
#define CTAMAP_FE_46(m, x, ...) m(x) CTAMAP_FE_45(m, __VA_ARGS__)
#define CTAMAP_FE_47(m, x, ...) m(x) CTAMAP_FE_46(m, __VA_ARGS__)
#define CTAMAP_FE_48(m, x, ...) m(x) CTAMAP_FE_47(m, __VA_ARGS__)
#define CTAMAP_FOR_EACH(m, ...) CTAMAP_CAT(CTAMAP_FE_, CTAMAP_NARG(__VA_ARGS__))(m, __VA_ARGS__)
#define CTAMAP_PH_ENUM_(x) ctamap_ph_##x,
#define CTAMAP_ROLE_ENUM_(x) ctamap_role_##x,

#if defined(CTAMAP) && CTAMAP

namespace ctamap {
__device__ __forceinline__ unsigned cta() { return blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z); }
// A deferred CTA barrier may allow CS2R/globaltimer to issue before it releases. Tie the timer to a
// global load from each CTA's reserved zero header word so its issue waits for preceding memory barriers.
// The predicate also ties AFTER marks to their arithmetic result. Session.zero() clears every CTA header.
__device__ __forceinline__ long long ordered_now(long long* buf, unsigned dep = 0) {
  // Spread simultaneous ordered reads across L2 partitions instead of hammering one line.
  buf += cta() * (CTAMAP_HDR_WORDS + CTAMAP_WARPS * CTAMAP_WARP_WORDS);
  long long t;
  asm volatile("{ .reg .u32 v; .reg .pred p; "
#if CTAMAP_LOCAL_HEADER
               "ld.relaxed.cta.global.u32 v, [%1]; "
#else
               "ld.volatile.global.u32 v, [%1]; "
#endif
               "xor.b32 v, v, %2; "
               "setp.ne.b32 p, v, 2143289345; @p mov.u64 %0, %%globaltimer; @!p mov.u64 %0, 0; }"
               : "=l"(t) : "l"(buf), "r"(dep) : "memory");
  return t;
}
__device__ __forceinline__ long long now(long long* buf) { return ordered_now(buf); }
// The clock of an ACC mark. The ordered timer loads from memory first, in every pass: a pipelined GEMM took 54 to 65 % longer.
// A wait that polls ends when the value has come and the branch on it is taken, so the plain timer behind it is late enough. Behind a
// barrier (bar.sync, __syncthreads, a wgmma wait) it is not: use the _ORDERED marks there. At the begin of a wait, work that was issued
// before and has not finished counts as waiting.
__device__ constexpr bool is_wait(const char* s) { return s[0] == 'w' && s[1] == 'a' && s[2] == 'i' && s[3] == 't' && s[4] == '_'; }
template <bool kPlain>
__device__ __forceinline__ long long loop_now(long long* buf) {
  if constexpr (!kPlain) return now(buf);
  long long g;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g) :: "memory");
  return g;
}
#define CTAMAP_LOOP_CLOCK_(name) ctamap::loop_now<CTAMAP_LOOPS == 2 && ctamap::is_wait(#name)>(ctamap_buf)
__device__ __forceinline__ long long clk() {
  long long t;
  asm volatile("mov.u64 %0, %%clock64;" : "=l"(t));
  return t;
}
// AFTER cannot be hoisted above dep's computation; the one reserved NaN bit pattern records zero.
__device__ __forceinline__ long long now_after(float dep, long long* buf) {
  return ordered_now(buf, (unsigned)__float_as_int(dep));
}
__device__ __forceinline__ unsigned lane() {
  unsigned l;
  asm("mov.u32 %0, %%laneid;" : "=r"(l));
  return l;
}
__device__ __forceinline__ unsigned smid() {  // constant for the warp's lifetime: no volatile, the compiler may CSE it
  unsigned s;
  asm("mov.u32 %0, %%smid;" : "=r"(s));
  return s;
}
// 32-bit ids and offsets: a stamp slice is far below 2^32 words (32 GiB)
__device__ __forceinline__ unsigned warp() {
  return (threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z)) >> 5;
}
// word 0 of the warp record without the role: magic | cta id mod 2^16 | %smid
__device__ __forceinline__ long long ident(unsigned id) {
  return (long long)(((unsigned long long)CTAMAP_REC_MAGIC_ << 48) | ((unsigned long long)(id & 0xFFFFu) << 32) |
                     ((unsigned long long)smid() << 16) | ((unsigned long long)((warp() + 1) & 0xFFu) << 8));
}
// one bit per warp of the list; 0 if a warp is there twice or cannot exist
template <unsigned N>
__device__ constexpr unsigned long long bits(const unsigned (&w)[N]) {
  unsigned long long m = 0;
  bool ok = true;
  for (unsigned i = 0; i < N; ++i) {
    const unsigned x = w[i];
    ok = ok && x < 32 && !(m >> (x & 31) & 1);
    m |= 1ull << (x & 31);
  }
  return ok ? m : 0;
}
// which record of the CTA this warp writes; ~0u: none
__device__ __forceinline__ unsigned record() {
  const unsigned w = warp();
#ifdef CTAMAP_WRITERS
  constexpr unsigned writers[] = {CTAMAP_WRITERS};
  constexpr unsigned long long mask = bits(writers);
  static_assert(mask != 0, "ctamap: CTAMAP_WRITERS lists distinct warps of a CTA, 0..31");
  unsigned r = ~0u;
#pragma unroll
  for (unsigned i = 0; i < sizeof(writers) / sizeof(writers[0]); ++i)
    if (w == writers[i]) r = i;
  return r;
#else
  return w < (unsigned)CTAMAP_WARPS ? w : ~0u;
#endif
}
// word offset of lane ln's record word from the stamp pointer; ~0u for warps that record nothing
__device__ __forceinline__ unsigned slot(unsigned id, unsigned ln) {
  const unsigned w = record();
  return w != ~0u
             ? id * (CTAMAP_HDR_WORDS + CTAMAP_WARPS * CTAMAP_WARP_WORDS) + CTAMAP_HDR_WORDS + w * CTAMAP_WARP_WORDS + ln
             : ~0u;
}
// per-thread state of the stamped build: the record word r (lane ln holds word ln), the store offset o, whether this
// warp records (CTAMAP_GUARD; a constant otherwise).
struct St {
  long long r;
  unsigned ln, o;
  bool on;
};
// r = (ln == L) ? v : r as one compare and one 64-bit select: written in PTX so the compiler cannot turn a chain of
// them into a lane-divergent branch (it did, for nested conditionals)
__device__ __forceinline__ long long sel(long long r, unsigned ln, unsigned L, long long v) {
  long long o;
  asm("{ .reg .pred p; setp.eq.u32 p, %2, %3; selp.b64 %0, %1, %4, p; }" : "=l"(o) : "l"(v), "r"(ln), "r"(L), "l"(r));
  return o;
}
__device__ __forceinline__ void direct(long long* buf, const St& s, unsigned L, long long v) {
#if CTAMAP_DIRECT
  const unsigned o = slot(cta(), 0);
  if (s.ln == 0 && o != ~0u) buf[o + L] = v;
#endif
}
// keep v in lane L of the warp record register (a compare and a select)
__device__ __forceinline__ void keep(long long* buf, St& s, unsigned L, long long v) {
  s.r = sel(s.r, s.ln, L, v);
  direct(buf, s, L, v);
}
#if CTAMAP_PACKED
#if CTAMAP_DIRECT
#error "packed marks require register storage"
#endif
// Preserve both the partner mark and the identity/anchor lanes. Zero means absent.
__device__ __forceinline__ void phase(long long*, St& s, unsigned L, long long v, bool first = false) {
  unsigned lo = (unsigned)s.r, hi = (unsigned)((unsigned long long)s.r >> 32);
  const unsigned mark = (unsigned)v | 0x80000000u;
  if (L < CTAMAP_LANE_GT_START && s.ln == L && (!first || !lo)) lo = mark;
  if (L >= CTAMAP_LANE_GT_START && s.ln + CTAMAP_MAX_NAMED == L && (!first || !hi)) hi = mark;
  s.r = (long long)(((unsigned long long)hi << 32) | lo);
}
#else
__device__ __forceinline__ void phase(long long* buf, St& s, unsigned L, long long v) {
  keep(buf, s, L, v);
}
#endif
__device__ __forceinline__ void keep_first(long long* buf, St& s, unsigned L, long long v) {
#if CTAMAP_PACKED
  phase(buf, s, L, v, true);
#else
  s.r = sel(s.r, s.ln, s.r == 0 ? L : 32u, v);
#endif
  direct(buf, s, L, v);
}
// Only the lane owning this word needs its first timestamp. Skip later reads without changing
// the ordered timer, record layout, or ACC coverage.
__device__ __forceinline__ void mark_first(long long* buf, St& s, unsigned L) {
#if CTAMAP_DIRECT || CTAMAP_PACKED
  keep_first(buf, s, L, now(buf));  // preserve the diagnostic direct-store mode
#else
  if (s.ln == L && s.r == 0) s.r = now(buf);
#endif
}
// A mark without the ordering read: the time this instruction issued. Loads, stores and barriers before it may still
// be in flight, so their remaining time falls into the next phase. The stamp says so itself (see the record above):
// choosing the other high half costs no instruction, and the host labels exactly the phases that were marked this way.
__device__ __forceinline__ void phase_issue(long long* buf, St& s, unsigned L) {
  long long g;  // the 64-bit timer is a fixed-latency CS2R; %globaltimer_lo is a slower S2R
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g) :: "memory");
#if CTAMAP_PACKED
  const unsigned mark = (unsigned)g & 0x7fffffffu;
  unsigned lo = (unsigned)s.r, hi = (unsigned)((unsigned long long)s.r >> 32);
  if (L < CTAMAP_LANE_GT_START && s.ln == L) lo = mark;
  if (L >= CTAMAP_LANE_GT_START && s.ln + CTAMAP_MAX_NAMED == L) hi = mark;
  s.r = (long long)(((unsigned long long)hi << 32) | lo);
#else
  keep(buf, s, L, (long long)(((unsigned long long)CTAMAP_ISSUE_TAG << 32) | (unsigned)g));
#endif
}
__device__ __forceinline__ void keep_role(St& s, long long role1) { s.r = sel(s.r, s.ln, 0, (s.r & ~0xFFLL) | role1); }
// accumulated phase in lane L, modulo 2^64: begin subtracts the clock, end adds it back plus one count (2^48) and
// sets bit 63; after n passes lane L holds 2^63 | n * 2^48 | summed nanoseconds. No extra register.
__device__ __forceinline__ void acc_begin(St& s, unsigned L, long long v) {
  s.r = sel(s.r, s.ln, L, (long long)((unsigned long long)s.r - (unsigned long long)v));
}
__device__ __forceinline__ void acc_end(long long* buf, St& s, unsigned L, long long v) {
  s.r = sel(s.r, s.ln, L, (long long)(((unsigned long long)s.r + (unsigned long long)v + (1ull << 48)) | (1ull << 63)));
  direct(buf, s, L, v);
}
// the same with the plain timer: bit 47 says so to the host
__device__ __forceinline__ void acc_end_plain(long long* buf, St& s, unsigned L, long long v) {
  acc_end(buf, s, L, v);
  s.r = sel(s.r, s.ln, L, (long long)((unsigned long long)s.r | (1ull << 47)));
}
__device__ __forceinline__ void place(St& s) {  // record address + identity word
  const unsigned id = cta();
  s.o = slot(id, s.ln);
  s.r = sel(s.r, s.ln, 0, s.r | ident(id));
}
__device__ __forceinline__ St begin(long long* buf) {
  St s;
  s.ln = lane();
  s.r = 0;
  s.o = ~0u;
  s.on = CTAMAP_GUARD ? record() != ~0u : true;
#if CTAMAP_ENDS_ONLY
  if (s.on) place(s);
  return s;
#endif
  if (!s.on) return s;  // never taken without CTAMAP_GUARD
  const long long c = clk();
#if defined(CTAMAP_ENTRY_CLOCK) && CTAMAP_ENTRY_CLOCK
  // Only before any user work, barrier, or PDL wait. All subsequent reads stay ordered.
  long long g;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g) :: "memory");
#else
  const long long g = now(buf);
#endif
  s.r = sel(s.r, s.ln, 1, c);
  s.r = sel(s.r, s.ln, CTAMAP_LANE_GT_START, g);
#if CTAMAP_EARLY
  if (s.on) place(s);
#endif
  return s;
}
// The warp end: clock anchor, ordered globaltimer, and one coalesced store (lane ln writes word ln).
__device__ __forceinline__ void finish(long long* buf, St& s) {
  const long long c = clk();
  const long long g = now(buf);
  s.r = sel(s.r, s.ln, 4, c);
  s.r = sel(s.r, s.ln, CTAMAP_LANE_GT_END, g);
#if !CTAMAP_EARLY
  place(s);
#endif
  if (s.o != ~0u) buf[s.o] = s.r;
}
}  // namespace ctamap

// file scope: names of the named phases / roles of the kernels in this translation unit
#define CTAMAP_PHASES(...)                                                                          \
  enum ctamap_phase_ids_ : int { ctamap_ph__base_ = 3, CTAMAP_FOR_EACH(CTAMAP_PH_ENUM_, __VA_ARGS__) \
                                 ctamap_ph__end_ };                                                  \
  static_assert(ctamap_ph__end_ - 4 <= CTAMAP_MAX_NAMED * (1 + CTAMAP_PACKED), "ctamap: too many phases");         \
  __device__ const char ctamap_phase_names[] = #__VA_ARGS__
#define CTAMAP_ROLES(...)                                                                    \
  enum ctamap_role_ids_ : int { CTAMAP_FOR_EACH(CTAMAP_ROLE_ENUM_, __VA_ARGS__) ctamap_role__end_ }; \
  __device__ const char ctamap_role_names[] = #__VA_ARGS__

#define CTAMAP_PARAM , long long* __restrict__ ctamap_buf
#define CTAMAP_ARG(p) , (p)
#define CTAMAP_FWD_PARAM , long long* __restrict__ ctamap_buf, ctamap::St& ctamap_s
#define CTAMAP_FWD , ctamap_buf, ctamap_s
#if CTAMAP_GUARD
#define CTAMAP_ON_(stmt) \
  do {                   \
    if (ctamap_s.on) {   \
      stmt;              \
    }                    \
  } while (0)
#else
#define CTAMAP_ON_(stmt) \
  do {                   \
    stmt;                \
  } while (0)
#endif

#if CTAMAP_ENDS_ONLY
#define CTAMAP_WAITED() ((void)0)
#else
#define CTAMAP_WAITED()                                                                                        \
  CTAMAP_ON_(ctamap::keep(ctamap_buf, ctamap_s, 2, ctamap::clk());                                            \
             ctamap::keep(ctamap_buf, ctamap_s, CTAMAP_LANE_GT_WAITED, ctamap::now(ctamap_buf)))
#endif
#define CTAMAP_START() ctamap::St ctamap_s = ctamap::begin(ctamap_buf)
#define CTAMAP_MAIN(dep) CTAMAP_ON_(ctamap::keep(ctamap_buf, ctamap_s, 3, ctamap::now_after(dep, ctamap_buf)))
#define CTAMAP_ROLE(name) CTAMAP_ON_(ctamap::keep_role(ctamap_s, (long long)(ctamap_role_##name) + 1))
#define CTAMAP_PHASE(name) CTAMAP_ON_(ctamap::phase(ctamap_buf, ctamap_s, 1 + (ctamap_ph_##name), ctamap::now(ctamap_buf)))
// Submission time, not completion. Never right after a barrier, fence or wait (docs/instrumenting-kernels.md).
#define CTAMAP_PHASE_ISSUE(name) \
  CTAMAP_ON_(CTAMAP_ISSUE_ON_; ctamap::phase_issue(ctamap_buf, ctamap_s, 1 + (ctamap_ph_##name)))
#define CTAMAP_ISSUE_ON_ static_assert(CTAMAP_ISSUE, "ctamap: ISSUE marks need CTAMAP_ISSUE=1 (it sets the record magic)")
#define CTAMAP_PHASE_LAST(name) CTAMAP_PHASE(name)
#define CTAMAP_PHASE_FIRST(name) \
  CTAMAP_ON_(ctamap::mark_first(ctamap_buf, ctamap_s, 1 + (ctamap_ph_##name)))
#define CTAMAP_PHASE_AFTER(name, dep) \
  CTAMAP_ON_(ctamap::phase(ctamap_buf, ctamap_s, 1 + (ctamap_ph_##name), ctamap::now_after(dep, ctamap_buf)))
// phase number (ctamap_ph_<name0> + i) for a runtime i: names declared consecutively (arrive0, arrive1, ...)
#define CTAMAP_PHASE_AT(name0, i)                                                                    \
  CTAMAP_ON_(const unsigned long long ctamap_i_ = (unsigned long long)(i);                           \
             if (ctamap_i_ < (unsigned)(ctamap_ph__end_ - ctamap_ph_##name0))                        \
               ctamap::phase(ctamap_buf, ctamap_s, 1u + ctamap_ph_##name0 + (unsigned)ctamap_i_,     \
                             ctamap::now(ctamap_buf)))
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
// ACC_BEGIN and ACC_END of a name must pair up on every pass (a BEGIN without its END leaves the sum undefined)
#if CTAMAP_LOOPS
#define CTAMAP_ACC_BEGIN(name) CTAMAP_ON_(ctamap::acc_begin(ctamap_s, 1 + (ctamap_ph_##name), CTAMAP_LOOP_CLOCK_(name)))
#define CTAMAP_ACC_END(name)                                                                                     \
  CTAMAP_ON_(if constexpr (CTAMAP_LOOPS == 2 && ctamap::is_wait(#name))                                          \
                 ctamap::acc_end_plain(ctamap_buf, ctamap_s, 1 + (ctamap_ph_##name), CTAMAP_LOOP_CLOCK_(name));  \
             else ctamap::acc_end(ctamap_buf, ctamap_s, 1 + (ctamap_ph_##name), ctamap::now(ctamap_buf)))
// for a wait that is no poll (a barrier): always the ordered timer
#define CTAMAP_ACC_BEGIN_ORDERED(name) CTAMAP_ON_(ctamap::acc_begin(ctamap_s, 1 + (ctamap_ph_##name), ctamap::now(ctamap_buf)))
#define CTAMAP_ACC_END_ORDERED(name) CTAMAP_ON_(ctamap::acc_end(ctamap_buf, ctamap_s, 1 + (ctamap_ph_##name), ctamap::now(ctamap_buf)))
#else
#define CTAMAP_ACC_BEGIN_ORDERED(name) ((void)0)
#define CTAMAP_ACC_END_ORDERED(name) ((void)0)
#define CTAMAP_ACC_BEGIN(name) ((void)0)
#define CTAMAP_ACC_END(name) ((void)0)
#endif
#define CTAMAP_END() CTAMAP_ON_(ctamap::finish(ctamap_buf, ctamap_s))
// communication marks (docs/instrumenting-kernels.md "Communication kernels"): phases sent / wait / received, declared
// in CTAMAP_PHASES; never inside a spin / poll loop. Level 1 marks (the cross-GPU clock fit and the wait split need
// them), register-held like every mark. sent / received keep the last pass of a chunk loop, wait the first.
#define CTAMAP_SENT() CTAMAP_ON_(ctamap::phase(ctamap_buf, ctamap_s, 1 + (ctamap_ph_sent), ctamap::now(ctamap_buf)))
#define CTAMAP_WAIT() CTAMAP_ON_(ctamap::keep_first(ctamap_buf, ctamap_s, 1 + (ctamap_ph_wait), ctamap::now(ctamap_buf)))
#define CTAMAP_RECEIVED() CTAMAP_ON_(ctamap::phase(ctamap_buf, ctamap_s, 1 + (ctamap_ph_received), ctamap::now(ctamap_buf)))
// _IF: only where the warp-uniform cond holds (e.g. "this warp moves data": a warp without a chunk records nothing)
#define CTAMAP_SENT_IF(cond) \
  do {                       \
    if (cond) CTAMAP_SENT(); \
  } while (0)
#define CTAMAP_WAIT_IF(cond) \
  do {                       \
    if (cond) CTAMAP_WAIT(); \
  } while (0)
#define CTAMAP_RECEIVED_IF(cond) \
  do {                           \
    if (cond) CTAMAP_RECEIVED(); \
  } while (0)

#if CTAMAP_LEVEL < 2
#undef CTAMAP_ROLE
#define CTAMAP_ROLE(name) ((void)0)
#endif
#if CTAMAP_LEVEL < 3
#undef CTAMAP_PHASE
#undef CTAMAP_PHASE_ISSUE
#undef CTAMAP_PHASE_FIRST
#undef CTAMAP_PHASE_AFTER
#undef CTAMAP_PHASE_AT
#undef CTAMAP_ACC_BEGIN
#undef CTAMAP_ACC_END
#undef CTAMAP_ACC_BEGIN_ORDERED
#undef CTAMAP_ACC_END_ORDERED
#define CTAMAP_ACC_BEGIN_ORDERED(name) ((void)0)
#define CTAMAP_ACC_END_ORDERED(name) ((void)0)
#define CTAMAP_PHASE(name) ((void)0)
#define CTAMAP_PHASE_ISSUE(name) ((void)0)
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
#define CTAMAP_PHASE_ISSUE(name) ((void)0)
#define CTAMAP_PHASE_LAST(name) ((void)0)
#define CTAMAP_PHASE_FIRST(name) ((void)0)
#define CTAMAP_PHASE_AFTER(name, dep) ((void)0)
#define CTAMAP_PHASE_AT(name0, i) ((void)0)
#define CTAMAP_PHASE_IF(name, cond) ((void)0)
#define CTAMAP_ACC_BEGIN(name) ((void)0)
#define CTAMAP_ACC_END(name) ((void)0)
#define CTAMAP_ACC_BEGIN_ORDERED(name) ((void)0)
#define CTAMAP_ACC_END_ORDERED(name) ((void)0)
#define CTAMAP_ACC_BEGIN_IF(name, cond) ((void)0)
#define CTAMAP_ACC_END_IF(name, cond) ((void)0)
#define CTAMAP_END() ((void)0)
#define CTAMAP_SENT() ((void)0)
#define CTAMAP_WAIT() ((void)0)
#define CTAMAP_RECEIVED() ((void)0)
#define CTAMAP_SENT_IF(cond) ((void)0)
#define CTAMAP_WAIT_IF(cond) ((void)0)
#define CTAMAP_RECEIVED_IF(cond) ((void)0)

#endif

// Only for adjacent marks at the very same boundary. The two names own different lanes.
// Both marks use the same ordered clock read; the ACC still covers every iteration.
#if defined(CTAMAP) && CTAMAP && CTAMAP_LEVEL >= 3
#define CTAMAP_ACC_BEGIN_FIRST(name, first)                                                        \
  CTAMAP_ON_(const auto ctamap_t_ = ctamap::now(ctamap_buf);                                   \
             ctamap::keep_first(ctamap_buf, ctamap_s, 1 + ctamap_ph_##first, ctamap_t_);           \
             ctamap::acc_begin(ctamap_s, 1 + ctamap_ph_##name, ctamap_t_))
#define CTAMAP_ACC_END_FIRST(name, first)                                                          \
  CTAMAP_ON_(const auto ctamap_t_ = ctamap::now(ctamap_buf);                                   \
             ctamap::acc_end(ctamap_buf, ctamap_s, 1 + ctamap_ph_##name, ctamap_t_);               \
             ctamap::keep_first(ctamap_buf, ctamap_s, 1 + ctamap_ph_##first, ctamap_t_))
#else
#define CTAMAP_ACC_BEGIN_FIRST(name, first) ((void)0)
#define CTAMAP_ACC_END_FIRST(name, first) ((void)0)
#endif


#if defined(CTAMAP) && CTAMAP && CTAMAP_PACKED && CTAMAP_LEVEL >= 3
#undef CTAMAP_ACC_BEGIN
#undef CTAMAP_ACC_END
#undef CTAMAP_ACC_BEGIN_ORDERED
#undef CTAMAP_ACC_END_ORDERED
#define CTAMAP_ACC_BEGIN_ORDERED(...) CTAMAP_ACC_BEGIN()
#define CTAMAP_ACC_END_ORDERED(...) CTAMAP_ACC_BEGIN()
#undef CTAMAP_ACC_BEGIN_FIRST
#undef CTAMAP_ACC_END_FIRST
#define CTAMAP_ACC_BEGIN(...) static_assert(false, "packed phases do not support ACC")
#define CTAMAP_ACC_END(...) CTAMAP_ACC_BEGIN()
#define CTAMAP_ACC_BEGIN_FIRST(...) CTAMAP_ACC_BEGIN()
#define CTAMAP_ACC_END_FIRST(...) CTAMAP_ACC_BEGIN()
#endif

// One warp-uniform loop. Keep the low halves of lanes 27/28 available to packed timestamps.
#if defined(CTAMAP_LOOP_TAG) && defined(CTAMAP) && CTAMAP
#define CTAMAP_LOOP_DECLARE_(...) CTAMAP_PHASES(__VA_ARGS__)
#define CTAMAP_LOOP_ROLES_(...) CTAMAP_ROLES(__VA_ARGS__)
CTAMAP_LOOP_DECLARE_(CTAMAP_LOOP_NAMES);
CTAMAP_LOOP_ROLES_(CTAMAP_LOOP_ROLES);
static_assert(CTAMAP_PACKED && ctamap_ph__end_ - 4 <= 46, "ctamap: loop metadata needs two halves");
#endif
#if defined(CTAMAP_LOOP_TAG) && defined(CTAMAP) && CTAMAP && CTAMAP_LEVEL >= 3
#define CTAMAP_LOOP_BEGIN() unsigned ctamap_count_ = 0
#define CTAMAP_ITERATION() const unsigned ctamap_iter_ = ctamap_count_; \
  if (ctamap_count_ != ~0u) ++ctamap_count_
// Loop.defines lays out contiguous repeats before loop_tail. Prove the offset
// fits once at compile time instead of checking each indexed phase twice.
#define CTAMAP_ITER(name) do {                                                                       \
  static_assert(ctamap_ph_##name##0 + (CTAMAP_LOOP_CAP - 1) * CTAMAP_LOOP_WIDTH < ctamap_ph_loop_tail, \
                "ctamap: iteration mark exceeds loop layout");                                       \
  CTAMAP_ON_(if (ctamap_iter_ < CTAMAP_LOOP_CAP)                                                     \
    ctamap::phase(ctamap_buf, ctamap_s, 1u + ctamap_ph_##name##0 + CTAMAP_LOOP_WIDTH * ctamap_iter_,  \
                  ctamap::now(ctamap_buf)));                                                         \
} while (0)
// CTAMAP_ITER without the ordering read; the same meaning and limits as CTAMAP_PHASE_ISSUE.
#define CTAMAP_ITER_ISSUE(name) do {                                                                 \
  static_assert(ctamap_ph_##name##0 + (CTAMAP_LOOP_CAP - 1) * CTAMAP_LOOP_WIDTH < ctamap_ph_loop_tail, \
                "ctamap: iteration mark exceeds loop layout");                                       \
  CTAMAP_ON_(CTAMAP_ISSUE_ON_; if (ctamap_iter_ < CTAMAP_LOOP_CAP)                                   \
    ctamap::phase_issue(ctamap_buf, ctamap_s, 1u + ctamap_ph_##name##0 + CTAMAP_LOOP_WIDTH * ctamap_iter_)); \
} while (0)
#define CTAMAP_LOOP_END() do { \
  if (ctamap_count_ > CTAMAP_LOOP_CAP) { CTAMAP_PHASE(loop_tail); } \
  CTAMAP_ON_(if (ctamap_s.ln == 27 || ctamap_s.ln == 28) { \
    const unsigned meta = ctamap_s.ln == 27 ? CTAMAP_LOOP_TAG : ctamap_count_; \
    ctamap_s.r = (long long)(((unsigned long long)meta << 32) | (unsigned)ctamap_s.r); }); \
} while (0)
#else
#define CTAMAP_LOOP_BEGIN() ((void)0)
#define CTAMAP_ITERATION() ((void)0)
#define CTAMAP_ITER(name) ((void)0)
#define CTAMAP_ITER_ISSUE(name) ((void)0)
#define CTAMAP_LOOP_END() ((void)0)
#endif
