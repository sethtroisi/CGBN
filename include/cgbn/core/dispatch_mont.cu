/***

Copyright (c) 2018-2019, NVIDIA CORPORATION.  All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a
copy of this software and associated documentation files (the "Software"),
to deal in the Software without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, sublicense,
and/or sell copies of the Software, and to permit persons to whom the
Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
IN THE SOFTWARE.

***/

namespace cgbn {

/****************************************************************************************************
 * Default dispatch: TPI >= 4 delegates to the existing subwarp/warp implementations.
 ****************************************************************************************************/
template<class core, uint32_t tpi>
class dispatch_mont_t {
  public:
  static const uint32_t LIMBS=core::LIMBS;

  __device__ __forceinline__ static void mont_mul(uint32_t &r, const uint32_t a, const uint32_t b, const uint32_t n, const uint32_t np0) {
    core::mont_mul_subwarp(r, a, b, n, np0);
  }

  __device__ __forceinline__ static void mont_mul(uint32_t r[LIMBS], const uint32_t a[LIMBS], const uint32_t b[LIMBS], const uint32_t n[LIMBS], const uint32_t np0) {
    core::mont_mul_subwarp(r, a, b, n, np0);
  }
};


/****************************************************************************************************
 * Shared TPI = 1 and TPI = 2 Montgomery multiplication kernels.
 *
 * - TPI = 1: single-thread, zero warp sync/shuffles, never padded (BITS = 32 * LIMBS).
 * - TPI = 2: lane 0 holds low half (limbs 0..LIMBS-1), lane 1 holds high half (limbs LIMBS..2*LIMBS-1),
 *            uses warp-wide inline shuffles and a ballot-free 2-lane carry epilogue; supports
 *            PADDING == 0 and PADDING == 1 (where PAD_THREAD = 1 and PAD_LIMB = LIMBS - 1).
 *
 * Multi-limb dispatch:
 * - Even LIMBS >= 2: 2-word (t0, t1) dual-accumulator (ra, ru) WMAD CIOS so every (madlo, madhi)
 *                    pair targets an even-aligned 64-bit register pair (IMAD.WIDE.U32 on sm_70+
 *                    with zero pair-realignment MOVs).
 * - Odd LIMBS >= 3:  single-accumulator 1-word paired CIOS.
 * Loops are unrolled for LIMBS <= 16 and rolled for LIMBS > 16 to bound compile time and register
 * pressure.
 ****************************************************************************************************/
template<uint32_t TPI, uint32_t LIMBS, uint32_t PADDING>
__device__ __forceinline__ void mont_normalize_small(uint32_t r[LIMBS], uint32_t ra[LIMBS], uint32_t r1,
                                                     const uint32_t n[LIMBS], const uint32_t sync) {
  if(TPI==1) {
    // Almost Montgomery reduction: r1 is 0 or 1, and U - n < R whenever r1 != 0
    if(r1!=0) {
      chain_t<LIMBS> sub_chain;
      #pragma unroll
      for(int32_t index=0;index<(int32_t)LIMBS;index++)
        ra[index]=sub_chain.sub(ra[index], n[index]);
    }
    mpset<LIMBS>(r, ra);
    return;
  }

  // TPI == 2: carry only flows from lane 0 to lane 1 (no ballot-based carry resolver needed)
  uint32_t group_thread=threadIdx.x & 1;
  uint32_t t, c;

  t=__shfl_sync(sync, r1, 0, 2);
  if(group_thread==0) {
    t=0;
    r1=0;
  }

  chain_t<LIMBS+1> add_chain;
  ra[0]=add_chain.add(ra[0], t);
  #pragma unroll
  for(int32_t index=1;index<(int32_t)LIMBS;index++)
    ra[index]=add_chain.add(ra[index], 0);
  c=add_chain.add(r1, 0);

  if(PADDING!=0) {
    c=(group_thread==1) ? ra[LIMBS-1] : 0;
    if(group_thread==1)
      ra[LIMBS-1]=0;
  }

  // Lane 0 has c==0; lane 1 has c in {0, 1}.  Skip subtraction when no instance in warp needs it.
  if(__any_sync(sync, c!=0)) {
    uint32_t mask=-__shfl_sync(sync, c, 1, 2);
    uint32_t borrow;

    chain_t<LIMBS+1> sub_chain;
    #pragma unroll
    for(int32_t index=0;index<(int32_t)LIMBS;index++)
      ra[index]=sub_chain.sub(ra[index], n[index] & mask);
    borrow=sub_chain.sub(0, 0);

    borrow=__shfl_sync(sync, borrow, 0, 2);
    if(group_thread==1) {
      // borrow is 0 or 0xFFFFFFFF (-1); sign-extended addition propagates -1 across all limbs
      chain_t<LIMBS> fix_chain;
      #pragma unroll
      for(int32_t index=0;index<(int32_t)LIMBS;index++)
        ra[index]=fix_chain.add(ra[index], borrow);
    }
    if(PADDING!=0 && group_thread==1)
      ra[LIMBS-1]=0;
  }
  mpset<LIMBS>(r, ra);
}

template<uint32_t TPI, uint32_t LIMBS, uint32_t PADDING, bool UNROLL>
struct mont_even_small_t {
  template<bool FIRST, bool MUL_SECOND>
  __device__ __forceinline__ static void step(uint32_t ra[LIMBS+2], uint32_t ru[LIMBS+1], uint32_t &c,
                                              const uint32_t a[LIMBS], const uint32_t t0, const uint32_t t1,
                                              const uint32_t n[LIMBS], const uint32_t np0, const uint32_t sync) {
    uint32_t q_in, q, t;

    /* FIRST HALF */
    if(FIRST) {
      #pragma unroll
      for(int32_t index=0;index<(int32_t)LIMBS;index+=2) {
        ra[index]=madlo(a[index], t0, 0);
        ra[index+1]=madhi(a[index], t0, 0);
      }

      q_in=(TPI==1) ? ra[0] : __shfl_sync(sync, ra[0], 0, 2);

      #pragma unroll
      for(int32_t index=0;index<(int32_t)LIMBS;index+=2) {
        ru[index]=madlo(a[index+1], t0, 0);
        ru[index+1]=madhi(a[index+1], t0, 0);
      }
    }
    else {
      chain_t<LIMBS+1> chain1;
      #pragma unroll
      for(int32_t index=0;index<(int32_t)LIMBS;index+=2) {
        ra[index]=chain1.madlo(a[index], t0, ra[index]);
        ra[index+1]=chain1.madhi(a[index], t0, ra[index+1]);
      }
      ra[LIMBS]=chain1.add(ra[LIMBS], 0);

      chain_t<LIMBS+2> chain2;
      ra[0]=chain2.add(ra[0], c);
      q_in=(TPI==1) ? ra[0] : __shfl_sync(sync, ra[0], 0, 2);
      #pragma unroll
      for(int32_t index=0;index<(int32_t)LIMBS;index+=2) {
        ru[index]=chain2.madlo(a[index+1], t0, ru[index]);
        ru[index+1]=chain2.madhi(a[index+1], t0, ru[index+1]);
      }
      ru[LIMBS]=chain2.add(ru[LIMBS], 0);
    }

    q=q_in*np0;

    chain_t<LIMBS+2> chain3;
    t=chain3.madlo(n[0], q, ra[0]);
    ra[1]=chain3.madhi(n[0], q, ra[1]);
    if(TPI==2)
      t=__shfl_xor_sync(sync, t, 1, 2);
    else
      t=0;
    #pragma unroll
    for(int32_t index=2;index<(int32_t)LIMBS;index+=2) {
      ra[index]=chain3.madlo(n[index], q, ra[index]);
      ra[index+1]=chain3.madhi(n[index], q, ra[index+1]);
    }
    if(FIRST)
      ra[LIMBS]=chain3.add(t, 0);
    else
      ra[LIMBS]=chain3.add(ra[LIMBS], t);
    ra[LIMBS+1]=chain3.add(0, 0);

    chain_t<LIMBS+1> chain4;
    #pragma unroll
    for(int32_t index=0;index<(int32_t)LIMBS;index+=2) {
      ru[index]=chain4.madlo(n[index+1], q, ru[index]);
      ru[index+1]=chain4.madhi(n[index+1], q, ru[index+1]);
    }
    if(FIRST)
      ru[LIMBS]=chain4.add(0, 0);
    else
      ru[LIMBS]=chain4.add(ru[LIMBS], 0);

    /* SECOND HALF */
    if(MUL_SECOND) {
      chain_t<LIMBS+1> chain5;
      #pragma unroll
      for(int32_t index=0;index<(int32_t)LIMBS;index+=2) {
        ru[index]=chain5.madlo(a[index], t1, ru[index]);
        ru[index+1]=chain5.madhi(a[index], t1, ru[index+1]);
      }
      ru[LIMBS]=chain5.add(ru[LIMBS], 0);

      chain_t<LIMBS+1> chain6;
      ru[0]=chain6.add(ru[0], ra[1]);
      q_in=(TPI==1) ? ru[0] : __shfl_sync(sync, ru[0], 0, 2);
      #pragma unroll
      for(int32_t index=0;index<(int32_t)LIMBS;index+=2) {
        ra[index+2]=chain6.madlo(a[index+1], t1, ra[index+2]);
        ra[index+3]=chain6.madhi(a[index+1], t1, ra[index+3]);
      }
    }
    else {
      chain_t<LIMBS+1> chain6;
      ru[0]=chain6.add(ru[0], ra[1]);
      q_in=(TPI==1) ? ru[0] : __shfl_sync(sync, ru[0], 0, 2);
      #pragma unroll
      for(int32_t index=0;index<(int32_t)LIMBS;index++)
        ra[index+2]=chain6.add(ra[index+2], 0);
    }

    q=q_in*np0;

    chain_t<LIMBS+2> chain7;
    t=chain7.madlo(n[0], q, ru[0]);
    c=chain7.madhi(n[0], q, ru[1]);
    if(TPI==2)
      t=__shfl_xor_sync(sync, t, 1, 2);
    else
      t=0;
    #pragma unroll
    for(int32_t index=0;index<(int32_t)LIMBS-2;index+=2) {
      ru[index]=chain7.madlo(n[index+2], q, ru[index+2]);
      ru[index+1]=chain7.madhi(n[index+2], q, ru[index+3]);
    }
    ru[LIMBS-2]=chain7.add(ru[LIMBS], t);
    ru[LIMBS-1]=chain7.add(0, 0);
    ru[LIMBS]=0;

    chain_t<LIMBS+1> chain8;
    #pragma unroll
    for(int32_t index=0;index<(int32_t)LIMBS;index+=2) {
      ra[index]=chain8.madlo(n[index+1], q, ra[index+2]);
      ra[index+1]=chain8.madhi(n[index+1], q, ra[index+3]);
    }
    ra[LIMBS]=chain8.add(0, 0);
    ra[LIMBS+1]=0;
  }

  __device__ __forceinline__ static void run(uint32_t r[LIMBS], const uint32_t a[LIMBS], const uint32_t b[LIMBS],
                                             const uint32_t n[LIMBS], const uint32_t np0, const uint32_t sync) {
    uint32_t ra[LIMBS+2], ru[LIMBS+1], c=0, t0, t1, r1;

    // Lane 0 first word pair
    t0=(TPI==1) ? b[0] : __shfl_sync(sync, b[0], 0, 2);
    t1=(TPI==1) ? b[1] : __shfl_sync(sync, b[1], 0, 2);
    step<true, true>(ra, ru, c, a, t0, t1, n, np0, sync);

    if(UNROLL) {
      #pragma unroll
      for(int32_t word=2;word<(int32_t)LIMBS;word+=2) {
        t0=(TPI==1) ? b[word] : __shfl_sync(sync, b[word], 0, 2);
        t1=(TPI==1) ? b[word+1] : __shfl_sync(sync, b[word+1], 0, 2);
        step<false, true>(ra, ru, c, a, t0, t1, n, np0, sync);
      }
      if(TPI==2) {
        #pragma unroll
        for(int32_t word=0;word<(int32_t)LIMBS-2;word+=2) {
          t0=__shfl_sync(sync, b[word], 1, 2);
          t1=__shfl_sync(sync, b[word+1], 1, 2);
          step<false, true>(ra, ru, c, a, t0, t1, n, np0, sync);
        }
      }
    }
    else {
      #pragma nounroll
      for(int32_t word=2;word<(int32_t)LIMBS;word+=2) {
        t0=(TPI==1) ? b[word] : __shfl_sync(sync, b[word], 0, 2);
        t1=(TPI==1) ? b[word+1] : __shfl_sync(sync, b[word+1], 0, 2);
        step<false, true>(ra, ru, c, a, t0, t1, n, np0, sync);
      }
      if(TPI==2) {
        #pragma nounroll
        for(int32_t word=0;word<(int32_t)LIMBS-2;word+=2) {
          t0=__shfl_sync(sync, b[word], 1, 2);
          t1=__shfl_sync(sync, b[word+1], 1, 2);
          step<false, true>(ra, ru, c, a, t0, t1, n, np0, sync);
        }
      }
    }

    if(TPI==2) {
      t0=__shfl_sync(sync, b[LIMBS-2], 1, 2);
      if(PADDING==0) {
        t1=__shfl_sync(sync, b[LIMBS-1], 1, 2);
        step<false, true>(ra, ru, c, a, t0, t1, n, np0, sync);
      }
      else {
        step<false, false>(ra, ru, c, a, t0, 0, n, np0, sync);
      }
    }

    chain_t<LIMBS+1> merge_chain;
    ra[0]=merge_chain.add(ra[0], c);
    #pragma unroll
    for(int32_t index=1;index<(int32_t)LIMBS;index++)
      ra[index]=merge_chain.add(ra[index], ru[index-1]);
    r1=merge_chain.add(ra[LIMBS], ru[LIMBS-1]);

    mont_normalize_small<TPI, LIMBS, PADDING>(r, ra, r1, n, sync);
  }
};

template<uint32_t TPI, uint32_t LIMBS, uint32_t PADDING, bool UNROLL>
struct mont_odd_small_t {
  template<bool FIRST, bool DO_MUL>
  __device__ __forceinline__ static void step(uint32_t x[LIMBS+1], const uint32_t a[LIMBS], const uint32_t t,
                                              const uint32_t n[LIMBS], const uint32_t np0, const uint32_t sync) {
    uint32_t q_in, q, t_lo, t_sh, x_top=0;

    if(DO_MUL) {
      if(FIRST) {
        #pragma unroll
        for(int32_t j=0;j<(int32_t)LIMBS;j+=2) {
          x[j]=madlo(a[j], t, 0);
          x[j+1]=madhi(a[j], t, 0);
        }

        q_in=(TPI==1) ? x[0] : __shfl_sync(sync, x[0], 0, 2);

        chain_t<LIMBS> chain2;
        #pragma unroll
        for(int32_t j=1;j<(int32_t)LIMBS-1;j+=2) {
          x[j]=chain2.madlo(a[j], t, x[j]);
          x[j+1]=chain2.madhi(a[j], t, x[j+1]);
        }
        x[LIMBS]=chain2.add(x[LIMBS], 0);
      }
      else {
        chain_t<LIMBS+2> chain1;
        #pragma unroll
        for(int32_t j=0;j<(int32_t)LIMBS;j+=2) {
          x[j]=chain1.madlo(a[j], t, x[j]);
          x[j+1]=chain1.madhi(a[j], t, x[j+1]);
        }
        x_top=chain1.add(0, 0);

        q_in=(TPI==1) ? x[0] : __shfl_sync(sync, x[0], 0, 2);

        chain_t<LIMBS+1> chain2;
        #pragma unroll
        for(int32_t j=1;j<(int32_t)LIMBS-1;j+=2) {
          x[j]=chain2.madlo(a[j], t, x[j]);
          x[j+1]=chain2.madhi(a[j], t, x[j+1]);
        }
        x[LIMBS]=chain2.add(x[LIMBS], 0);
        x_top=chain2.add(x_top, 0);
      }
    }
    else {
      q_in=(TPI==1) ? x[0] : __shfl_sync(sync, x[0], 0, 2);
    }

    q=q_in*np0;

    chain_t<LIMBS+2> chain3;
    t_lo=chain3.madlo(n[0], q, x[0]);
    x[1]=chain3.madhi(n[0], q, x[1]);
    #pragma unroll
    for(int32_t j=2;j<(int32_t)LIMBS;j+=2) {
      x[j]=chain3.madlo(n[j], q, x[j]);
      x[j+1]=chain3.madhi(n[j], q, x[j+1]);
    }
    x_top=chain3.add(x_top, 0);

    if(TPI==2)
      t_sh=__shfl_xor_sync(sync, t_lo, 1, 2);
    else
      t_sh=0;

    chain_t<LIMBS+1> chain4;
    #pragma unroll
    for(int32_t j=1;j<(int32_t)LIMBS-1;j+=2) {
      x[j-1]=chain4.madlo(n[j], q, x[j]);
      x[j]=chain4.madhi(n[j], q, x[j+1]);
    }
    x[LIMBS-1]=chain4.add(x[LIMBS], t_sh);
    x[LIMBS]=chain4.add(x_top, 0);
  }

  __device__ __forceinline__ static void run(uint32_t r[LIMBS], const uint32_t a[LIMBS], const uint32_t b[LIMBS],
                                             const uint32_t n[LIMBS], const uint32_t np0, const uint32_t sync) {
    uint32_t x[LIMBS+1], t;

    t=(TPI==1) ? b[0] : __shfl_sync(sync, b[0], 0, 2);
    step<true, true>(x, a, t, n, np0, sync);

    if(UNROLL) {
      #pragma unroll
      for(int32_t word=1;word<(int32_t)LIMBS;word++) {
        t=(TPI==1) ? b[word] : __shfl_sync(sync, b[word], 0, 2);
        step<false, true>(x, a, t, n, np0, sync);
      }
      if(TPI==2) {
        #pragma unroll
        for(int32_t word=0;word<(int32_t)LIMBS-(PADDING!=0);word++) {
          t=__shfl_sync(sync, b[word], 1, 2);
          step<false, true>(x, a, t, n, np0, sync);
        }
      }
    }
    else {
      #pragma nounroll
      for(int32_t word=1;word<(int32_t)LIMBS;word++) {
        t=(TPI==1) ? b[word] : __shfl_sync(sync, b[word], 0, 2);
        step<false, true>(x, a, t, n, np0, sync);
      }
      if(TPI==2) {
        #pragma nounroll
        for(int32_t word=0;word<(int32_t)LIMBS-(PADDING!=0);word++) {
          t=__shfl_sync(sync, b[word], 1, 2);
          step<false, true>(x, a, t, n, np0, sync);
        }
      }
    }
    if(TPI==2 && PADDING!=0)
      step<false, false>(x, a, 0, n, np0, sync);

    mont_normalize_small<TPI, LIMBS, PADDING>(r, x, x[LIMBS], n, sync);
  }
};

template<uint32_t TPI, uint32_t LIMBS, uint32_t PADDING, bool EVEN>
struct mont_dispatch_small_t {
  __device__ __forceinline__ static void run(uint32_t r[LIMBS], const uint32_t a[LIMBS], const uint32_t b[LIMBS],
                                             const uint32_t n[LIMBS], const uint32_t np0, const uint32_t sync) {
    mont_even_small_t<TPI, LIMBS, PADDING, (LIMBS<=16)>::run(r, a, b, n, np0, sync);
  }
};

template<uint32_t TPI, uint32_t LIMBS, uint32_t PADDING>
struct mont_dispatch_small_t<TPI, LIMBS, PADDING, false> {
  __device__ __forceinline__ static void run(uint32_t r[LIMBS], const uint32_t a[LIMBS], const uint32_t b[LIMBS],
                                             const uint32_t n[LIMBS], const uint32_t np0, const uint32_t sync) {
    mont_odd_small_t<TPI, LIMBS, PADDING, (LIMBS<=16)>::run(r, a, b, n, np0, sync);
  }
};


/****************************************************************************************************
 * TPI = 1 and TPI = 2 dispatch specializations
 ****************************************************************************************************/
template<class core>
class dispatch_mont_t<core, 1> {
  public:
  static const uint32_t LIMBS=core::LIMBS;

  __device__ __forceinline__ static void mont_mul(uint32_t &r, const uint32_t a, const uint32_t b, const uint32_t n, const uint32_t np0) {
    uint32_t p0, p1, q, c;

    p0=madlo(a, b, 0);
    p1=madhi(a, b, 0);
    q=p0*np0;
    p0=madlo_cc(n, q, p0);
    p1=madhic_cc(n, q, p1);
    c=addc(0, 0);
    r=(c!=0) ? (p1-n) : p1;
  }

  __device__ __forceinline__ static void mont_mul(uint32_t r[LIMBS], const uint32_t a[LIMBS], const uint32_t b[LIMBS], const uint32_t n[LIMBS], const uint32_t np0) {
    mont_dispatch_small_t<1, LIMBS, 0, (LIMBS%2==0)>::run(r, a, b, n, np0, 0);
  }
};

template<class core>
class dispatch_mont_t<core, 2> {
  public:
  static const uint32_t LIMBS=core::LIMBS;
  static const uint32_t PADDING=core::PADDING;

  __device__ __forceinline__ static void mont_mul(uint32_t &r, const uint32_t a, const uint32_t b, const uint32_t n, const uint32_t np0) {
    uint32_t sync=core::warp_sync_mask(), group_thread=threadIdx.x & 1;
    uint32_t r0, r1, r2, t, q, c;

    // Step 0: b from lane 0
    t=__shfl_sync(sync, b, 0, 2);
    r0=madlo(a, t, 0);
    r1=madhi(a, t, 0);

    q=__shfl_sync(sync, r0, 0, 2)*np0;
    r0=madlo_cc(n, q, r0);
    r1=madhic_cc(n, q, r1);
    r2=addc(0, 0);

    r0=__shfl_xor_sync(sync, r0, 1, 2);
    r0=add_cc(r0, r1);
    r1=addc(r2, 0);

    // Step 1: b from lane 1 (zero when PADDING!=0)
    if(PADDING==0) {
      t=__shfl_sync(sync, b, 1, 2);
      r0=madlo_cc(a, t, r0);
      r1=madhic_cc(a, t, r1);
      r2=addc(0, 0);
    }
    else {
      r2=0;
    }

    q=__shfl_sync(sync, r0, 0, 2)*np0;
    r0=madlo_cc(n, q, r0);
    r1=madhic_cc(n, q, r1);
    r2=addc(r2, 0);

    r0=__shfl_xor_sync(sync, r0, 1, 2);
    r0=add_cc(r0, r1);
    r1=addc(r2, 0);

    // Resolve lane 0's r1 into lane 1
    t=__shfl_sync(sync, r1, 0, 2);
    if(group_thread==0) {
      t=0;
      r1=0;
    }
    r0=add_cc(r0, t);
    c=addc(r1, 0);

    if(PADDING!=0) {
      // BITS=32: lane 1's r0 holds the carry at bit 32 (0 or 1)
      c=__shfl_sync(sync, r0, 1, 2);
      r=(group_thread==0) ? (r0-(n & -c)) : 0;
    }
    else {
      // BITS=64: lane 0 has c==0; lane 1 has c in {0, 1}
      if(__any_sync(sync, c!=0)) {
        uint32_t mask=-__shfl_sync(sync, c, 1, 2);
        r0=sub_cc(r0, n & mask);
        uint32_t borrow=subc(0, 0);
        borrow=__shfl_sync(sync, borrow, 0, 2);
        if(group_thread==1)
          r0+=borrow;
      }
      r=r0;
    }
  }

  __device__ __forceinline__ static void mont_mul(uint32_t r[LIMBS], const uint32_t a[LIMBS], const uint32_t b[LIMBS], const uint32_t n[LIMBS], const uint32_t np0) {
    uint32_t sync=core::warp_sync_mask();

    mont_dispatch_small_t<2, LIMBS, PADDING, (LIMBS%2==0)>::run(r, a, b, n, np0, sync);
  }
};

} /* namespace cgbn */
