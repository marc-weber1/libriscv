#pragma once
#include "common.hpp" // LIKELY
#include <cmath> // std::fma for spec-compliant FMA (rv32f_fmadd)
#include <cstdint>
#include <type_traits>
#include <utility>
#ifdef _MSC_VER
#include <intrin.h> // __umulh
#endif

#ifdef __APPLE__
#include "TargetConditionals.h" // TARGET_* macros
#endif

#ifdef __GNUG__
#define RISCV_NOINLINE __attribute__((noinline))
#define RISCV_UNREACHABLE() __builtin_unreachable()
#define RISCV_EXPORT __attribute__((visibility("default")))
#else
#define RISCV_NOINLINE    /* */
#define RISCV_UNREACHABLE()  /* */
#  ifdef _MSC_VER
#    define RISCV_EXPORT __declspec(dllexport)
#  else
#    define RISCV_EXPORT      /* */
#  endif
#endif

#ifdef RISCV_32I
#define INSTANTIATE_32_IF_ENABLED(x) template struct x<4>
#else
#define INSTANTIATE_32_IF_ENABLED(x) /* */
#endif

#ifdef RISCV_64I
#define INSTANTIATE_64_IF_ENABLED(x) template struct x<8>
#else
#define INSTANTIATE_64_IF_ENABLED(x) /* */
#endif

#ifdef RISCV_128I
#define INSTANTIATE_128_IF_ENABLED(x) template struct x<16>
#else
#define INSTANTIATE_128_IF_ENABLED(x) /* */
#endif

namespace riscv
{
	// Signed DIV/REM with RISC-V semantics (no trap on div-by-zero or overflow).
	// Fast path: unsigned (src2+1) > 1 excludes both zero and -1 in one compare.
	template <typename T>
	static inline T rv_div(T src1, T src2) noexcept
	{
		using S = typename std::make_signed<T>::type;
		if (LIKELY(T(src2 + 1) > T(1)))
			return T(S(src1) / S(src2));
		// div-by-zero => -1; signed overflow (INT_MIN / -1) => INT_MIN.
		return (src2 == 0) ? T(-1) : T(T(0) - src1);
	}

	template <typename T>
	static inline T rv_rem(T src1, T src2) noexcept
	{
		using S = typename std::make_signed<T>::type;
		if (LIKELY(T(src2 + 1) > T(1)))
			return T(S(src1) % S(src2));
		// rem-by-zero => dividend; signed overflow => 0.
		return (src2 == 0) ? src1 : T(0);
	}

	// Upper 64 bits of a 64x64 multiply (MULH/MULHU/MULHSU and RVV vmulh).
	// Without __int128 the signed variants correct the unsigned high half:
	// a negative operand is 2^64 too large when read as unsigned.
#if defined(_MSC_VER)
	static inline uint64_t mulhu64(uint64_t a, uint64_t b) noexcept {
		return __umulh(a, b);
	}
	static inline uint64_t mulhi64(uint64_t a, uint64_t b) noexcept {
		return (uint64_t)__mulh((int64_t)a, (int64_t)b);
	}
	static inline uint64_t mulhsu64(uint64_t a, uint64_t b) noexcept {
		return __umulh(a, b);
	}
#elif defined(__SIZEOF_INT128__)
	static inline uint64_t mulhu64(uint64_t a, uint64_t b) noexcept {
		return uint64_t((__uint128_t(a) * __uint128_t(b)) >> 64u);
	}
	static inline uint64_t mulhi64(uint64_t a, uint64_t b) noexcept {
		return uint64_t((__int128_t(int64_t(a)) * __int128_t(int64_t(b))) >> 64u);
	}
	static inline uint64_t mulhsu64(uint64_t a, uint64_t b) noexcept {
		return uint64_t((__int128_t(int64_t(a)) * __int128_t(b)) >> 64u);
	}
#else
	// Fallback: 32-bit partial products (stackoverflow.com/q/28868367, catid).
	static inline uint64_t MUL128(
		uint64_t* r_hi,
		const uint64_t x,
		const uint64_t y)
	{
		const uint64_t x0 = (uint32_t)x, x1 = x >> 32;
		const uint64_t y0 = (uint32_t)y, y1 = y >> 32;
		const uint64_t p11 = x1 * y1, p01 = x0 * y1;
		const uint64_t p10 = x1 * y0, p00 = x0 * y0;

		const uint64_t middle = p10 + (p00 >> 32) + (uint32_t)p01;
		*r_hi = p11 + (middle >> 32) + (p01 >> 32);
		return (middle << 32) | (uint32_t)p00;
	}
	static inline uint64_t mulhu64(uint64_t a, uint64_t b) noexcept {
		uint64_t hi;
		MUL128(&hi, a, b);
		return hi;
	}
	static inline uint64_t mulhi64(uint64_t a, uint64_t b) noexcept {
		return mulhu64(a, b) - (int64_t(a) < 0 ? b : 0) - (int64_t(b) < 0 ? a : 0);
	}
	static inline uint64_t mulhsu64(uint64_t a, uint64_t b) noexcept {
		return mulhu64(a, b) - (int64_t(a) < 0 ? b : 0);
	}
#endif

	// Fused multiply-add. std::fma is exact where it is an instruction, but not
	// in every C library: Android's 32-bit ARM version is sometimes one bit off,
	// and loses the sign of a result that underflows to zero, while newlib rounds
	// twice. So, 32-bit ARM without the instruction does not use the C library.
	// Only with FCSR emulation, like the other costs of exact results.
#if defined(RISCV_FCSR) && defined(__arm__) && !defined(__ARM_FEATURE_FMA)
#define RISCV_SOFT_FMA
#endif

	// Rounds to nearest, ties to even, using only integers for finite operands.
	inline double soft_fma(double x, double y, double z) noexcept
	{
		// An infinite or NaN z absorbs any finite product, even one that overflows
		if (!std::isfinite(x) || !std::isfinite(y)) return x * y + z;
		if (!std::isfinite(z)) return z;
		// These round at most once. x * y + 0 would lose the sign of an underflow.
		if (x == 0.0 || y == 0.0) return x * y + z;
		if (z == 0.0) return x * y;

		struct Unpacked { uint64_t mantissa; int exponent; bool negative; };
		const auto unpack = [] (double value) -> Unpacked {
			uint64_t bits;
			__builtin_memcpy(&bits, &value, sizeof(bits));
			uint64_t mantissa = bits & 0xFFFFFFFFFFFFFull;
			int exponent = int(bits >> 52) & 0x7FF;
			if (exponent != 0) {
				mantissa |= 1ull << 52;
			} else { // Subnormal: move the leading one to bit 52
				const int shift = __builtin_clzll(mantissa) - 11;
				mantissa <<= shift;
				exponent = 1 - shift;
			}
			return { mantissa, exponent - 1075, (bits >> 63) != 0 };
		};
		const Unpacked a = unpack(x), b = unpack(y), c = unpack(z);

		// 128-bit magnitudes with the leading one in bit 124 or 125
		struct Wide { uint64_t hi, lo; };
		const uint64_t product_lo = a.mantissa * b.mantissa;
		Wide big { mulhu64(a.mantissa, b.mantissa) << 20 | product_lo >> 44, product_lo << 20 };
		Wide small { c.mantissa << 9, 0 };
		int exponent = a.exponent + b.exponent - 20;
		int distance = exponent - (c.exponent - 73);
		bool negative = a.negative != b.negative;
		const bool subtract = negative != c.negative;
		if (distance < 0) {
			std::swap(big, small);
			exponent -= distance;
			distance = -distance;
			negative = c.negative;
		}
		// Align, keeping the lost bits as a sticky bit
		if (distance >= 128) {
			small = { 0, 1 };
		} else if (distance >= 64) {
			const uint64_t lost = small.lo | (distance > 64 ? small.hi << (128 - distance) : 0);
			small = { 0, small.hi >> (distance - 64) | (lost != 0) };
		} else if (distance > 0) {
			const uint64_t lost = small.lo << (64 - distance);
			small = { small.hi >> distance,
				small.hi << (64 - distance) | small.lo >> distance | (lost != 0) };
		}
		if (subtract) {
			if (big.hi < small.hi || (big.hi == small.hi && big.lo < small.lo)) {
				std::swap(big, small);
				negative = !negative;
			}
			big.hi -= small.hi + (big.lo < small.lo);
			big.lo -= small.lo;
			if (big.hi == 0 && big.lo == 0) return 0.0;
		} else {
			big.lo += small.lo;
			big.hi += small.hi + (big.lo < small.lo);
		}

		// Round once, at the last bit of a normal or subnormal result
		const int length = big.hi ? 128 - __builtin_clzll(big.hi) : 64 - __builtin_clzll(big.lo);
		int last = exponent + length - 53;
		if (last < -1074) last = -1074;
		const int shift = last - exponent;
		uint64_t mantissa;
		if (shift <= 0) {
			mantissa = big.lo << -shift; // Exact, 53 bits or less
		} else if (shift > 128) {
			mantissa = 0; // Less than half of the smallest subnormal
		} else {
			// Split off the bit below the last one, and whether any follow it
			const int half = shift - 1;
			uint64_t kept, rest;
			if (half >= 64) {
				kept = big.hi >> (half - 64);
				rest = big.lo | (half > 64 ? big.hi << (128 - half) : 0);
			} else if (half > 0) {
				kept = big.hi << (64 - half) | big.lo >> half;
				rest = big.lo << (64 - half);
			} else {
				kept = big.lo; // 54 bits, so hi is zero
				rest = 0;
			}
			mantissa = kept >> 1;
			if ((kept & 1) && (rest != 0 || (mantissa & 1)))
				mantissa++;
		}
		uint64_t bits;
		if (last > 971)
			bits = 0x7FF0000000000000ull;
		else // A carry out of the mantissa increments the exponent
			bits = (uint64_t(last + 1074) << 52) + mantissa;
		bits |= uint64_t(negative) << 63;
		double result;
		__builtin_memcpy(&result, &bits, sizeof(result));
		return result;
	}
	inline float soft_fma(float x, float y, float z) noexcept
	{
		// The product is exact. Round the sum to odd, so that narrowing it to
		// float is the only rounding that matters.
		const double product = double(x) * double(y);
		const double addend = z;
		const double sum = product + addend;
		if (std::isfinite(sum)) {
			const double part = sum - product;
			const double error = (product - (sum - part)) + (addend - part);
			uint64_t bits;
			__builtin_memcpy(&bits, &sum, sizeof(bits));
			if (error != 0.0 && (bits & 1) == 0) {
				bits += ((error > 0.0) == (sum > 0.0)) ? 1 : -1;
				double odd;
				__builtin_memcpy(&odd, &bits, sizeof(odd));
				return float(odd);
			}
		}
		else if (std::isfinite(product)) return z;
		return float(sum);
	}
	template <typename F>
	static inline F rv_fma(F x, F y, F z) noexcept {
#ifdef RISCV_SOFT_FMA
		return soft_fma(x, y, z);
#else
		return std::fma(x, y, z);
#endif
	}
} // riscv


#ifndef ANTI_FINGERPRINTING_MASK_MICROS
#define ANTI_FINGERPRINTING_MASK_MICROS()  ~0x3LL
#endif
#ifndef ANTI_FINGERPRINTING_MASK_NANOS
#define ANTI_FINGERPRINTING_MASK_NANOS()   ~0x3FFFLL
#endif
