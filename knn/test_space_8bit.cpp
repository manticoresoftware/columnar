// Copyright (c) 2026, Manticore Software LTD (https://manticoresearch.com)
// Licensed under the Apache License, Version 2.0.

// Regression test for the 8-bit scalar quantization distance kernels: the SIMD kernels of the current build
// (SSE / AVX2 / AVX-512) must give exactly the scalar result for every dimension, for extreme values, and must not
// read past the end of a vector. The distance functions of the 8-bit spaces must match the reference formulas.

#include "space.h"

#include <cstdio>
#include <cstring>
#include <random>

#if defined(_WIN32)
	#ifndef NOMINMAX
		#define NOMINMAX
	#endif
	#ifndef WIN32_LEAN_AND_MEAN
		#define WIN32_LEAN_AND_MEAN
	#endif
	#include <windows.h>
#else
	#include <sys/mman.h>
	#include <unistd.h>
#endif

using namespace knn;

static const size_t MAX_DIM = 2100;

// Every vector ends exactly at the start of an inaccessible page, so a read past its end crashes the test in any build,
// with any compiler and without a sanitizer (masked loads included: only the masked-in bytes may touch memory).
class GuardedBuffer_c
{
public:
	explicit GuardedBuffer_c ( size_t uMaxSize )
	{
#if defined(_WIN32)
		SYSTEM_INFO tInfo;
		GetSystemInfo ( &tInfo );
		m_uPage = tInfo.dwPageSize;
#else
		m_uPage = (size_t)sysconf ( _SC_PAGESIZE );
#endif
		m_uData = ( uMaxSize + m_uPage - 1 ) / m_uPage * m_uPage;
		size_t uTotal = m_uData + m_uPage;
#if defined(_WIN32)
		m_pBase = (uint8_t*)VirtualAlloc ( nullptr, uTotal, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE );
		DWORD uOld;
		m_bOk = m_pBase && VirtualProtect ( m_pBase + m_uData, m_uPage, PAGE_NOACCESS, &uOld );
#else
		void * pMem = mmap ( nullptr, uTotal, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0 );
		m_pBase = pMem==MAP_FAILED ? nullptr : (uint8_t*)pMem;
		m_bOk = m_pBase && mprotect ( m_pBase + m_uData, m_uPage, PROT_NONE )==0;
#endif
	}

	~GuardedBuffer_c()
	{
		if ( !m_pBase )
			return;
#if defined(_WIN32)
		VirtualFree ( m_pBase, 0, MEM_RELEASE );
#else
		munmap ( m_pBase, m_uData + m_uPage );
#endif
	}

	bool		IsOk() const				{ return m_bOk; }
	uint8_t *	Get ( size_t uSize ) const	{ return m_pBase + m_uData - uSize; }	// uSize bytes ending at the guard page

private:
	uint8_t *	m_pBase = nullptr;
	size_t		m_uPage = 0;
	size_t		m_uData = 0;
	bool		m_bOk = false;
};


static void FillValues ( uint8_t * pA, uint8_t * pB, size_t uDim, int iMode, std::mt19937 & tRng )
{
	for ( size_t i = 0; i < uDim; i++ )
		switch ( iMode )
		{
		case 0:		pA[i] = uint8_t ( tRng() ); pB[i] = uint8_t ( tRng() ); break;
		case 1:		pA[i] = 255; pB[i] = 255; break;
		case 2:		pA[i] = 255; pB[i] = 0; break;
		default:	pA[i] = 0; pB[i] = 255; break;
		}
}


static int L2Sqr8BitReference ( const uint8_t * pA, const uint8_t * pB, size_t uDim )
{
	int iRes = 0;
	for ( size_t i = 0; i < uDim; i++ )
	{
		int iDiff = int(pA[i]) - int(pB[i]);
		iRes += iDiff*iDiff;
	}

	return iRes;
}


static int IP8BitReference ( const uint8_t * pA, const uint8_t * pB, size_t uDim )
{
	int iRes = 0;
	for ( size_t i = 0; i < uDim; i++ )
		iRes += int(pA[i])*int(pB[i]);

	return iRes;
}


static bool CheckKernels ( const GuardedBuffer_c & tBufA, const GuardedBuffer_c & tBufB )
{
	std::mt19937 tRng ( 7 );
	for ( size_t uDim = 1; uDim <= MAX_DIM; uDim++ )
		for ( int iMode = 0; iMode < 4; iMode++ )
		{
			uint8_t * pA = tBufA.Get ( uDim );
			uint8_t * pB = tBufB.Get ( uDim );
			FillValues ( pA, pB, uDim, iMode, tRng );

			int iL2 = L2Sqr8BitKernel ( pA, pB, uDim );
			int iL2Ref = L2Sqr8BitReference ( pA, pB, uDim );
			if ( iL2!=iL2Ref )
			{
				std::fprintf ( stderr, "FAILED: L2 dim=%zu mode=%d got %d expected %d\n", uDim, iMode, iL2, iL2Ref );
				return false;
			}

			int iIP = IP8BitKernel ( pA, pB, uDim );
			int iIPRef = IP8BitReference ( pA, pB, uDim );
			if ( iIP!=iIPRef )
			{
				std::fprintf ( stderr, "FAILED: IP dim=%zu mode=%d got %d expected %d\n", uDim, iMode, iIP, iIPRef );
				return false;
			}
		}

	return true;
}


static bool CheckSpaces ( const GuardedBuffer_c & tBufA, const GuardedBuffer_c & tBufB )
{
	std::mt19937 tRng ( 11 );
	for ( size_t uDim = 1; uDim <= MAX_DIM; uDim++ )
	{
		int iMode = int ( uDim % 4 );

		// L2: m_fA * sum (a-b)^2
		{
			L2Space8BitFloat_c tSpace ( uDim );
			auto pParam = (DistFuncParamL2_t*)tSpace.get_dist_func_param();
			pParam->m_fA = 0.37f;
			uint8_t * pA = tBufA.Get ( tSpace.get_data_size() );
			uint8_t * pB = tBufB.Get ( tSpace.get_data_size() );
			FillValues ( pA, pB, uDim, iMode, tRng );

			float fGot = tSpace.get_dist_func() ( pA, pB, 0, 0, pParam );
			float fExpected = pParam->m_fA * L2Sqr8BitReference ( pA, pB, uDim );
			if ( fGot!=fExpected )
			{
				std::fprintf ( stderr, "FAILED: L2 space dim=%zu mode=%d got %f expected %f\n", uDim, iMode, fGot, fExpected );
				return false;
			}
		}

		// IP: k*dot + b + per-vector corrections stored in front of the codes. The vector start is not 4-byte aligned
		// for most dims here (vectors end at the guard page), so the corrections are read from unaligned addresses.
		// k and b are chosen so that k*dot+b gives the same float with or without FMA contraction.
		{
			IPSpace8BitFloat_c tSpace ( uDim );
			auto pParam = (DistFuncParamIP_t*)tSpace.get_dist_func_param();
			pParam->m_fK = 0.5f;
			pParam->m_fB = 0.25f;
			uint8_t * pA = tBufA.Get ( tSpace.get_data_size() );
			uint8_t * pB = tBufB.Get ( tSpace.get_data_size() );
			FillValues ( pA + sizeof(float), pB + sizeof(float), uDim, iMode, tRng );
			float fCorrA = 0.125f * float ( uDim % 7 ), fCorrB = -0.5f;
			memcpy ( pA, &fCorrA, sizeof(float) );
			memcpy ( pB, &fCorrB, sizeof(float) );

			float fGot = tSpace.get_dist_func() ( pA, pB, 0, 0, pParam );
			float fExpected = ( pParam->m_fK * float ( IP8BitReference ( pA + sizeof(float), pB + sizeof(float), uDim ) ) + pParam->m_fB ) + fCorrA + fCorrB;
			if ( fGot!=fExpected )
			{
				std::fprintf ( stderr, "FAILED: IP space dim=%zu mode=%d got %f expected %f\n", uDim, iMode, fGot, fExpected );
				return false;
			}
		}
	}

	return true;
}


int main()
{
	GuardedBuffer_c tBufA ( MAX_DIM + sizeof(float) );
	GuardedBuffer_c tBufB ( MAX_DIM + sizeof(float) );
	if ( !tBufA.IsOk() || !tBufB.IsOk() )
	{
		std::fprintf ( stderr, "FAILED: can't allocate guarded buffers\n" );
		return 1;
	}

	if ( !CheckKernels ( tBufA, tBufB ) )
		return 1;

	if ( !CheckSpaces ( tBufA, tBufB ) )
		return 1;

	std::printf ( "OK\n" );
	return 0;
}
