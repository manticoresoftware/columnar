// Copyright (c) 2026, Manticore Software LTD (https://manticoresearch.com)
// Licensed under the Apache License, Version 2.0.

// Regression test for 1-bit quantization with dimensions that are not a multiple of 64 (1bitsimple)
// or 8 (1bit). Links the knn sources directly to reach space.h and quantizer.h (internal).
//
// 1. 1bitsimple: distances must equal 2*hamming(a,b) - dim computed over the packed codes,
//    with junk placed right after each code to catch reads past the vector.
// 2. 1bit: the transposed 4-bit query codes must use the bit plane stride the distance
//    kernels read ((dim+7)/8 bytes), with zero padding bits, and stay monotonic in the
//    input values; codes produced through a reused buffer must match fresh ones.
// 3. 1bit and 1bitsimple: brute-force recall@10 with rescoring must not fall behind
//    the same data zero-padded to a multiple of 64.

#include "space.h"
#include "quantizer.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace knn;
using util::Span_T;

static int g_iFailures = 0;

static Span_T<float> FSpan ( const float * pData, size_t uSize )
{
	return { const_cast<float*>(pData), uSize };
}

#define CHECK(COND, ...) \
	do { if ( !(COND) ) { if ( g_iFailures++ < 20 ) { std::fprintf ( stderr, "FAILED: " __VA_ARGS__ ); std::fprintf ( stderr, "\n" ); } } } while ( 0 )

static const char * SimName ( HNSWSimilarity_e eSim )
{
	return eSim==HNSWSimilarity_e::L2 ? "l2" : "cosine";
}

static std::vector<float> GenVectors ( size_t uNum, size_t uDim, std::mt19937 & tRng, bool bNormalize, size_t uClusters = 0 )
{
	std::normal_distribution<float> tNorm ( 0.0f, 1.0f );
	std::vector<float> dCenters ( uClusters*uDim );
	for ( auto & f : dCenters )
		f = tNorm(tRng);

	std::vector<float> dRes ( uNum*uDim );
	for ( size_t i = 0; i < uNum; i++ )
	{
		float * pVec = &dRes[i*uDim];
		const float * pCenter = uClusters ? &dCenters[ ( tRng() % uClusters )*uDim ] : nullptr;
		for ( size_t j = 0; j < uDim; j++ )
			pVec[j] = ( pCenter ? pCenter[j] : 0.0f ) + 0.6f*tNorm(tRng) + 0.05f;

		if ( bNormalize )
		{
			float fNorm = 0.0f;
			for ( size_t j = 0; j < uDim; j++ )
				fNorm += pVec[j]*pVec[j];

			fNorm = std::sqrt(fNorm);
			for ( size_t j = 0; j < uDim; j++ )
				pVec[j] /= fNorm;
		}
	}

	return dRes;
}

static std::string TmpName ( const char * szTag, size_t uDim )
{
	return std::string ( "/tmp/knn_test_1bit_" ) + szTag + "_" + std::to_string(uDim) + "_" + std::to_string ( (unsigned long long)std::random_device()() );
}

///////////////////////////////////////////////////////////////////////////////

static void Test1BitSimpleExact ( size_t uDim, HNSWSimilarity_e eSim, std::mt19937 & tRng )
{
	const size_t NUM = 64;
	const size_t SLACK = 64;
	auto dVecs = GenVectors ( NUM, uDim, tRng, eSim!=HNSWSimilarity_e::L2 );

	std::unique_ptr<ScalarQuantizer_i> pQuantizer ( CreateQuantizer ( Quantization_e::BIT1SIMPLE, eSim, NUM, TmpName ( "simple", uDim ) ) );
	for ( size_t i = 0; i < NUM; i++ )
		pQuantizer->Train ( FSpan ( &dVecs[i*uDim], uDim ) );

	std::string sError;
	CHECK ( pQuantizer->FinalizeTraining(sError), "1bitsimple dim=%zu: %s", uDim, sError.c_str() );

	std::unique_ptr<Space_i> pSpace;
	if ( eSim==HNSWSimilarity_e::L2 )
		pSpace = std::make_unique<L2Space1BitFloat_c>(uDim);
	else
		pSpace = std::make_unique<IPSpace1BitFloat_c>(uDim);

	pSpace->SetQuantizationSettings ( *pQuantizer );
	size_t uCodeSize = pSpace->get_data_size();

	// codes are stored with junk after them: a kernel reading past the code gets a different result
	std::vector<uint8_t> dCodes ( NUM*( uCodeSize + SLACK ), 0xA5 );
	std::vector<uint8_t> dCode, dUnused;
	for ( size_t i = 0; i < NUM; i++ )
	{
		pQuantizer->Encode ( (uint32_t)i, FSpan ( &dVecs[i*uDim], uDim ), dCode, dUnused );
		CHECK ( dCode.size()==uCodeSize, "1bitsimple dim=%zu: code size %zu, space expects %zu", uDim, dCode.size(), uCodeSize );
		memcpy ( &dCodes[i*( uCodeSize + SLACK )], dCode.data(), std::min ( dCode.size(), uCodeSize ) );
	}

	auto fnDist = pSpace->get_dist_func();
	auto pParam = pSpace->get_dist_func_param();
	for ( size_t i = 0; i < NUM; i++ )
		for ( size_t j = 0; j < NUM; j += 7 )
		{
			const uint8_t * pA = &dCodes[i*( uCodeSize + SLACK )];
			const uint8_t * pB = &dCodes[j*( uCodeSize + SLACK )];
			int iMismatching = 0;
			for ( size_t k = 0; k < uCodeSize; k++ )
				iMismatching += __builtin_popcount ( pA[k] ^ pB[k] );

			float fExpected = float ( 2*iMismatching - int(uDim) );
			float fDist = fnDist ( pA, pB, i, j, pParam );
			CHECK ( fDist==fExpected, "1bitsimple %s dim=%zu: dist(%zu,%zu)=%f, expected %f", SimName(eSim), uDim, i, j, fDist, fExpected );
		}
}

///////////////////////////////////////////////////////////////////////////////

// bit p of the 4-bit value of dimension k lives in plane p, byte k/8, bit 7-(k%8)
static std::vector<int> Decode4Bit ( const uint8_t * pData, size_t uDim )
{
	size_t uPlaneBytes = ( uDim+7 ) >> 3;
	std::vector<int> dRes ( uDim, 0 );
	for ( size_t k = 0; k < uDim; k++ )
		for ( int p = 0; p < 4; p++ )
			if ( pData[p*uPlaneBytes + ( k>>3 )] & ( 1 << ( 7 - ( k & 7 ) ) ) )
				dRes[k] |= 1 << p;

	return dRes;
}


static void Check4BitCode ( const std::vector<uint8_t> & dCode, const float * pVec, const std::vector<float> & dCentroid, size_t uDim, HNSWSimilarity_e eSim, const char * szWhat )
{
	size_t uPlaneBytes = ( uDim+7 ) >> 3;
	size_t uExpectedSize = sizeof(Binary4BitFactors_t) + 4*uPlaneBytes;
	CHECK ( dCode.size()==uExpectedSize, "1bit %s %s dim=%zu: 4-bit code is %zu bytes, kernels read %zu", szWhat, SimName(eSim), uDim, dCode.size(), uExpectedSize );
	if ( dCode.size() < uExpectedSize )
		return;

	const uint8_t * pData = dCode.data() + sizeof(Binary4BitFactors_t);

	// padding bits of every plane must be zero
	if ( uDim & 7 )
	{
		uint8_t uPadMask = uint8_t ( 0xFF >> ( uDim & 7 ) );
		for ( int p = 0; p < 4; p++ )
			CHECK ( ( pData[p*uPlaneBytes + uPlaneBytes - 1] & uPadMask )==0, "1bit %s %s dim=%zu: non-zero padding bits in plane %d", szWhat, SimName(eSim), uDim, p );
	}

	// 4-bit values must be monotonic in (vec - centroid): smallest maps to 0, largest to 15
	auto dQ = Decode4Bit ( pData, uDim );
	std::vector<float> dDiff ( uDim );
	for ( size_t k = 0; k < uDim; k++ )
		dDiff[k] = pVec[k] - dCentroid[k];

	std::vector<size_t> dOrder ( uDim );
	std::iota ( dOrder.begin(), dOrder.end(), 0 );
	std::sort ( dOrder.begin(), dOrder.end(), [&]( size_t a, size_t b ){ return dDiff[a] < dDiff[b]; } );

	bool bMonotonic = true;
	for ( size_t k = 1; k < uDim && bMonotonic; k++ )
		bMonotonic = dQ[dOrder[k-1]] <= dQ[dOrder[k]];

	CHECK ( bMonotonic, "1bit %s %s dim=%zu: 4-bit values are not monotonic in the input", szWhat, SimName(eSim), uDim );
	if ( uDim > 1 )
	{
		CHECK ( dQ[dOrder.front()]==0, "1bit %s %s dim=%zu: smallest value quantized to %d", szWhat, SimName(eSim), uDim, dQ[dOrder.front()] );
		CHECK ( dQ[dOrder.back()]==15, "1bit %s %s dim=%zu: largest value quantized to %d", szWhat, SimName(eSim), uDim, dQ[dOrder.back()] );
	}
}


static void Test1BitLayout ( size_t uDim, HNSWSimilarity_e eSim, std::mt19937 & tRng )
{
	const size_t NUM = 16;
	auto dVecs = GenVectors ( NUM, uDim, tRng, eSim!=HNSWSimilarity_e::L2 );

	std::string sTmp = TmpName ( "layout", uDim );
	std::unique_ptr<ScalarQuantizer_i> pBuild ( CreateQuantizer ( Quantization_e::BIT1, eSim, NUM, sTmp ) );
	for ( size_t i = 0; i < NUM; i++ )
		pBuild->Train ( FSpan ( &dVecs[i*uDim], uDim ) );

	std::string sError;
	CHECK ( pBuild->FinalizeTraining(sError), "1bit dim=%zu: %s", uDim, sError.c_str() );
	const QuantizationSettings_t tSettings = pBuild->GetSettings();

	std::unique_ptr<ScalarQuantizer_i> pSearch ( CreateQuantizer ( Quantization_e::BIT1, tSettings, eSim ) );

	// the builder reuses its buffers for every row, like HNSWIndexBuilder_c does
	std::vector<uint8_t> dCode1Bit, dCode4Bit;
	for ( size_t i = 0; i < NUM; i++ )
	{
		const float * pVec = &dVecs[i*uDim];
		pBuild->Encode ( (uint32_t)i, FSpan ( pVec, uDim ), dCode1Bit, dCode4Bit );
		Check4BitCode ( dCode4Bit, pVec, tSettings.m_dCentroid, uDim, eSim, "build" );

		std::vector<uint8_t> dQuery, dUnused;
		pSearch->Encode ( 0, FSpan ( pVec, uDim ), dQuery, dUnused );
		Check4BitCode ( dQuery, pVec, tSettings.m_dCentroid, uDim, eSim, "query" );
		// planes only: the float factors in the header may differ in the last ulp between the two paths
		const size_t HDR = sizeof(Binary4BitFactors_t);
		CHECK ( dQuery.size()==dCode4Bit.size() && dQuery.size()>=HDR && !memcmp ( dQuery.data()+HDR, dCode4Bit.data()+HDR, dQuery.size()-HDR ), "1bit %s dim=%zu row=%zu: 4-bit code built through a reused buffer differs from a fresh one", SimName(eSim), uDim, i );
	}

	pBuild->FinalizeEncoding();
}

///////////////////////////////////////////////////////////////////////////////

static double BruteForceRecall ( Quantization_e eQuant, HNSWSimilarity_e eSim, const std::vector<float> & dBase, const std::vector<float> & dQueries, size_t uDim, size_t uNumBase, size_t uNumQueries )
{
	const size_t K = 10;
	const size_t CANDIDATES = 3*K;

	std::unique_ptr<ScalarQuantizer_i> pBuild ( CreateQuantizer ( eQuant, eSim, uNumBase, TmpName ( "recall", uDim ) ) );
	for ( size_t i = 0; i < uNumBase; i++ )
		pBuild->Train ( FSpan ( &dBase[i*uDim], uDim ) );

	std::string sError;
	if ( !pBuild->FinalizeTraining(sError) )
		return -1.0;

	std::vector<std::vector<uint8_t>> dCodes ( uNumBase );
	std::vector<uint8_t> dUnused;
	for ( size_t i = 0; i < uNumBase; i++ )
		pBuild->Encode ( (uint32_t)i, FSpan ( &dBase[i*uDim], uDim ), dCodes[i], dUnused );

	const QuantizationSettings_t tSettings = pBuild->GetSettings();
	std::unique_ptr<ScalarQuantizer_i> pSearch ( CreateQuantizer ( eQuant, tSettings, eSim ) );

	std::unique_ptr<Space_i> pSpace;
	bool bL2 = eSim==HNSWSimilarity_e::L2;
	if ( eQuant==Quantization_e::BIT1 )
		pSpace.reset ( bL2 ? (Space_i*)new L2SpaceBinaryFloat_c ( uDim, false ) : (Space_i*)new IPSpaceBinaryFloat_c ( uDim, false ) );
	else
		pSpace.reset ( bL2 ? (Space_i*)new L2Space1BitFloat_c(uDim) : (Space_i*)new IPSpace1BitFloat_c(uDim) );

	pSpace->SetQuantizationSettings ( *pSearch );
	auto fnDist = pSpace->get_dist_func();
	auto pParam = pSpace->get_dist_func_param();

	auto ExactDist = [&]( const float * pA, const float * pB )
	{
		float fRes = 0.0f;
		for ( size_t j = 0; j < uDim; j++ )
			fRes += bL2 ? ( pA[j]-pB[j] )*( pA[j]-pB[j] ) : -pA[j]*pB[j];
		return fRes;
	};

	size_t uHits = 0;
	std::vector<std::pair<float,size_t>> dDists ( uNumBase );
	for ( size_t q = 0; q < uNumQueries; q++ )
	{
		const float * pQuery = &dQueries[q*uDim];

		for ( size_t i = 0; i < uNumBase; i++ )
			dDists[i] = { ExactDist ( pQuery, &dBase[i*uDim] ), i };

		std::partial_sort ( dDists.begin(), dDists.begin()+K, dDists.end() );
		std::vector<size_t> dTruth;
		for ( size_t i = 0; i < K; i++ )
			dTruth.push_back ( dDists[i].second );

		std::vector<uint8_t> dQueryCode;
		pSearch->Encode ( 0, FSpan ( pQuery, uDim ), dQueryCode, dUnused );
		for ( size_t i = 0; i < uNumBase; i++ )
			dDists[i] = { fnDist ( dQueryCode.data(), dCodes[i].data(), (size_t)-1, i, pParam ), i };

		std::partial_sort ( dDists.begin(), dDists.begin()+CANDIDATES, dDists.end() );
		std::vector<std::pair<float,size_t>> dRescored;
		for ( size_t i = 0; i < CANDIDATES; i++ )
			dRescored.push_back ( { ExactDist ( pQuery, &dBase[dDists[i].second*uDim] ), dDists[i].second } );

		std::sort ( dRescored.begin(), dRescored.end() );
		for ( size_t i = 0; i < K; i++ )
			if ( std::find ( dTruth.begin(), dTruth.end(), dRescored[i].second )!=dTruth.end() )
				uHits++;
	}

	return double(uHits) / ( uNumQueries*K );
}


static std::vector<float> PadVectors ( const std::vector<float> & dVecs, size_t uNum, size_t uDim, size_t uPaddedDim )
{
	std::vector<float> dRes ( uNum*uPaddedDim, 0.0f );
	for ( size_t i = 0; i < uNum; i++ )
		memcpy ( &dRes[i*uPaddedDim], &dVecs[i*uDim], uDim*sizeof(float) );

	return dRes;
}


static void TestRecall ( size_t uDim, Quantization_e eQuant, HNSWSimilarity_e eSim, std::mt19937 & tRng )
{
	const size_t NUM_BASE = 2000;
	const size_t NUM_QUERIES = 50;
	const char * szQuant = eQuant==Quantization_e::BIT1 ? "1bit" : "1bitsimple";

	bool bNormalize = eSim!=HNSWSimilarity_e::L2;
	auto dAll = GenVectors ( NUM_BASE + NUM_QUERIES, uDim, tRng, bNormalize, 40 );
	std::vector<float> dBase ( dAll.begin(), dAll.begin() + NUM_BASE*uDim );
	std::vector<float> dQueries ( dAll.begin() + NUM_BASE*uDim, dAll.end() );

	size_t uPaddedDim = ( uDim + 63 ) & ~size_t(63);
	double fRecall = BruteForceRecall ( eQuant, eSim, dBase, dQueries, uDim, NUM_BASE, NUM_QUERIES );
	double fRecallPadded = BruteForceRecall ( eQuant, eSim, PadVectors ( dBase, NUM_BASE, uDim, uPaddedDim ), PadVectors ( dQueries, NUM_QUERIES, uDim, uPaddedDim ), uPaddedDim, NUM_BASE, NUM_QUERIES );

	std::printf ( "%-10s %-6s dim=%-4zu recall@10=%.3f (zero-padded to %zu: %.3f)\n", szQuant, SimName(eSim), uDim, fRecall, uPaddedDim, fRecallPadded );
	CHECK ( fRecall >= fRecallPadded - 0.1, "%s %s dim=%zu: recall %.3f, zero-padded to %zu: %.3f", szQuant, SimName(eSim), uDim, fRecall, uPaddedDim, fRecallPadded );
}

///////////////////////////////////////////////////////////////////////////////

int main()
{
	std::mt19937 tRng ( 12345 );

	std::vector<size_t> dDims;
	for ( size_t i = 1; i <= 300; i++ )
		dDims.push_back(i);

	for ( size_t i : { 383, 384, 385, 511, 512, 513, 767, 768, 769, 1000, 1024, 1530, 1536, 1537 } )
		dDims.push_back(i);

	for ( auto eSim : { HNSWSimilarity_e::COSINE, HNSWSimilarity_e::L2 } )
		for ( size_t uDim : dDims )
		{
			Test1BitSimpleExact ( uDim, eSim, tRng );
			if ( uDim >= 2 )
				Test1BitLayout ( uDim, eSim, tRng );
		}

	for ( auto eSim : { HNSWSimilarity_e::COSINE, HNSWSimilarity_e::L2 } )
		for ( auto eQuant : { Quantization_e::BIT1, Quantization_e::BIT1SIMPLE } )
			for ( size_t uDim : { 37, 100, 300, 384 } )
				TestRecall ( uDim, eQuant, eSim, tRng );

	if ( g_iFailures )
	{
		std::fprintf ( stderr, "%d check(s) failed\n", g_iFailures );
		return 1;
	}

	std::printf ( "OK\n" );
	return 0;
}
