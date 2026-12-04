# Copyright (c) 2021-2025, Manticore Software LTD (https://manticoresearch.com)
# All rights reserved
#
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

cmake_minimum_required ( VERSION 3.21 ) # because of IMPORTED_RUNTIME_ARTIFACTS

include ( GetHNSW )

set ( KNN_SOURCES knn.cpp knn.h iterator.cpp iterator.h embeddings.cpp embeddings.h quantizer.cpp quantizer.h quantile.cpp quantile.h space.cpp space.h termination.cpp termination.h graphrepair.cpp graphrepair.h )

add_library ( knn_lib MODULE ${KNN_SOURCES} ${columnar_SOURCE_DIR}/embeddings/manticoresearch_text_embeddings.h )
target_include_directories(knn_lib PRIVATE ${columnar_SOURCE_DIR}/embeddings)

target_link_libraries ( knn_lib PRIVATE hnswlib::hnswlib columnar_root util common )
set_target_properties( knn_lib PROPERTIES PREFIX "" OUTPUT_NAME lib_manticore_knn${lib_arch_suffix} )

# Regression test for the HNSW connectivity repair pass. Links the knn sources directly it can reach graphrepair.h (internal, not part of the exported C ABI).
# The tests are executables, so unlike the knn module they need libdl explicitly on glibc before 2.34 (embeddings.cpp loads the embeddings library with dlopen).
if ( NOT EXTERNAL_LIB AND BUILD_TESTING )
	add_executable ( knn_graphrepair_test test_graphrepair.cpp ${KNN_SOURCES} )
	target_include_directories ( knn_graphrepair_test PRIVATE ${columnar_SOURCE_DIR}/embeddings ${CMAKE_CURRENT_SOURCE_DIR} )
	target_link_libraries ( knn_graphrepair_test PRIVATE hnswlib::hnswlib columnar_root util common ${CMAKE_DL_LIBS} )
	add_test ( NAME knn_graphrepair COMMAND knn_graphrepair_test )

	add_executable ( knn_multivector_slot_test test_multivector_slot.cpp ${KNN_SOURCES} )
	target_include_directories ( knn_multivector_slot_test PRIVATE ${columnar_SOURCE_DIR}/embeddings ${CMAKE_CURRENT_SOURCE_DIR} )
	target_link_libraries ( knn_multivector_slot_test PRIVATE hnswlib::hnswlib columnar_root util common ${CMAKE_DL_LIBS} )
	add_test ( NAME knn_multivector_slot COMMAND $<TARGET_FILE:knn_multivector_slot_test> )

	add_executable ( knn_embedding_span_test test_embedding_span.cpp ${KNN_SOURCES} )
	target_include_directories ( knn_embedding_span_test PRIVATE ${columnar_SOURCE_DIR}/embeddings ${CMAKE_CURRENT_SOURCE_DIR} )
	target_link_libraries ( knn_embedding_span_test PRIVATE hnswlib::hnswlib columnar_root util common ${CMAKE_DL_LIBS} )
	add_test ( NAME knn_embedding_span COMMAND $<TARGET_FILE:knn_embedding_span_test> )

	# Regression test for 1-bit quantization (1bit / 1bitsimple) with dimensions not aligned to 8/64. Needs space.h and quantizer.h (internal).
	add_executable ( knn_quantization_1bit_test test_quantization_1bit.cpp ${KNN_SOURCES} )
	target_include_directories ( knn_quantization_1bit_test PRIVATE ${columnar_SOURCE_DIR}/embeddings ${CMAKE_CURRENT_SOURCE_DIR} )
	target_link_libraries ( knn_quantization_1bit_test PRIVATE hnswlib::hnswlib columnar_root util common ${CMAKE_DL_LIBS} )
	add_test ( NAME knn_quantization_1bit COMMAND $<TARGET_FILE:knn_quantization_1bit_test> )
endif()

# Try to find manticoresearch text embeddings library
message(STATUS "Looking for manticoresearch text embeddings library...")

# Used by build_embeddings_lib() to name the produced library
set(EMBEDDINGS_LIB_NAME manticore_knn_embeddings)

if ( BUILD_EMBEDDINGS_LOCALLY )
	include (build_embeddings)
	build_embeddings_lib()
endif()

if ( MANTICORE_KNN_EMBEDDINGS_LIB )
	if (NOT EXISTS "${MANTICORE_KNN_EMBEDDINGS_LIB}" AND NOT TARGET manticore_knn_embeddings)
		message(FATAL_ERROR "MANTICORE_KNN_EMBEDDINGS_LIB points to a missing file: ${MANTICORE_KNN_EMBEDDINGS_LIB}")
	endif()
	set ( EMBEDDINGS_LIB "${MANTICORE_KNN_EMBEDDINGS_LIB}" )
else()
	# find embeddings library
	set ( CMAKE_FIND_LIBRARY_SUFFIXES .so .dylib .dll )
	FIND_LIBRARY ( EMBEDDINGS_LIB NAMES _${EMBEDDINGS_LIB_NAME} ${EMBEDDINGS_LIB_NAME} lib_${EMBEDDINGS_LIB_NAME} HINTS
			"${columnar_SOURCE_DIR}/embeddings/target/debug"
			"${columnar_SOURCE_DIR}/embeddings/target/release"
			"${CMAKE_CURRENT_BINARY_DIR}/embeddings/release"
			NO_CMAKE_FIND_ROOT_PATH
			NO_DEFAULT_PATH
	)
endif()

if (PACK AND NOT EMBEDDINGS_LIB)
	message(FATAL_ERROR "Could not find manticoresearch text embeddings library at: ${EMBEDDINGS_LIB}")
endif()

if (EMBEDDINGS_LIB)
	set ( MANTICORE_KNN_EMBEDDINGS_LIB "${EMBEDDINGS_LIB}" CACHE INTERNAL "Path to manticoresearch text embeddings library" FORCE )
endif()

# Add embeddings library as a component to be included in packages
add_library ( embeddings MODULE IMPORTED )
set_target_properties ( embeddings PROPERTIES IMPORTED_LOCATION "${EMBEDDINGS_LIB}" INTERFACE_INCLUDE_DIRECTORIES "${columnar_SOURCE_DIR}/embeddings/")
if (TARGET manticore_knn_embeddings)
	add_dependencies ( knn_lib manticore_knn_embeddings )
endif()

if ( NOT EXTERNAL_LIB ) # install only once, not from external_project build
	install ( IMPORTED_RUNTIME_ARTIFACTS embeddings RUNTIME DESTINATION ${MODULES_DIR} LIBRARY DESTINATION ${MODULES_DIR} COMPONENT embeddings )
endif()

message ( STATUS "Found manticoresearch text embeddings library: ${EMBEDDINGS_LIB}" )
