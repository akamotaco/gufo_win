# Gemma 4 FITQ extension: container reader, reference decoder, HF config &
# tokenizer loader, gfx11 wave32 ROCm/HIP FITQ GeGLU kernels, and gemma4-fitq
# provider registration.

gufo_extension_target(
  NAME gufo_gemma4_fitq
  SOURCES
    extension.cpp
    fitq/container.cpp
    fitq/reference.cpp
    gemma4/config_json.cpp
    gemma4/tokenizer_json.cpp
  LINK_LIBRARIES
    gufo_gemma4
    gufo_ext_core
    gufo_ext_runtime
    Threads::Threads
)

if(NOT DEFINED GUFO_FITQ_COMMON_DIR)
  get_filename_component(_fitq_common_default
    "${GUFO_EXTENSION_BUILD_ROOT}/../fitq-common" ABSOLUTE)
  set(GUFO_FITQ_COMMON_DIR "${_fitq_common_default}")
endif()
if(NOT EXISTS "${GUFO_FITQ_COMMON_DIR}/include/fitq_common/format.hpp")
  message(FATAL_ERROR
    "fitq-common not found at ${GUFO_FITQ_COMMON_DIR}; set -DGUFO_FITQ_COMMON_DIR=<path>")
endif()

if(TARGET gufo_gemma4_fitq)
  target_include_directories(gufo_gemma4_fitq PUBLIC
    "$<BUILD_INTERFACE:${GUFO_EXTENSION_BUILD_ROOT}>"
    "$<BUILD_INTERFACE:${GUFO_FITQ_COMMON_DIR}/include>"
  )
  target_compile_options(gufo_gemma4_fitq PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
  )
endif()

gufo_extension_target(
  NAME gufo_gemma4_fitq_hip
  SOURCES
    gemma4/bind.cpp
    gemma4/dense.cpp
    gemma4/experts.cpp
    gemma4/provider.cpp
  LINK_LIBRARIES
    gufo_gemma4_fitq
    gufo_gemma4_text
    gufo_gemma4_hip
    gufo_gemma4
    gufo_ext_runtime
    gufo_ext_hip
    hip::host
    Threads::Threads
)

if(TARGET gufo_gemma4_fitq_hip)
  gufo_extension_hip_sources(gufo_gemma4_fitq_hip
    SOURCES
      fitq/rocm/gemma4_fitq.hip.cpp
    OPTIONS
      -O3 -ffast-math -fno-finite-math-only -Wno-unused-command-line-argument
  )
  target_compile_definitions(gufo_gemma4_fitq_hip PRIVATE
    ENGINE_ENABLE_HIP=1)
  target_compile_options(gufo_gemma4_fitq_hip PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
  )
endif()

set(_gemma4_fitq_test_libs gufo_ext_core gufo_ext_cache)
if(ENGINE_ENABLE_HIP)
  list(APPEND _gemma4_fitq_test_libs gufo_ext_hip)
endif()

gufo_extension_target(
  NAME gemma4_fitq_format_test
  SOURCES
    tests/fitq_format_test.cpp
  LINK_LIBRARIES
    gufo_gemma4_fitq
    gufo_gemma4
    gufo_ext_runtime
    ${_gemma4_fitq_test_libs}
)

if(TARGET gemma4_fitq_format_test)
  add_test(NAME gemma4_fitq.format
    COMMAND gemma4_fitq_format_test)
  set_tests_properties(gemma4_fitq.format PROPERTIES
    LABELS "gemma4_fitq;cpu")
endif()

gufo_extension_target(
  NAME gemma4_fitq_ops_test
  SOURCES
    tests/fitq_ops_test.cpp
  LINK_LIBRARIES
    gufo_gemma4_fitq_hip
    gufo_gemma4_fitq
    gufo_gemma4_hip
    gufo_gemma4
    gufo_ext_runtime
    ${_gemma4_fitq_test_libs}
    hip::host
)

if(TARGET gemma4_fitq_ops_test)
  add_test(NAME gemma4_fitq.ops
    COMMAND gemma4_fitq_ops_test)
  set_tests_properties(gemma4_fitq.ops PROPERTIES
    LABELS "gemma4_fitq;hip;gpu;gfx1151")
endif()
