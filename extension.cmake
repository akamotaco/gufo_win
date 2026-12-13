# Qwen3.8 Flash-Next FITQ extension: container reader, reference decoder,
# gfx11 wave32 ROCm/HIP kernels, and qwen4exp weight source + stages.

gufo_extension_target(
  NAME gufo_qwen38_flash_next_fitq
  SOURCES
    extension.cpp
    fitq/container.cpp
    fitq/reference.cpp
    flash_next/bind.cpp
  LINK_LIBRARIES
    gufo::qwen38_flash_next
    gufo_ext_core
    gufo_ext_runtime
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

if(TARGET gufo_qwen38_flash_next_fitq)
  target_include_directories(gufo_qwen38_flash_next_fitq PUBLIC
    "$<BUILD_INTERFACE:${GUFO_EXTENSION_BUILD_ROOT}>"
    "$<BUILD_INTERFACE:${GUFO_FITQ_COMMON_DIR}/include>"
  )
endif()

gufo_extension_target(
  NAME gufo_qwen38_flash_next_fitq_hip
  SOURCES
    flash_next/dflash2_fitq.cpp
    flash_next/provider.cpp
    flash_next/stages.cpp
    flash_next/weight_source.cpp
  LINK_LIBRARIES
    gufo_qwen38_flash_next_fitq
    gufo::qwen38_flash_next_hip
    gufo::qwen_family
    gufo_ext_runtime
    hip::host
)

if(TARGET gufo_qwen38_flash_next_fitq_hip)
  gufo_extension_hip_sources(gufo_qwen38_flash_next_fitq_hip
    SOURCES
      fitq/rocm/dflash2_fitq_ops.hip.cpp
      fitq/rocm/fitq.hip.cpp
  )
  target_compile_definitions(gufo_qwen38_flash_next_fitq_hip PRIVATE
    ENGINE_ENABLE_HIP=1)
  target_compile_options(gufo_qwen38_flash_next_fitq_hip PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${GUFO_CLANG_OPTION}-O2>
    $<$<COMPILE_LANGUAGE:HIP>:${GUFO_CLANG_OPTION}-O3>
    $<$<COMPILE_LANGUAGE:HIP>:${GUFO_CLANG_OPTION}-ffast-math>
    $<$<COMPILE_LANGUAGE:HIP>:${GUFO_CLANG_OPTION}-fno-finite-math-only>
    $<$<COMPILE_LANGUAGE:HIP>:-Wno-unused-command-line-argument>
  )
endif()

set(_qwen38_flash_next_fitq_test_libs gufo_ext_core gufo_ext_cache)
if(ENGINE_ENABLE_HIP)
  list(APPEND _qwen38_flash_next_fitq_test_libs gufo_ext_hip)
endif()

gufo_extension_target(
  NAME qwen38_flash_next_fitq_format_test
  SOURCES
    tests/fitq_format_test.cpp
  LINK_LIBRARIES
    gufo_qwen38_flash_next_fitq
    gufo_ext_runtime
    ${_qwen38_flash_next_fitq_test_libs}
)

if(TARGET qwen38_flash_next_fitq_format_test)
  add_test(NAME qwen38_flash_next_fitq.format
    COMMAND qwen38_flash_next_fitq_format_test)
  set_tests_properties(qwen38_flash_next_fitq.format PROPERTIES
    LABELS "qwen38_flash_next_fitq;cpu")
endif()

gufo_extension_target(
  NAME qwen38_flash_next_fitq_ops_test
  SOURCES
    tests/fitq_ops_test.cpp
  LINK_LIBRARIES
    gufo_qwen38_flash_next_fitq_hip
    gufo_qwen38_flash_next_fitq
    gufo_ext_runtime
    ${_qwen38_flash_next_fitq_test_libs}
    hip::host
)

if(TARGET qwen38_flash_next_fitq_ops_test)
  add_test(NAME qwen38_flash_next_fitq.ops
    COMMAND qwen38_flash_next_fitq_ops_test)
  set_tests_properties(qwen38_flash_next_fitq.ops PROPERTIES
    LABELS "qwen38_flash_next_fitq;hip;gpu;gfx1151")
endif()
