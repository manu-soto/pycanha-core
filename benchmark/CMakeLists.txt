# Synthetic benchmarks (PYCANHA_OPTION_BENCHMARKS): one executable, "benchmarks",
# with the network, scene and orbit cases. See README.md in this folder.

set(BENCHMARK_SOURCES
  "${CMAKE_CURRENT_SOURCE_DIR}/main.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/harness.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/network.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/scene.cpp"
)

add_executable(${BENCHMARK_TARGET_NAME} ${BENCHMARK_SOURCES})
target_link_libraries(${BENCHMARK_TARGET_NAME} PRIVATE ${LIB_NAME})

target_set_warnings(
  TARGET
  ${BENCHMARK_TARGET_NAME}
  ENABLE
  ${PYCANHA_OPTION_WARNINGS}
  AS_ERRORS
  ${PYCANHA_OPTION_WARNINGS_AS_ERRORS})

if (PYCANHA_OPTION_CLANG_TIDY)
  add_clang_tidy_to_target(${BENCHMARK_TARGET_NAME})
endif()

# On Windows, the MKL DLLs next to the executable, as for the tests.
if(WIN32 AND PYCANHA_OPTION_USE_MKL AND MKL_ROOT)
    file(GLOB _PYCANHA_BENCH_MKL_DLLS "${MKL_ROOT}/bin/*.dll")
    foreach(_dll IN LISTS _PYCANHA_BENCH_MKL_DLLS)
        add_custom_command(TARGET ${BENCHMARK_TARGET_NAME} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${_dll}" $<TARGET_FILE_DIR:${BENCHMARK_TARGET_NAME}>
        )
    endforeach()
    add_custom_command(TARGET ${BENCHMARK_TARGET_NAME} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            $<TARGET_RUNTIME_DLLS:${BENCHMARK_TARGET_NAME}>
            $<TARGET_FILE_DIR:${BENCHMARK_TARGET_NAME}>
        COMMAND_EXPAND_LISTS
    )
endif()

# With the tests: every case once at a tiny size with its consistency checks
# (the GPU cases skip without a ray-tracing device), and the comparison script
# against two made-up reports.
if (NOT BUILD_TESTING STREQUAL OFF)
  add_test(NAME benchmarks_smoke COMMAND ${BENCHMARK_TARGET_NAME} --smoke)
  find_package(Python3 COMPONENTS Interpreter)
  if (Python3_Interpreter_FOUND)
    add_test(NAME benchmarks_compare
             COMMAND Python3::Interpreter
                     "${CMAKE_CURRENT_SOURCE_DIR}/test_compare.py")
  endif()
endif()
