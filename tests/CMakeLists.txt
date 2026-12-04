# tests/CMakeLists.txt
add_subdirectory(unit)
add_subdirectory(integration)

# API 冒烟：依赖运行中的服务；无服务时 skip（77）
add_test(NAME api_smoke COMMAND ${PROJECT_SOURCE_DIR}/tests/smoke/api_smoke.sh)
set_tests_properties(api_smoke PROPERTIES SKIP_RETURN_CODE 77)
