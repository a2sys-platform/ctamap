// macOS has no link.h: enough of it for native/inject.cpp to compile in the test.
#pragma once
#include <cstddef>
struct dl_phdr_info { const char* dlpi_name; };
inline int dl_iterate_phdr(int (*)(dl_phdr_info*, size_t, void*), void*) { return 0; }
