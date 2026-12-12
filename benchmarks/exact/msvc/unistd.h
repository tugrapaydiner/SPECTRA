#pragma once

// POSIX and compiler interfaces used by the pinned CaDiCaL core on MSVC x64.
#include <io.h>
#include <process.h>
#include <intrin.h>
#include <stdint.h>
#include <sys/stat.h>
#include <stdio.h>

#define getc_unlocked _fgetc_nolock
#define putc_unlocked _fputc_nolock
#define popen _popen
#define pclose _pclose

#define __attribute__(annotation)
#define __builtin_unreachable() __assume(0)
#define __builtin_prefetch(address, access_mode, locality) _mm_prefetch((const char *)(address), _MM_HINT_T2)
static __inline unsigned cadical_win_clz(unsigned value) {
    unsigned long position;
    return _BitScanReverse(&position, value) ? 31u - position : 32u;
}
#define __builtin_clz(value) cadical_win_clz(value)

#ifndef S_ISDIR
#define S_ISDIR(mode) (((mode) & _S_IFMT) == _S_IFDIR)
#endif
#ifndef S_ISFIFO
#define S_ISFIFO(mode) (((mode) & _S_IFMT) == _S_IFIFO)
#endif

#ifndef R_OK
#define R_OK 4
#define W_OK 2
#define F_OK 0
#endif
