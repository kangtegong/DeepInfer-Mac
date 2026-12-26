"""Drops the page-cache copies of the given files (msync MS_INVALIDATE on a read-only mapping); changes no file."""
import ctypes, mmap, os, sys
libc = ctypes.CDLL(None, use_errno=True)
libc.msync.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
libc.mmap.restype = ctypes.c_void_p
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_longlong]
libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
MS_INVALIDATE = 0x2
bad = 0
for p in sys.argv[1:]:
    fd = os.open(p, os.O_RDONLY)
    n = os.fstat(fd).st_size
    addr = libc.mmap(None, n, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
    if addr in (None, ctypes.c_void_p(-1).value):
        bad += 1
    else:
        if libc.msync(addr, n, MS_INVALIDATE) != 0:
            bad += 1
        libc.munmap(addr, n)
    os.close(fd)
print("files", len(sys.argv) - 1, "failed", bad)
